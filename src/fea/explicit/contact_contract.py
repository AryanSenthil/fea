"""What the explicit solver asks of a contact object: the calls and when they come, what is rolled back with a
repeated chunk of steps, how contact limits the time step, and the keys of the record.

``run_explicit`` knows contact only through this. A run with ``contact=ContactSetup(...)`` has one contact object,
made by ``fea.explicit.contact.build_contact`` or by the builder the set-up names, and the step loop drives it by the
calls of ``ContactObject`` below. The contact module's own object is ``fea.explicit.contact.ExplicitContact``. The
tests have two stand-ins with the same calls: ``FakeContact`` (``tests/explicit/contact_fake.py``) and ``WallContact``
(``tests/explicit/impact_cases.py``).

This text was written from the code (the builders' own description of the interface was never in the repository),
and ``tests/explicit/test_contact_contract.py`` holds its names against the code: against the three contact objects,
and against what ``run_explicit`` takes from a contact object that notes what it is asked for. A call, a state array
or a record key that is added, renamed or dropped in one place and not here fails there, and so does a record key
whose unit, or whose value when it is left out, is not what this text says. That is why it is a module
and not a text file beside the code: the tests read the names from it, as they read the ``explicit_`` options from
``fea.explicit.extras``. Like that table it imports nothing of the engine, so reading it costs nothing.

Building. The solver calls the builder once, before the first step, with the keywords of ``BUILDER_KEYWORDS``::

    builder(mesh, materials, pairs=, walls=, device=, dtype=, mass=, stable_dt=, held=, displacement=,
            step_factor=[, options=])

``pairs`` and ``walls`` are those of the ``ContactSetup``, as tuples; ``options`` is passed only when the set-up has
one. ``device`` is the Warp device of the run and ``dtype`` its working precision, ``"float32"`` or ``"float64"``.
``mass`` is the lumped mass of every node in kg, with any mass that mass scaling added. ``stable_dt`` is
``2 / omega_max`` of the elements at the start in s: no safety factor and no damping is in it. ``held`` is one
int32 per node: bit ``c`` is set when component ``c`` of the node is fixed or follows a prescribed motion (a node
that sliding planes leave no direction to move in has all three; a node that slides in a plane has none for it).
``displacement`` is the displacement at t = 0 in m, (n_nodes, 3): zero but where a prescribed motion starts off
zero. ``step_factor`` is what the linear bulk viscosity ``b1`` of the run leaves of the stable step of an element,
``sqrt(1 + b1^2) - b1``.

The calls of a run, in their order.

1. The builder. Then, in a run with stiffness-proportional damping only, ``set_stiffness_damping(beta)``
   (``WithStiffnessDamping``). Then the solver takes ``force`` and ``state``, once: they must stay the same arrays
   for the whole run.
2. ``begin_chunk(u, v, 0.0, 0)`` and one ``step(u, v, scal)`` for the forces at t = 0. The step size in ``scal`` is
   zero in this call, so it adds no work and no impulse. What it leaves in ``scal[2]`` is the stable step the run
   starts from (``ExplicitResult.stable_dt_estimate``).
3. On a card, ``step(u, v, scal)`` once more while the step is recorded (see "The captured step"): nothing is
   worked out in this call.
4. ``record()`` for t = 0.
5. For every chunk of ``n`` steps of size ``dt``: ``begin_chunk(u, v, dt, n)``, then ``step(u, v, scal)`` once in
   every step. A chunk that is repeated (see "Rollback") starts with ``begin_chunk`` again.
6. ``record()`` at every energy record: between two chunks, after a chunk that was kept, never inside one.
7. ``report``, when the result is made (also the result of a run that stopped early).

``u``, ``v`` and ``scal`` are the solver's own arrays, the same objects in every call: the displacement of every
node (float64 3-vectors, m), its velocity (3-vectors in the working precision, m/s) and the control array of the
run (four float64, see "The time step").

Inside a step the order is: half kick and drift of the nodes, the element kernel, ``step`` of the contact object, the
loads that follow the shape, and the nodal update, which reads ``force``. So ``step`` sees the displacement
``u(n+1)`` and the half-step velocity ``v(n+1/2)``, and its force is that of ``t(n+1)``.

The captured step. On a card the solver records one step as a CUDA graph and plays it back for every step. The body
of ``step`` then runs twice in a whole run, for the forces at t = 0 and when the step is recorded; after that only
the kernel launches it made are run again, on the arrays and with the numbers they were given. So ``step`` may do
nothing but launch kernels on arrays that stay the same objects, and whatever changes from step to step it reads on
the device (the time and the step size are in ``scal``). It may not read anything back, make arrays, or let the
host decide by a value on the device. On Warp's CPU device nothing is recorded and the body runs in every step.
``begin_chunk`` and ``record`` are outside the recorded step and are free of these limits.

Rollback. With a contact object the stable step can fall inside a chunk (nodes meet), so the solver keeps a copy of
everything a chunk changes and repeats a chunk whose step turned out too large for it: before a chunk of more than
one step it copies every array in its own state and in ``state`` of the contact object, and for a repeat it copies
them back, halves the number of steps and takes the lower bound (not with ``dt_fixed``, and not with
``max_chunk_steps`` 1: there is nothing to repeat). ``state`` must therefore hold every device array that a step
changes and that a later step or a record reads again: forces of the step before, sums since the start, the history
of friction, counts, and whether an entry was open or closed, where a step passes over the entries that stay open
(it then leaves their other arrays as they are, so a wrong word there keeps a stick spring and a force alive that
change the forces once the entry closes again). What every step works out afresh from ``u`` and ``v`` need not be
in it, and neither need what ``begin_chunk`` builds, because the solver calls ``begin_chunk`` again after it has
copied the state back. What a contact object keeps on the host is not rolled back. ``record`` is only called after
a chunk that was kept, so what it reads never belongs to a chunk that was taken back. ``EXPLICIT_CONTACT_STATE``
names what the contact module keeps in ``state``, and the test takes a chunk back with each of them left out in
turn: every one is missed by the bits of the motion or of the record. That the solver copies ``state`` and copies it
back is held by a run that repeats chunks, in ``tests/explicit/test_impact_hook.py``.

The time step. The solver has one number for the largest stable step of the state of a step, ``scal[2]`` (``scal``
is the float64 control array the kernels of a run share; its slots are ``SCAL_TIME`` to ``SCAL_DT_CHUNK`` below, the
names of ``fea.explicit.kernels``). At the start of a step it is set to "no bound", the element kernel lowers it to
the bound of the elements (with the factor of the bulk viscosity, and of the stiffness damping, in it), and ``step``
must lower it to what elements and contact allow together. With ``Omega^2`` the highest frequency squared that the
contact springs add (their stiffness over the nodal mass)::

    scal[2] = 1 / sqrt(1 / scal[2]^2 + Omega^2 / (4 step_factor^2))

which is ``step_factor * 2 / sqrt(omega_e^2 + Omega^2)``: the contact stiffness counts as damped like that of the
elements. The contact module and ``WallContact`` do this. With stiffness damping the factor depends on the
frequency, and the contact module works the sum out as ``fold`` in ``fea.explicit.contact_kernels`` says.
``FakeContact`` leaves ``step_factor`` out (its springs have no damping), so with bulk viscosity its bound is longer
than this rule gives. ``step`` never writes the other slots, and it lowers ``scal[2]`` or leaves it. It does not
raise it, but for rounding in one case: when the options of the contact module set its frequency floor to zero and
nothing is in contact, its rule adds nothing, and the bound comes back from the rule a few units in the last place
higher or lower than it went in (measured: at most 2.2e-16 of it higher without stiffness damping and 8.9e-16 with).
With the floor the contact module sets itself, and in the two stand-ins, the rule adds a frequency in every call and
the call lowers the bound (measured for the contact module with bounds from 0.05 to 1 of the stable step of the
start: by 7.8e-5 of the bound at least, and by less the shorter the bound; at 1e-8 of that stable step the fall is
below rounding and the bound is left as it is). The solver reads ``scal[2]`` after the forces at t = 0 and after
every chunk, and takes ``dt_safety`` times it as the next step (unless ``dt_fixed`` sets the step); ``scal[3]`` is
the smallest value any step of the chunk started from, and a chunk whose step was above
``dt_safety + CHUNK_SAFETY_BLEND (1 - dt_safety)`` (``fea.explicit.solver``) times that is the one that is repeated.
So contact limits the step through ``scal[2]`` alone. ``limit_dt`` (``WithStepLimit``) is the same rule on the host,
for a caller that picks a step before the first step; the solver does not call it.

Energy. The solver takes the key ``nodal_work`` of the record as the work the contact forces have done on the free
dofs and takes it off its total, like the external work. It must be summed in every step by the rule the solver
uses for its own work, ``dt / 2 * v(n+1/2) * (force of the step before + force of this step)``, or the balance of a
run with contact does not close. The work on held dofs is carried by the supports (it is part of the reaction
forces, through ``force``) and is not in the balance.

The record. ``record()`` returns a dict with the keys of ``RECORD_KEYS``, which says for each its unit, what the
solver takes when a contact object leaves it out, where the solver puts it and what it means. The units are those
of ``UNITS``. The test holds them for the contact module by a change of units: it describes one scene a second time
with other numbers for the metre, the kilogram and the second, and every value of the record must change by the
powers of the three that its unit has. A record with ``missed`` above zero stops the run (``SolverError`` code
``contact_search``); the largest ``released`` of a run is named in the notes of the result.

The two impulses go together. The solver takes them from the record only when both keys of ``IMPULSES`` are in every
record of the run. If one of them is missing from any record, it sums both from the forces at the records by the
trapezoid rule, what the contact object gave for the other is not used, and
``ExplicitResult.contact["impulse_every_step"]`` is False. So a contact object that has walls and no pairs gives a
``pair_impulse`` without rows, shape (0, 3), to have its wall impulse taken.

The stored steps. Besides the histories of ``ExplicitResult.energy`` and ``ExplicitResult.contact``, the solver puts
the last record into the ``meta`` of every step it stores (``ExplicitResult.steps``): the five energies under their
keys of the energy history (``meta["contact_work"]`` and so on), and the keys of ``STORED_STEP_KEYS`` as the dict
``meta["contact"]``, the forces as lists.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Protocol, runtime_checkable

#: Keywords of the builder call, in its order; ``options`` is added when the ``ContactSetup`` has options.
BUILDER_KEYWORDS = ("pairs", "walls", "device", "dtype", "mass", "stable_dt", "held", "displacement", "step_factor")

#: Slots of ``scal``, as ``fea.explicit.kernels`` names them.
SCAL_TIME = 0  # the time the step leads to, s
SCAL_DT = 1  # the size of the step, s; 0 in the call for the forces at t = 0
SCAL_DT_LAST = 2  # the stable-step bound of this step, s: the one slot ``step`` writes
SCAL_DT_CHUNK = 3  # the smallest bound a step of this chunk started from, s


@runtime_checkable
class ContactObject(Protocol):
    """What ``run_explicit`` takes from the object a contact builder returns, in every run with contact."""

    #: Device array of one 3-vector per node of the mesh in the working precision: the contact force on every node in
    #: N, as the last ``step`` left it. The nodal update of the solver adds it to the other forces, and the reaction
    #: force of a held dof has it. It belongs in ``state`` when a step reads the force of the step before (the work
    #: by the trapezoid rule does).
    force: Any
    #: List of the device arrays that are rolled back with a repeated chunk (see "Rollback" above).
    state: list
    #: What was set up and found at the start: a dict with the key ``notes``, or an object with the attribute
    #: ``notes`` (a list of sentences; they go into the notes of the result). Of an object the solver reads the
    #: attributes of ``REPORT_ATTRIBUTES`` below, of a dict the key ``notes`` alone. The result keeps the report
    #: as ``ExplicitResult.contact["report"]``, and the study layer takes it into the summary of a study: a dict as
    #: it is, an object through its ``to_dict()``.
    report: Any

    def begin_chunk(self, u, v, dt: float, n: int) -> None:
        """Get ready for the next ``n`` steps of size ``dt`` s, from the displacement ``u`` and the velocity ``v`` of
        the start of the chunk. Outside the recorded step: this is the place for a search, for work on the host and
        for anything else a step may not do. Called with ``dt`` 0.0 and ``n`` 0 before the forces at t = 0, and
        again before the repeat of a chunk that was taken back."""

    def step(self, u, v, scal) -> None:
        """Write ``force`` for the displacement ``u`` = u(n+1) and the half-step velocity ``v`` = v(n+1/2), and lower
        ``scal[2]`` to the stable step that elements and contact allow together. Kernel launches only (see "The
        captured step" above)."""

    def record(self) -> dict[str, Any]:
        """Energies, forces and counts as they stand after the last step: a dict with the keys of ``RECORD_KEYS``.
        It may read from the device, and it may set its counts "since the last record" back."""


@runtime_checkable
class WithStiffnessDamping(Protocol):
    """A call ``run_explicit`` makes only in a run with stiffness-proportional damping. A contact object without it
    is refused in such a run (``NotSupportedError`` code ``contact_stiffness_damping``), and is fine in every other.
    Of the three contact objects only the contact module's has it."""

    def set_stiffness_damping(self, beta: float) -> None:
        """Take the stiffness damping ``beta`` (s) of the elements into the rule for the stable step. Called once,
        after the builder and before the first ``begin_chunk``."""


@runtime_checkable
class WithStepLimit(Protocol):
    """A call ``run_explicit`` does not make. The contact module's object and both stand-ins of the tests have it,
    for a caller that sets the step itself (the tests' own integrator, and the test of the hook)."""

    def limit_dt(self, dt_elements: float) -> float:
        """The stable step in s with contact, from the stable step ``dt_elements`` of the elements alone: the rule of
        ``step`` on the host, for the contact frequency the object allows for before anything touches."""


#: What ``run_explicit`` reads of a ``report`` that is an object and not a dict: the attribute and what it is for.
REPORT_ATTRIBUTES = {
    "notes": "a list of sentences: they go into the notes of the result",
    "scheme": "looked for only when a record had contacts deeper than the cut-off depth (``released``): the note on them speaks "
              "of contact points when this is \"points\", and of nodes when it is anything else or not there",
}

#: The record says this for a key the run cannot do without.
NEEDED = "needed"
#: ... and this for a key the solver does not read: it is for the caller that drives the contact object itself.
NOT_READ = "not read"
#: ... and this for an impulse: without it in every record the solver sums both impulses itself (see "The record").
FROM_FORCES = "both impulses summed from the forces at the records"
#: The impulses that go together, each with the force it is then summed from.
IMPULSES = {"wall_impulse": "wall_force", "pair_impulse": "pair_force"}


#: The units of the record, each with its powers of the metre, the kilogram and the second. "count" is a whole number,
#: "1" a ratio.
UNITS = {"J": (2, 1, -2), "m": (1, 0, 0), "N": (1, 1, -2), "N s": (1, 1, -1), "count": (0, 0, 0), "1": (0, 0, 0)}


class RecordKey(NamedTuple):
    """One key of the dict ``record()`` returns."""

    unit: str  # one of ``UNITS``
    without: str  # what the solver takes when the key is left out: "0", "no rows", ``FROM_FORCES``; or ``NEEDED``; or ``NOT_READ``
    goes_to: str  # the key of ``ExplicitResult.energy`` ("energy: ...") or ``ExplicitResult.contact`` ("contact: ...") it becomes
    meaning: str


#: The keys of the record, in the order the contact module writes them. Sums "since the start" run over every step
#: of the run; counts "since the last record" are set back by ``record()``. A force or an impulse has one row of
#: three components per wall or pair, in the order of the set-up.
RECORD_KEYS: dict[str, RecordKey] = {
    "nodal_work": RecordKey("J", NEEDED, "energy: contact_work",
                            "Work of the contact forces on the free dofs since the start. The balance takes it off the total."),
    "nodal_work_held": RecordKey("J", NOT_READ, "",
                                 "Work of the contact forces on the held dofs since the start. The supports carry it."),
    "penalty": RecordKey("J", "0", "energy: contact_penalty",
                         "Energy stored now in the penalty springs, the stick springs of friction among them. It can come back."),
    "friction": RecordKey("J", "0", "energy: contact_friction", "Energy that friction has taken out since the start."),
    "wall_work": RecordKey("J", "0", "energy: contact_wall_work", "Work that moving rigid walls have done on the model since the start."),
    "energy_error": RecordKey("J", "0", "energy: contact_energy_error",
                              "Energy the contact made (+) or lost (-) since the start: the work on all dofs, less what the walls put in, "
                              "plus what friction took out and what the springs hold more than at the start."),
    "max_penetration": RecordKey("m", "0", "contact: max_penetration",
                                 "The deepest contact that is closed now. A depth the contact carries without force (a start overlap taken as "
                                 "touching) is part of it."),
    "active": RecordKey("count", "0", "contact: active",
                        "Contacts that are closed now: nodes against a surface or a wall, with the scheme \"points\" contact points."),
    "released": RecordKey("count", "0", "contact: released",
                          "Contacts that are now deeper than the cut-off depth and went there during the run: they get no force."),
    "missed": RecordKey("count", "0", "contact: missed",
                        "Times since the last record that the search could not stand for its lists: overrun + dropped + too_fast. "
                        "Above zero the run stops."),
    "overrun": RecordKey("count", "0", "", "Of those: nodes, in a step, further from where the chunk began than the search tree was grown for. "
                                       "Read for the reason of a stop only."),
    "dropped": RecordKey("count", "0", "", "Of those: candidate lists that were too short for the facets near a node. Read for the reason of a stop only."),
    "too_fast": RecordKey("count", "0", "", "Of those: chunks in which two sides closing at the largest nodal speed could cross the smallest cut-off "
                                        "depth within one step. Read for the reason of a stop only."),
    "searches": RecordKey("count", NOT_READ, "", "Steps since the last record in which the candidate lists were built anew inside a chunk."),
    "wall_force": RecordKey("N", "no rows", "contact: wall_force", "Force on the model from every rigid wall now, (n_walls, 3)."),
    "pair_force": RecordKey("N", "no rows", "contact: pair_force",
                            "Force on side a from side b of every surface pair now, (n_pairs, 3). One surface against itself has both "
                            "sides in one sum: they cancel."),
    "wall_impulse": RecordKey("N s", FROM_FORCES, "contact: wall_impulse",
                              "Impulse on the model from every rigid wall since the start, summed in every step, (n_walls, 3). "
                              "Taken only together with pair_impulse."),
    "pair_impulse": RecordKey("N s", FROM_FORCES, "contact: pair_impulse",
                              "Impulse on side a from side b of every surface pair since the start, summed in every step, (n_pairs, 3). "
                              "Taken only together with wall_impulse."),
    "frequency_ratio": RecordKey("1", "0", "contact: frequency_ratio",
                                 "The highest contact frequency squared of any step since the last record, over the highest element "
                                 "frequency squared at the start, (2 / stable_dt)^2."),
}

#: The keys of the record that the solver also puts into ``meta["contact"]`` of every stored step, in its order.
STORED_STEP_KEYS = ("max_penetration", "active", "released", "wall_force", "pair_force")

#: What the contact module's object (``fea.explicit.contact.ExplicitContact``) keeps in ``state``, in its order, for
#: both schemes: the name of the array on the object and what a later step or a record reads from it. An entry is a
#: node against a surface (``s_``) or against a wall (``w_``); with the scheme "points", a contact point.
EXPLICIT_CONTACT_STATE: dict[str, str] = {
    "force": "contact force on every node of the mesh in the last step, N: the next step needs it for the work",
    "work": "work of the contact forces on every contact node since the start, J: on its free and on its held dofs",
    "stat": "counts of the search and of the step limit since the last record, and the word that the lists must be built anew",
    "s_ft": "friction force of every entry in the last step, N: the stick spring goes on from it",
    "s_es": "energy in the stick spring of every entry, J",
    "s_off": "depth every entry carries without force, m: a start overlap taken as touching, or a contact that was found late",
    "s_en": "energy stored in the springs of every entry now and taken out by its friction since the start, J",
    "s_stat": "whether every entry was open, closed, behind the cut-off since the start or released in the last step",
    "s_f": "force of every entry in the last step, N: for its impulse and for the force of its pair",
    "s_imp": "impulse of every entry since the start, N s",
    "w_imp": "the same for the entries against walls, N s",
    "w_ft": "friction force of every entry against a wall in the last step, N",
    "w_es": "energy in its stick spring, J",
    "w_off": "depth it carries without force, m",
    "w_fprev": "its force in the last step, N: for its impulse, for the work of a moving wall and for the force of its wall",
    "w_en": "energy stored in its springs now, taken out by its friction since the start, and put in by its moving wall since the start, J",
    "w_stat": "whether it was open or closed in the last step: with the scheme \"points\" a step passes over a point that is open and was open",
}

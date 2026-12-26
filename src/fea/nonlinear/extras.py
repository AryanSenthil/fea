"""The keys the in-house nonlinear solver reads from ``study.solver.extra``: name, default, meaning.

This table is the one place these defaults are written: ``fea.nonlinear.driver`` takes its constants from it, and
the unknown-key check and the descriptions read it. It imports nothing, so reading it costs nothing. Its keys act in
``nonlinear_static`` studies on the in-house path only; a key that starts with ``nl_`` and is not here is refused.
The ``nl_tie_`` keys are not controls of the driver: the tie builder (``fea.fem.ties``) reads them, and only a study
that gives ``nl_tie_method`` has its bonded contacts between separate meshes tied here. The ``nl_contact_`` keys are those of
``fea.nonlinear.contact.ContactOptions``, and only a study that gives ``nl_contact_method`` has its contacts that open or slide solved here.
"""

from __future__ import annotations

from typing import Any

#: The key that names the stored result of a stopped run to go on from (``fea.nonlinear.study``).
RESTART_OPTION = "nl_restart_from"
#: The key that asks this solver to tie bonded contacts between separate meshes, and the start of every tie key
#: (``fea.fem.ties.NONLINEAR_PREFIX``). Without ``TIE_OPTION`` such a contact is refused and the other tie keys do nothing.
TIE_OPTION = "nl_tie_method"
TIE_PREFIX = "nl_tie_"
#: The key that asks this solver for contacts that open or slide, the one value it takes, and the start of every contact key: what follows
#: it is a field of ``fea.nonlinear.contact.ContactOptions``. Without ``CONTACT_OPTION`` a contact that can open or slide is refused.
CONTACT_OPTION = "nl_contact_method"
CONTACT_METHOD = "stiffness"
CONTACT_PREFIX = "nl_contact_"

#: key -> (default, what it does). ``None``: the text says what happens when it is not given.
EXTRA_OPTIONS: dict[str, tuple[Any, str]] = {
    # older names of fields of ``study.nonlinear``: a control given both ways is refused
    "nl_residual_tolerance": (1.0e-8, "Newton stops when the out-of-balance force is below this share of the applied force (older name of nonlinear.residual_tolerance)."),
    "nl_correction_tolerance": (1.0e-6, "Newton stops when the last correction is below this share of the displacement change (older name of nonlinear.correction_tolerance)."),
    "nl_max_iterations": (20, "Newton iterations allowed in one increment before it is cut (older name of nonlinear.max_iterations)."),
    "nl_arc_length": (False, "Follow the equilibrium path through a limit load by arc length (older name of nonlinear.arc_length)."),
    "nl_load_stiffness": ("auto", "What a follower pressure adds to the stiffness: auto, symmetric, full or none (older name of nonlinear.load_stiffness)."),
    "nl_pressure": (None, "follower: a pressure stays normal to the deformed face; dead: it keeps its first direction and area (older name of nonlinear.pressure). Not given: follower with large deformation, else dead."),
    # the material model and the element rule
    "nl_model": ("auto", "Material model of every body by name (linear_elastic, j2_small, svk, neo_hookean, hencky, j2_log); auto takes it from large_deformation, plasticity and the materials."),
    "nl_rule_points": (4, "Integration points per element: 4, 14, 15 or 24. Not given: what solver.integration says (standard 4, full 15)."),
    "nl_element_device": ("auto", "Where the elements are computed: auto (a usable GPU from 1,000 elements on), gpu or cpu. It changes the time, not the answer."),
    # Newton's method
    "nl_linear_bypass": (1.0e-2, "A residual below this share of its tolerance is accepted without the correction test (a linear increment)."),
    "nl_line_search": (True, "Shorten a Newton step that does not lower the out-of-balance force."),
    "nl_line_search_tolerance": (0.8, "Line search: a step is accepted when the work left is below this share of its value before the step."),
    "nl_line_search_steps": (5, "Line search: trial lengths allowed per Newton step."),
    "nl_divergence_factor": (1.0e3, "An increment is given up when its residual exceeds this many times its first value (or 1, if that is larger)."),
    # load increments
    "nl_cut_factor": (0.25, "An increment that failed is tried again at this fraction of its size."),
    "nl_growth_factor": (1.5, "After an easy increment the next one is this much larger."),
    "nl_grow_iterations": (5, "An increment counts as easy up to this many iterations."),
    "nl_shrink_factor": (0.75, "After a hard increment the next one is this much smaller."),
    "nl_shrink_iterations": (10, "An increment counts as hard above this many iterations."),
    "nl_load_points": ((), "Load factors (above 0, up to 1) that an increment must end on exactly."),
    "nl_output_every": (1, "Keep a result step for every n-th converged increment; the last one is always kept."),
    RESTART_OPTION: (None, "Go on from the last converged state of a stopped run of this study on this mesh: the absolute path of the folder of its stored result "
                           "(<workspace>/results/<result id>). Not given: the run starts at no load."),
    # ties between separate meshes (fea.fem.ties): only with nl_tie_method
    TIE_OPTION: (None, "Tie bonded contacts between separate meshes in this solver: mortar (a uniform stress passes exactly) or collocation "
                       "(as CalculiX *TIE; the stress at the joint can be off by tens of percent). Not given: such a contact is refused here."),
    "nl_tie_dependent": ("auto", "Tie (with nl_tie_method): which side of a bonded contact follows the other: a, b, or auto (the side without "
                                 "supports, else the finer mesh, else the smaller area)."),
    "nl_tie_position_tolerance": (None, "Tie (with nl_tie_method): largest distance in m between the two sides of a bonded contact that still "
                                        "counts as touching. Not given: 2.5 % of the element edge length of the dependent side."),
    # contact (fea.nonlinear.contact): only with nl_contact_method
    CONTACT_OPTION: (None, "Solve contacts that open or slide here: stiffness (the sides press through a stiff layer, may part, and slide a little). "
                           "Not given: refused here. If refused, backend 'auto' runs the study on CalculiX; backend 'inhouse' says why instead."),
    "nl_contact_following": ("auto", "Contact (with nl_contact_method): the side that carries the contact points: a, b, or auto (the finer mesh, else the "
                                     "smaller area, else a)."),
    "nl_contact_stiffness": (None, "Contact (with nl_contact_method): contact stiffness in Pa/m; the sides overlap by the pressure over it. Not given: "
                                   "nl_contact_stiffness_factor sets it."),
    "nl_contact_stiffness_factor": (10.0, "Contact (with nl_contact_method): the stiffness is this many times the softer Young's modulus over the edge length of "
                                          "the contact mesh."),
    "nl_contact_reach": (None, "Contact (with nl_contact_method): largest starting gap in m at which two faces are paired. Not given: one mean element edge "
                               "of the following side."),
    "nl_contact_slip_limit": (None, "Contact (with nl_contact_method): the run stops when closed sides have slid farther than this share of an element edge "
                                    "(at most 0.3). Not given: 0.03."),
    "nl_contact_stick_stiffness": (None, "Contact with friction (with nl_contact_method): stick stiffness in Pa/m; a sticking joint gives by the shear over it. "
                                         "Not given: nl_contact_stick_ratio sets it."),
    "nl_contact_stick_ratio": (1.0, "Contact with friction (with nl_contact_method): the stick stiffness is this many times the contact stiffness."),
    # arc length: only with nonlinear.arc_length
    "nl_arc_length_initial": (None, "Arc length: first arc in m (norm of the displacement change of all nodes). Not given: what nonlinear.initial_increment would make it."),
    "nl_arc_length_max": (None, "Arc length: largest arc in m. Not given: only nonlinear.max_increment limits it."),
    "nl_arc_full_load_stop": (True, "Arc length: stop when the path first reaches the full load on a rising branch."),
    "nl_arc_increments": (None, "Arc length: stop after this many increments, wherever the load is then. Not given: no such stop."),
    "nl_arc_stop_displacement": (None, "Arc length: stop when the largest displacement reaches this, in m. Not given: no such stop."),
    "nl_arc_branch": ("report", "Arc length, at a buckling point: report it and stay on the path, or switch to the buckled path."),
}


def default_of(name: str) -> Any:
    """The default of one key of the table."""
    return EXTRA_OPTIONS[name][0]

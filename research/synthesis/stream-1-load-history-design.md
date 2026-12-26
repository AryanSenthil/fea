# Stream 1, main work item 2: load histories and the in-house quasi-static study

Design only. No code was changed for it. "Measured" means run for this document with scratch scripts outside the
repository, on the code of commit 468798f and CalculiX 2.24. "Read" means read in the code and not run. Line numbers are
those of that commit. Stress is in units of the yield stress `Y` where it says so.

Goal: a load goes up and down inside one run, in the driver, then through a study, and an autofrettage case (load past
yield, unload, compare the residual state with a closed form and with CalculiX) proves it.

## 0. What the measurements decided

1. The driver's `f_ext` may already be a function of the load factor, and load, unload works with it today. What is
   missing: histories for follower loads, thermal strain and prescribed values under `constraints`, the step list, and
   the study layer.
2. **The first increment after a reversal needs a fresh tangent.** The predictor uses the tangent of the last accepted
   iteration, which is the plastic loading tangent. Unloading is elastic. Near collapse that tangent is almost singular
   and the predictor is far off. Evaluating the tangent again at the same displacement with the committed plastic state
   gives the elastic one. Thick sphere, first unloading increment (0.1 of the event):

   | case | pressure / Y | collapse / Y | iterations as today | with the fresh tangent |
   |---|---|---|---|---|
   | b/a = 2, plastic to 1.3 a | 1.008 | 1.386 | 2 | 1 |
   | b/a = 2, plastic to 1.6 a | 1.265 | 1.386 | 7 | 1 |
   | b/a = 2, plastic to 1.9 a | 1.379 | 1.386 | 20, failed and cut, then 9 | 1 |
   | b/a = 3, plastic to 1.9 a | 1.781 | 2.197 | 6 | 1 |

   The final displacements agree to 1e-15, so this changes the speed and the cutbacks, not the answer.
3. **A hold (no load changes) can never converge when Newton is asked to go to round-off.** The correction test divides
   by the movement of the increment, which is itself round-off. With `correction_tolerance` 1e-10 and `linear_bypass`
   1e-30, a hold after yielding was cut until the run stopped, with the relative residual at 1.1e-14. With the default
   controls it passes, because the bypass accepts it. Section 2.6 adds a floor.
4. **CalculiX has the same trouble at a reversal and cannot help itself with DIRECT.** Two tied blocks past yield,
   `*STATIC, DIRECT` with increments of 0.1 through the reversal: CalculiX diverged in the first unloading increment in
   all six runs tried (three loads, either side following). With 50 unloading increments, or automatic ones, it ran, and the two programs then agreed
   (section 5.6). A parity deck must be built that way.
5. The plastic strain does not depend on how the unloading is divided when unloading is elastic, but it does depend on the
   loading increments: on the sphere mesh, increments of 0.5, 0.1 and 0.02 gave plastic strains 2e-4 to 4e-4 apart and
   stresses up to 1.2e-3 apart. Equal loading increments are part of any parity problem, as was found for ties.

## 1. Meaning

One meaning for the in-house solver, CalculiX and the explicit engine.

### 1.1 Rules

- **Time axis.** The event runs from 0 to `transient.duration`, in seconds. In a static run time only orders the
  states: there is no inertia, no rate effect and no damping. Two studies whose times differ by one common factor have the same
  answer.
- **Value of an item at time t** = its value in the study times its factor `g(t)`. For a temperature field load the factor
  multiplies `T - reference_temperature`, and for a temperature change it multiplies `delta`, so what is scaled is always
  the strain and never the absolute temperature.
- **With an amplitude:** `g` is linear between the points. Before the first and after the last point it is constant at the
  value of that point.
- **Without an amplitude:** `g(t) = t / duration`, for loads and for prescribed displacements. In a dynamic study it is 1
  from time zero, which this work does not touch.
- **At time zero** the part is unloaded, whatever `g(0)` is. If `g(0)` is not zero, that share is applied within the first
  increment. A constant history `[(0, 1)]` is therefore a load that is put on at once and stays on.
- **A result step** is a state in equilibrium at a stated time: kind `time`, value in seconds.

### 1.2 Where the contract is silent or the engines differ

| Question | Contract | CalculiX path | Explicit engine | Chosen |
|---|---|---|---|---|
| Item without amplitude, quasi-static | says it for gravity in a dynamic event only (core/study.py:216) | ramps over the event: default of `*STATIC`; steps_nonlinear.py:17 | ramps over the event: study_plan.py:301-313, 640 | ramp |
| Outside the points | silent (core/study.py:396) | constant | constant (`np.interp`) | constant |
| Two points at one time (a jump) | silent | refused, `amplitude_order` (steps_nonlinear.py:328-331) | accepted, the later point counts, as fem/loads.py:144-150 says | refused: a static run cannot take a jump in the middle of an event in smaller pieces |
| Point before time 0 | silent | refused, `amplitude_order` (:332) | accepted | refused |
| No points | silent | `empty_amplitude` (:327) | `bad_amplitude` (fem/loads.py:138) | `empty_amplitude` |
| Amplitude in `nonlinear_static` | allowed by the model | refused, `amplitude_in_static` (:586) | type not run | allowed in-house when `transient.duration` is given |
| Points after the duration | silent | left out of the output times without a word (:362) | not reached | the event ends at the duration; the run notes it |
| Several histories for temperature | silent | one only, `temperature_histories` (:235) | not checked here | any number |
| Two supports on one direction | silent | the later one wins (ccx/bc.py) | refused when histories or values differ (study_plan.py:487) | refused when the values differ at any time |
| Times of result steps | "time between two stored states" | multiples of the interval, every amplitude corner, the end (:341-368) | the start, multiples of the interval, the end; corners only by chance (explicit/solver.py:602) | those of CalculiX |

The choice for a jump follows CalculiX, whose users get the same answer for the same study. Two points a short time apart say
the same thing and can be cut.

**nonlinear_static with amplitudes.** The duration must be given. CalculiX's period of 1 for this type is not taken as a default,
because a history that goes on after 1 s would then lose its end. The type means the same event as
`quasi_static` with the implicit scheme and differs in one thing: a result step for every increment when no
`transient.output_interval` is given, as this type does today.

**Why the kind of a step is `time` in both types.** `studies/evidence.py:265-274` and `results/query.py:871-876`
multiply all loads by `step.value` for steps of kind `static` and `increment`. With a history that product is wrong. Steps of kind `time` are
left out there, and CalculiX's quasi-static steps have this kind already (ccx/solve.py:998).

## 2. Driver

### 2.1 The variable stays the load factor

The driver goes on running a number `lam` from 0 to 1. With a history `lam` is the **fraction of the event**, `t /
duration`. Increment sizes, `load_points`, reports, cancel, cutbacks and `resume` keep their meaning. The driver never sees seconds.

### 2.2 The interface that package A leaves (stable: package B builds on it)

New file `src/fea/nonlinear/history.py`, exported from `fea.nonlinear`:

```python
@dataclass(frozen=True)
class PiecewiseLinear:
    """A value given at rising fractions of the event, linear in between and constant outside."""
    at: np.ndarray      # (m,), rising, within 0..1
    values: np.ndarray  # (m,) factors, or (m, k) vectors
    def __call__(self, lam: float) -> float | np.ndarray: ...

@dataclass(frozen=True)
class LoadHistory:
    """How the loads of one run change over the event. Everything is a function of the fraction 0..1."""
    points: tuple[float, ...] = ()       # corners: increments end on each
    turns: tuple[float, ...] = ()        # corners at which a factor turns round (2.4); a subset of points
    results: tuple[float, ...] | None = None  # increments end here and only these are kept; None: controls.output_every
    follower: tuple[PiecewiseLinear, ...] = ()  # one factor per follower load, in the order of ``follower``
    thermal: Callable[[float], np.ndarray] | None = None   # strain, in the shapes of ``thermal_strain``
    held: Callable[[float], np.ndarray] | None = None      # u0 of the supports alone, (n_dof,), global axes, m

def turning_points(factors: Sequence[PiecewiseLinear]) -> tuple[float, ...]: ...
```

`solve_nonlinear(..., history: LoadHistory | None = None)` is the only new argument. The dead load stays `f_ext`, given as a
function of `lam`, which it may be today.

With `history` given:

- `thermal_strain` must be `None` (the history has it), else `InputError` `history_input_twice`;
- the number of factors must equal the number of follower loads, else `InputError` `history_mismatch`;
- without `held`, prescribed values grow with `lam` as today; `held` needs `constraints`;
- a point that is not in 0..1 or not finite is an `InputError` `history_mismatch`.

**Existing calls are unchanged.** Every new branch is behind `self.history is None`. The proof is the existing tests of
`tests/nonlinear`, none of which is edited, and one new test that compares a run without a history with stored numbers bit for bit
on the CPU kernel.

### 2.3 Changes in the driver, place by place

| Place (driver.py) | Today | With a history |
|---|---|---|
| `evaluate`, 424 | `lam * self.thermal` | `history.thermal(lam)` |
| `evaluate`, 443 | adds `load.evaluate(..., scale=lam)`, the force at factor 1 | with `s = factor(lam)`: adds `s * load.evaluate(..., scale=s)`, the force as applied |
| `_low_rank`, 457 | scale `lam` | each load its own `s`; a load with `s = 0` is left out |
| `residual`, 490 and `force_scale`, 611 | multiply `f_follower` by `lam` | multiply by `share(lam)`: `lam` without a history, 1 with one |
| fixed values, 312 | `t * prescribed` | `history.held(t)` in the driver's axes, at the held directions |
| `reduction.held_shift` | `lam * shift` | `held_weights @ u_c(lam)` (2.5) |
| `run`, 807 | targets `load_points` and 1 | plus `history.points` and `history.results` |
| `accept`, 794 | every `output_every`-th | with `results`: an increment that ends on one of them, and the last |
| `attempt`, 671 | `ref = self.reference` | re-evaluated at a turn (2.4) |
| `attempt`, 747 | correction test | plus the floor (2.6) |

`residual` stays a static method with the same three arguments; its third one is now the share. `arclength.py` calls it with
`lam` and never has a history, so it needs no other change than the refusal in 2.8.

### 2.4 Increments, corners, cutbacks and reversals

- Every corner of every used history ends an increment. Without that the peak is stepped over: CalculiX's
  automatic increments do it (steps_nonlinear.py:17-19), and then the load peak is never applied and the plastic strain is wrong.
- Cutting and growing stay as they are. A cut increment lands inside a segment, the next one runs on to the corner. Growth
  is not reset at a corner.
- Between two corners everything is linear in `lam`, so cutting an increment always reduces the change of load. There is one
  exception: a factor that is not zero at time 0. That share is there however small the first increment is. If the first
  increment fails for this reason, the hint of `ConvergenceError` says so: "the loads named do not start at zero at time 0;
  let them rise over a short time".
- **State variables at a reversal.** Nothing new is stored. The plastic strain tensor and `peeq` of the last converged state are the
  start of every return mapping, and every trial is taken from them, not from the last iteration. An
  elastic trial inside the yield surface returns them unchanged. `yielding_points` is then 0 and `peeq` is bit for bit the
  same, which is a test. Isotropic hardening has no memory of direction: the model shows no Bauschinger effect (section 7).
- **Tangent at a reversal.** The first attempt that starts at a point in `history.turns` evaluates the reference tangent again at
  the converged displacement, with the committed state and the loads of that point. The points on the yield surface count as elastic there, by the
  same rule as in `start()`. That is one tangent evaluation per turn. Cut attempts from the same turn reuse it.
- `turning_points` gives the corners where the slope of any factor changes its sign, or goes to zero, or leaves zero. A mere
  change of slope is no turn: loading goes on there and the plastic tangent is the better predictor. Where several histories
  disagree the choice can cost iterations and never changes the converged answer.

### 2.5 Follower loads, thermal strain, supports and ties

- **Follower loads.** One `FollowerPressure` per history (section 3), so each has one factor. The load stiffness of each is
  scaled by its own factor. The choice of `auto` load stiffness is made per load at scale 1, as now.
- **Thermal strain.** A function of the fraction, evaluated by the driver at each new `lam`. The predictor already
  evaluates the internal force of the last state with the new temperature (line 673), and that works for any history. The strain must stay
  above -1; the kernel checks its input today.
- **Prescribed values.** `held(lam)` gives `u0` of the supports in global axes. The driver turns it into its axes like
  the constant one (`frame.to_local(u0)[fixed]`, frame.py:242).
- **Across a tie.** The nodes that follow go to `C u_k + C_c u_c(t)`. `TieReduction` has `C_c` (`held_weights`) and gets
  one more input: `held_shift(u, lam, held=None)`, where `held` is the vector of prescribed values at the held directions. With it
  the shift is `held_weights @ held`. The offset of a tie is zero by construction (fem/mpc.py:269, 285), so nothing else
  moves it. The driver checks once that `shift - held_weights @ prescribed` is zero to round-off and otherwise raises `bad_reduction`.
- `moved_masters` in the summary must be true when the shift is non-zero at any corner: at the end of a load, unload history it is
  zero, and the value at `lam = 1` would say "no".

### 2.6 Convergence when the load is near zero

- **Force scale.** Kept as it is. `peak_force` holds the largest scale of the earlier increments, so the residual is
  measured against the size of the event and not against a load that vanishes. Measured on the sphere: at zero load the scale is still
  5350 N while the applied force is zero; with Newton taken to round-off the relative residual ends at 1e-14.
- **Correction floor (history only).** A correction also passes when `||du|| <= 1e-12 * U`, with `U` the largest
  `||u||` of the converged states so far. Named constant `CORRECTION_FLOOR`. Measured, in holds and elastic segments:
  the last `||du||/||u||` is between 1e-16 and 3e-14, so the floor lies 40 times above round-off. The residual test is not touched: both must still pass.
- `NonlinearState` does not store `U`; a resumed run starts it from the norm of its state.

### 2.7 Restart in the middle of a history

`resume` needs nothing new in the driver: the state knows its fraction, and the same `LoadHistory` goes on from there. If the
run stopped exactly on a turn, the first attempt re-evaluates the tangent, which `start()` has just done. Measured: a load, unload run stopped after
7 of 10 increments (fraction 0.7) and resumed gave the same displacement and plastic strain as the run in one go, bit for bit.

A state from a run without a history must not be resumed with one. The driver cannot tell; the marks of the study layer do (3.6).

### 2.8 Arc length with a history: refused

Arc length makes the load factor an unknown that may fall and rise. A history is a function of time, and time does not turn back. The
two are different problems. `ArcLength.__init__` raises `NotSupportedError` with the code it has for this already,
`arc_length_needs_proportional_load`, before it samples anything. The hint: "follow the history under load control, or trace the limit
load with one proportional load".

## 3. Study adapter

### 3.1 What it accepts

`run_nonlinear_study(mesh, study, materials, ...)` called directly takes:

1. `nonlinear_static` without amplitudes: exactly as today.
2. `nonlinear_static` with at least one amplitude on a load or support, and `transient.duration`.
3. `quasi_static` with the implicit scheme, with or without amplitudes.

Cases 2 and 3 are one code path. A `transient` in case 1 is left as it is today.

### 3.2 How a study can ask for it before the routing changes

By the amplitude itself. `studies/run.py:229-240` sends every `nonlinear_static` study to this adapter first, asks its `supported`, and runs it. So
`nonlinear_static` + an amplitude + `transient.duration` runs through `run_study` as soon as package B is in, with backend
`auto` or `inhouse` and no new key. No new `nl_` key is made.

It does not yet run through the `study.run` command: `preflight.py:1304-1310` fails such a study ("every solver refuses it"), and
the command stops on a failed check (commands/study.py:1447-1458). A `quasi_static` study can only be run by calling the adapter directly, because
`run.py:287-294` refuses the implicit scheme in-house. Both are in the patch list (section 8).

### 3.3 From the study to the driver

New file `src/fea/nonlinear/timeline.py`, so that `study.py` grows little:

1. Check the amplitudes (section 4). Take the duration.
2. Make a copy of the study in which every load and support without an amplitude names a ramp `[(0, 0), (duration, 1)]`. From
   here on every item has a history, and the shared functions of `fea.fem` can be asked with `time=`. The copy is never
   stored: the result holds the study as given. It is needed because `amplitude_factor` returns 1, not a ramp, for an item without an amplitude (fem/loads.py:181).
3. **Dead loads:** group by amplitude, assemble each group once at full size, `f_ext(lam) = sum of g_k(t) F_k`.
4. **Follower pressures:** one `FollowerPressure` per amplitude, with all pressures of that history. **Moments:** one
   `FaceMoment` each, as now.
5. **Thermal strain:** one pattern per amplitude, `alpha (T - T_ref)` or `alpha delta`, summed with the factors.
6. **Supports:** call `build_constraints` or `build_tied_constraints` with `time=` at every corner of the histories that the
   supports use, and at 0 and the end. Between corners `u0` is linear, so the interpolation is exact. `T` must be the same at every
   corner; that is checked. Two supports that contradict each other are found at the corner where they do, and since both are linear in between,
   agreement at all corners is agreement at all times. When all supports hold at zero, one call is enough. Measured:
   0.21 s per call for 227,000 nodes; a repeated tied call reuses the kept tie.
7. **Follower pressures and moments** keep the rules of `_load_rules`.

### 3.4 Ties

`_contact_problems` (365) and `_tie_study` accept the event type as well. The tie builder knows only `nonlinear_static` as a nonlinear type
(`option_prefix`, `_large_rotations` in fem/ties.py), so `_tie_study` hands it a copy with that type. The keys stay `nl_tie_...`, the
large-rotation rule holds, and `ties.py` is not edited.

### 3.5 Increments and results

- First increment: `transient.initial_increment / duration` when given, else `nonlinear.initial_increment`. Smallest and largest:
  the shares of `nonlinear`, of the event. The rule of CalculiX's path holds (`0 < smallest <= first <= largest <= 1`, code `bad_increments`).
- `nl_load_points` are added to the corners. They are fractions of the event, and the note of the run says so.
- Result times: `fea.ccx.steps_nonlinear.output_times(study, NonlinearControls())`, imported when needed, so the two
  engines give the same steps for one study. The default controls are passed, so a `ccx_` key does not change an in-house run. For
  `nonlinear_static` without `output_interval`, `results=None`: every increment is kept.
- `max_increments` is raised to twice the number of output times when it is smaller, as for CalculiX (757-764), with a note.
- The driver gives steps of kind `increment` with the fraction as value. After `keep_state` the adapter sets `kind="time"`,
  `value=fraction * duration`, `label="time ... s"`, and `meta["time"]`, `meta["event_fraction"]`,
  `meta["load_factors"]` (the factor of every item by its path, for example `loads[0]`).
- Summary: `study_type` as asked, `times`, `duration`, `load_histories` (the names used); `load_factors_reached` is left out. `reached` and `target` are in
  seconds with `reached_quantity = "time"`. `load_factor` stays the fraction. The provenance has the same `study_type`.
- `max_plastic_strain` and the other headline values are of the last step. For an event the largest over the kept steps is given as well
  (`peak_displacement`, `peak_von_mises_ip`, each with its time), since the end of an unloading is not where the part is worst.

### 3.6 Checks and restart

- `equilibrium`: `applied` is evaluated at the time of the step. The reference is the largest of the load size at this
  step, the reaction size, and the load size at every corner. Today it is the applied size or, when that is zero, the reactions
  (study.py:703). After unloading a part on statically determinate supports both are round-off, and their ratio means nothing.
- `nonlinear_converged`, `nonlinear_cutbacks` and `nonlinear_iteration_limit` come from the increment history in
  fractions, target 1. So a quasi-static card gets the two checks that `gates.py:268` asks for and no runner makes today.
- `restart.py`: `input_marks` adds the used amplitudes and the duration to the mark of the loads and to that of the supports, only when the run has a history. Marks of runs without
  one do not change, so old stored results stay valid. `keep_state` runs before the steps are relabelled
  and records `step_value` in seconds and `study_type`. `read_state` takes both types and compares the last step with `step_value` when it is there. A study of the other
  type, another duration or another history is refused with `restart_study_mismatch`.

## 4. Refusals

One list, made by one function, used by `supported()` and by the run, so that the two cannot disagree. As with ties today: when
one thing stands in the way, the error has the code below; when several do, the code is `nonlinear_study_not_supported` and
`details["reasons"]` lists them all. `supported()` gives the same texts.

| Code | When | Hint |
|---|---|---|
| `nonlinear_study_not_supported` | an amplitude in `nonlinear_static` without `transient.duration`; the text goes on naming the history, as the existing test expects | give transient.duration, the length of the event in s |
| `no_transient` (InputError) | `quasi_static` without `transient` | give transient.duration |
| `bad_time` (InputError) | duration or output interval not positive | give a positive time |
| `empty_amplitude` (InputError) | an amplitude without points | give at least one [time, factor] point |
| `amplitude_order` (InputError) | times that do not rise, or a time before 0 | model a jump as a short ramp |
| `bad_increments` (InputError) | the increment rule of 3.5 is broken | set initial_increment between the smallest and the largest increment |
| `explicit_scheme_not_supported` | `transient.scheme` explicit in this adapter | set the scheme to implicit, or run the quasi_static study with the explicit engine |
| `arc_length_needs_proportional_load` | arc length with any history or in `quasi_static` | load control, or one proportional load |
| `history_output_every` | `nl_output_every` together with output times | use transient.output_interval |
| `conflicting_constraints` (InputError) | two supports contradict each other at some time; the message names the time | remove one, or give both the same history |
| `restart_study_mismatch` (InputError) | going on with another history, duration or type | the hint of today |
| `history_mismatch`, `history_input_twice` (InputError) | driver only, 2.2 | give one factor per follower load; give the thermal strain once |

Kept as they are, by their own texts or codes: sliding contact, general contact, rigid walls, a start velocity, heat conditions,
`temperature_from`, ties that cannot be built.

`conflicting_constraints` needs the mesh. Like the other wrong supports it is raised by the run and not judged by `supported()`.

**Said, not refused:** Rayleigh damping (nothing moves, so there is nothing to damp; preflight.py:1580 warns already), amplitude points
after the duration, a factor that is not zero at time 0. Each is one note in the provenance. A negative damping is `bad_damping`, as in CalculiX's writer.

## 5. Benchmark: autofrettage of a thick sphere

A sphere and not a cylinder: the closed form is exact for a small-strain von Mises material with linear hardening, needs no assumption about the ends, and
von Mises and Tresca agree. A symmetry octant has flat cut faces only.

### 5.1 The problem

Inner radius `a`, outer radius `b`, pressure `p` on the inner face, outer face free. `E`, `nu`, yield stress `Y`, hardening
`H = d(sigma_y)/d(peeq)`. Small strain. The pressure rises to `p` and goes back to 0.

### 5.2 Loaded state

By symmetry the only shear measure is `q = sigma_t - sigma_r`, equal to the von Mises stress. Equilibrium: `d(sigma_r)/dr = 2 q / r`. The
zone `a < r < c` has yielded. The direction of the deviator never changes during loading, so the radial return is exact for any number of increments in the
closed form (not on a mesh, see 0.5).

    beta    = 2 (1 - nu) Y / (E + 2 (1 - nu) H)
    peeq(r) = beta (c^3/r^3 - 1)                 r < c,  else 0
    q(r)    = Y + H peeq(r)                      r < c,  else Y c^3/r^3
    p(c)    = 2 (Y - H beta) ln(c/a) + (2 H beta/3)(c^3/a^3 - 1) + (2 Y/3)(1 - c^3/b^3)

    r >= c:  sigma_r = -(2 Y c^3/(3 b^3)) (b^3/r^3 - 1)
    r <  c:  sigma_r = -p + 2 (Y - H beta) ln(r/a) + (2 H beta c^3/3)(1/a^3 - 1/r^3)
    sigma_t = sigma_r + q
    u(r)    = [(1 - 2 nu) sigma_r r + (1 - nu) Y c^3/r^2] / E

The benchmark chooses `c` and takes `p(c)`, so no equation has to be solved.

### 5.3 After unloading

Elastic unloading adds the elastic answer for `-p`. With `f = p a^3/(b^3 - a^3)`:

    sigma_r += f (b^3/r^3 - 1)
    sigma_t -= f (b^3/(2 r^3) + 1)
    u       -= f (r/E) [(1 - 2 nu) + (1 + nu) b^3/(2 r^3)]
    peeq      unchanged

### 5.4 Range without reverse yielding

- First yield: `p_e = (2 Y/3)(1 - a^3/b^3)`. Collapse for `H = 0`: `2 Y ln(b/a)`.
- After unloading, `q_res(r) = q(r) - (3/2) p a^3 b^3/((b^3 - a^3) r^3)`. No reverse yield means `q_res >= -q`. It is worst at the bore:
  **`(3/2) p b^3/(b^3 - a^3) <= 2 q(a)`**, which is `p <= 2 p_e` for `H = 0`.
- For `b/a = 2`: `p_e = 0.5833 Y`, `2 p_e = 1.1667 Y`, collapse 1.386 Y. For `H = 0` the plastic zone may reach `c = 1.463 a`.

**Chosen:** `a = 10 mm`, `b = 20 mm`, `c = 1.3 a`, `E = 200 GPa`, `nu = 0.3`, `Y = 250 MPa`, with `H = 0` and `H = E/20`.

| | H = 0 | H = E/20 |
|---|---|---|
| p / Y | 1.0083 | 1.0262 |
| share of the reverse-yield limit | 0.864 | 0.816 |
| peeq at the bore | 2.095e-3 | 1.958e-3 |
| residual hoop stress at the bore / Y | -0.7285 | -0.6809 |
| u(b), loaded | 4.806e-6 m | 4.806e-6 m |
| u(a), unloaded | 4.099e-6 m | 3.831e-6 m |
| u(b), unloaded | 1.025e-6 m | 9.577e-7 m |

The formulas were checked against global balance by quadrature: `integral of 2 r sigma_t dr` over the wall equals `p a^2` when loaded, to 1.2e-10,
and zero after unloading, to 2e-11.

### 5.5 Mesh, supports and gates

**Mesh:** one octant. The spherical triangle is divided into `n^2` triangles, extruded into `nr` layers whose radii grow geometrically, each prism
cut into three tetrahedra by the order of its node numbers. All nodes, mid-side ones too, lie on spheres. The builder goes into a test helper; the scratch version
is about 50 lines. **Supports:** `Frictionless` on the three flat symmetry faces, which hold one global direction each. **Load:** `PressureLoad` on the inner face.
`Frictionless` is never put on a curved face; the code refuses it there (`frictionless_not_planar`).

**Measured errors**, today's driver with a function for `f_ext`, 10 equal increments, `H = E/20`, after unloading (`H = 0` differs by less than a tenth
of each number except where said):

| n, nr | elements | hoop, rms / Y | hoop, max / Y | peeq, max / bore value | u(a), max | u(b), max | bore hoop from nodes, mean |
|---|---|---|---|---|---|---|---|
| 3, 4 | 108 | 0.0100 | 0.050 | 0.051 | 0.061 | 0.021 | -0.020 |
| 4, 6 | 288 | 0.0050 | 0.022 | 0.026 | 0.022 | 0.017 | -0.0072 |
| 6, 8 | 864 | 0.0026 | 0.0103 | 0.0133 | 0.0078 | 0.0054 | -0.0046 |
| 8, 12 | 2304 | 0.0019 | 0.0107 | 0.0074 | 0.0058 | 0.0022 | -0.0018 |

"max" is over all integration points or all nodes of the face.

**Gates on the mesh 6, 8** (about twice the measured error, so that a changed mesh or solver passes and a wrong history does not: leaving the
peak out, or yielding on the way back, changes the bore stress by tens of percent):

| Quantity after unloading | Gate |
|---|---|
| hoop stress, rms over the points | 0.005 Y |
| hoop and radial stress, largest | 0.02 Y |
| hoop stress at the bore from the nodes, mean | 1 % |
| peeq, largest error over the bore value | 2.5 % |
| u(a), u(b) | 1.5 %, 1.1 % |
| peeq at the end against the peak | equal, bit for bit |
| yielding points in the unloading increments | 0 |

Refinement from 4, 6 to 8, 12: the rms hoop error and the error of `u(a)` fall by at least 2 (measured 2.7 and 3.7). The largest point error is not gated for refinement: it did
not fall from the third to the fourth mesh.

**A second case beyond the limit** (`b/a = 3`, `H = 0`, `c = 1.9 a`, `p = 1.39 x 2 p_e`) checks that reverse yielding happens: `peeq`
grows on the way back (measured: largest 0.00987 to 0.01133) and the residual state is not the elastic one. No closed form is claimed for it; it is compared with CalculiX.

### 5.6 Comparison with CalculiX

**Through the product, same mesh, same increments.** One `quasi_static` study for both. (For the numbers here the in-house side was the driver with the same load vector, since the adapter does not exist yet.) CalculiX refuses DIRECT there (`ccx_direct_in_quasi_static`), so equal increments come from `transient.initial_increment =
output_interval = 0.1 duration` and `nonlinear.max_increment = 0.1`. `solver.integration = "calculix"` gives both the same surface rule. Measured with
CalculiX's default tolerances, 10 and 20 increments, `H = 0` and `E/20`, both at the peak and at the end:

| Quantity | largest difference measured | gate |
|---|---|---|
| displacement | 6.2e-7 | 1e-5 |
| stress at the integration points | 1.7e-6 | 1e-5 |
| reaction force | 2.7e-7 | 1e-5 |

The product's CalculiX result has the equivalent plastic strain at the nodes only, and there the two differ by 6e-3, because the nodal
values are made in different ways. So it is not compared at the nodes.

**Plastic strain, by a hand-written deck** in the manner of `tests/ccx/tie_parity_cases.py` (PEEQ printed at the points, `*AMPLITUDE`, `*STATIC, DIRECT`,
tight controls). Measured on the sphere: displacement 1.4e-11, stress 3.1e-7, plastic strain 2.7e-7. Gates 1e-6, 1e-5, 1e-5.

**Across a tie.** `two_blocks`, J2 with linear hardening, collocation against `*TIE`, loaded in 5 equal increments of a first step and unloaded in a second.
Measured for both sides and two loads: displacement at most 3.4e-9, stress 2.9e-7, plastic strain 2.0e-7. Gates 1e-6, 1e-5, 1e-5. Rules for the deck: equal increments
while loading; unloading in 50 or by automatic increments (0.4); the in-house run gets the same loading increments by `load_points` and a high `shrink_iterations`, since an increment that
takes many iterations makes the next one smaller and the two paths then differ.

## 6. Work packages

### Package A: the driver

**Leaves:** `LoadHistory`, `PiecewiseLinear`, `turning_points` and `solve_nonlinear(history=)` as in 2.2.

Files:

- `src/fea/nonlinear/history.py` (new)
- `src/fea/nonlinear/driver.py`
- `src/fea/nonlinear/reduction.py` (`held_shift`, `moved_masters`)
- `src/fea/nonlinear/arclength.py` (the refusal)
- `src/fea/nonlinear/__init__.py` (exports, module text)

Tests: `tests/nonlinear/test_load_history.py`, `tests/nonlinear/test_load_history_tie.py`, `tests/ccx/test_load_history_tie_ccx.py`, helper
`tests/nonlinear/history_cases.py` (1D closed forms, written out in plain NumPy). No existing test is edited.

| # | Test | Reference | Gate |
|---|---|---|---|
| A1 | Bar with a prescribed end displacement through `history.held`: +, -, +, 0, past yield each way, linear hardening | 1D return by hand, corner by corner | stress 1e-10 Y, peeq 1e-12 (measured with today's driver and a function: 6e-15, 5e-17) |
| A2 | Bar clamped at both ends, heated past yield and cooled, through `history.thermal`; then two patterns with different histories | the same 1D return with strain `-alpha dT` | 1e-8 Y |
| A3 | Cube with three follower pressures on opposite faces, each with its own history, SVK and Hencky, large strain | the Cauchy stress is `diag(-p1, -p2, -p3)` at every time, whatever the elastic law | 1e-8 of the largest pressure |
| A4 | A moment and a pressure with different histories against the same loads given one at a time as proportional runs, in an elastic problem at corners where one is zero | those runs | 1e-8 |
| A5 | Corners: a first increment that does not fit them; the peak is a converged step | the history | exact fractions |
| A6 | Hold segments with Newton taken to round-off (fails today) | 0.3 | converges with no cut; plastic strain unchanged bit for bit |
| A7 | Reversal near collapse: sphere, plastic to 1.9 a | the 4 cases of section 0 | no cut at the reversal, at most 2 iterations; the same answer as with the refresh off, 1e-10 |
| A8 | Stop in the unloading branch and resume, float64 | the run in one go | 1e-12 |
| A9 | Cut attempts inside a segment, forced by `max_iterations` | an uncut run of an elastic problem | 1e-8 |
| A10 | Oblique supports with a history (rotated axes) | A1 turned by a rotation | 1e-9 |
| A11 | Tie: patch across `two_blocks` with a moved face that is a master, up and back to zero | uniform uniaxial stress from A1 | 1e-8; the shift is met at every step |
| A12 | Tie against `*TIE` with load and unload (5.6), marked ccx | CalculiX | 5.6 |
| A13 | Refusals: arc length with a history, wrong counts, thermal strain given twice | codes | exact |
| A14 | A run without `history` | numbers stored from commit 468798f, CPU kernel | bit for bit; if another CPU breaks this, 1e-14 and say so |

GPU: A1 and A3 once more with `element_device="gpu"`, skipped without a card.

### Package B: the study, the benchmark, CalculiX

Starts when A is reviewed. Files:

- `src/fea/nonlinear/timeline.py` (new)
- `src/fea/nonlinear/study.py`
- `src/fea/nonlinear/restart.py`
- `src/fea/nonlinear/__init__.py` (the "Cannot do" text)

Tests: `tests/nonlinear/test_history_study.py`, `tests/nonlinear/test_history_restart.py`, `tests/nonlinear/test_autofrettage.py`,
`tests/ccx/test_history_parity_ccx.py`, helper `tests/nonlinear/sphere_cases.py` (closed form and mesh). No existing test is edited: the refusal of a history without a duration
(tests/nonlinear/test_study_adapter.py:143) stays true.

| # | Test | Reference | Gate |
|---|---|---|---|
| B1 | Sphere, `quasi_static` and `nonlinear_static`, both hardenings | 5.2, 5.3 | 5.5 |
| B2 | Refinement | 5.2, 5.3 | factor 2 |
| B3 | The two study types give the same end state | each other, and B1 | 1e-12 |
| B4 | Sphere against CalculiX through one study, peak and end | CalculiX | 5.6 |
| B5 | Plastic strain by the hand deck | CalculiX | 5.6 |
| B6 | Reverse yielding case | CalculiX, same increments | stress 1e-5 Y; to be measured first |
| B7 | Forces, gravity, a support and a temperature with four different histories in one study | a hand-written superposition in an elastic problem | 1e-10 |
| B8 | An item without an amplitude ramps, a point after the duration, a factor that is 1 from time 0 | closed form of a bar | 1e-10 |
| B9 | Step kinds, times and labels equal those of the CalculiX result of the same study | CalculiX | times 1e-6 |
| B10 | Equilibrium check after full unloading on determinate supports | passes; a load changed by 1 % at the peak makes it fail | status |
| B11 | Every row of section 4: `supported()` and the run | the table | same text, exact code |
| B12 | Restart through a stored result in the unloading branch; refused with another history, duration or type; an old record without `step_value` still works | the run in one go | 1e-12, codes |
| B13 | A tied study with a history through the adapter, mortar and collocation, both types | A11 | 1e-8 |
| B14 | Two supports that agree at the start and contradict later | code and the time named | exact |
| B15 | `run_study` with `nonlinear_static`, an amplitude and a duration, backend `auto` | B1 | runs in-house |

Order inside B: timeline and refusals, results and checks, restart, benchmark, CalculiX.

Both packages: lint on the files touched, the whole of `tests/nonlinear`, and for B also `tests/ccx/test_tie_parity_ccx.py`.

## 7. Risks and what is not settled

**Risks**

- *Mixed histories.* Load A turns while load B goes on. The refresh rule is per factor and can pick the poorer predictor. The
  answer does not change; iterations may. Only single histories were measured.
- *Perfect plasticity near collapse.* Load control stops at the limit load, also inside a history. The message must give the time and not only a "load factor".
- *Memory.* An event keeps about 20 steps with three fields per integration point. For millions of elements that is large. `output_interval` is the
  control. Not measured.
- *Long histories.* Every corner of a used amplitude ends an increment and gives a result, as with CalculiX. A recorded signal with thousands of
  points means thousands of increments. No limit is proposed; the count is noted before the run.
- *Another agent.* `src/fea/ccx/solve.py` and `_reactions.py` were being changed in the working tree while this was written. Neither
  package edits them, but B4 and B9 read their output.
- *Isotropic hardening.* Real steel yields earlier on the way back (Bauschinger effect), so real autofrettage leaves less compression at the
  bore than this model says. The result needs that as an assumption line; the text is in the patch list.
- *Large deformation with plasticity* against CalculiX differs by 0.6 % for reasons known from the tie work. The benchmark is small strain. No parity is
  claimed for an unloading with large strain, and it was not measured.

**For the owner to decide**

1. Backend `auto` for an implicit quasi-static study: CalculiX first with the in-house solver as the fallback (recommended now, since no existing study
   changes), or in-house first, as `nonlinear_static` has it. owner-decisions.md:37 says nonlinear stays on CalculiX.
2. Whether `nonlinear_static` with amplitudes should stay once quasi-static is routed in-house. It is a second way to say the same thing.
3. Whether CalculiX's path should then also take amplitudes in `nonlinear_static`, so that both backends run one study. Not in A or B.

**To be measured by the builders**

- A3 and A4 (separate follower histories cannot be run today), B6, and the correction floor on a large model on the GPU.
- Whether the refresh helps after a hold that is followed by more loading. There the plastic tangent would be better, and leaving a hold
  counts as a turn in 2.4. If it costs iterations, leaving zero towards the old direction is dropped from `turning_points`.

## 8. Patch for the owners of other folders

`src/fea/studies` (stream 3):

1. `run.py`, `_inhouse_cell` (256): `quasi_static` with the implicit scheme goes to the nonlinear adapter's `supported`, as `nonlinear_static` does (229-240). Explicit stays with `_explicit_cell`.
2. `run.py`, `run_study` (905): the same split before the `EXPLICIT_TYPES` branch, calling the `nonlinear` join with `temperatures`.
3. `run.py`, `AUTO_BACKEND` (66): `("ccx", "inhouse")` for `quasi_static`, or the other order after decision 1.
4. `preflight.py` 1304-1310: an amplitude in `nonlinear_static` fails only on backend `ccx`, or without `transient.duration`.
5. `preflight.py` 1282-1284: `transient` is not "ignored" in a `nonlinear_static` study that has amplitudes.
6. `preflight.py`: a warning for amplitude points after the duration, and a failure for a jump or a time before 0 on both implicit engines.
7. `extras.py` 62: `engine_of("quasi_static", "inhouse")` depends on the scheme: `nonlinear` for implicit.
8. `assumptions.py` 501-507: name items without an amplitude for a `nonlinear_static` study with a history too; one line that hardening is isotropic, so
   the Bauschinger effect is left out, whenever a plastic study unloads.
9. `gates.py` 861-866: "reached the full load" should say "the end of the event" when the study has a history.
10. `evidence.py` and `describe.py`: check the texts for a `nonlinear_static` result whose steps have the kind `time`.

`src/fea/core/study.py`:

11. `Amplitude`: say that the factor is constant outside the points, that times must rise and not start before 0, and that an item without an amplitude ramps over a quasi-static event.
12. `TransientOptions.scheme`: implicit is no longer CalculiX only. `duration`: also read by `nonlinear_static` with amplitudes.

`src/fea/explicit`:

13. Refuse a point before time 0. Add the amplitude corners to the output times, or note that a peak between two stored times is not in the result.

`src/fea/verify`:

14. A case `autofrettage_sphere` of type `quasi_static` from section 5: the first verification case of that type. Its targets read two steps, the peak and the end, by time.

## Amendments

Made by a second reader who tried to break the design before anything is built. Nothing above this line was changed. Where an amendment
and the text above disagree, the amendment holds. "Prototype" is a copy of `driver.py`, patched outside the repository to follow section 2; it is not
the code to be delivered. Most prototype runs were on the CPU kernel; GPU runs are named.

### 2026-12-25, 1. Follower loads: the predictor must see the new factor (2.3)

- **Wrong above:** "with `s = factor(lam)`: adds `s * load.evaluate(..., scale=s)`, the force as applied", together with "multiply by `share(lam)`: `lam` without a history, 1 with one".
- **Why:** `attempt` forms its first right-hand side from the last converged evaluation. That one now holds the follower force at the OLD factor, and
  a share of 1 does not bring it to the new one. Without a thermal history nothing evaluates it again, so the first iteration sees no change of load.
- **Change:** in `attempt`, with a history and follower loads, the starting right-hand side takes `f_follower = sum of s_k(lam_new) * load_k.evaluate(u)` at the
  converged displacement. Do this on a copy of the evaluation, never in the stored reference. `force_scale` uses the same vector.
- **Evidence:** cube with three follower pressures, total iterations as designed against corrected: SVK 46 / 30, Hencky 44 / 27, neo-Hookean 31 / 27.
  One pressure up and down: 8 increments against 5. The answers are the same. **Test A3 also checks** that the first residual of an increment with a changed pressure is not zero.

### 2026-12-25, 2. Buffers at a turn (2.4)

- **Missing above:** "evaluates the reference tangent again" does not say where the second tangent lives. The card is sized for three tangents
  (`LIVE_TANGENTS = 3`, gpu_element.py:43: converged, iteration, spare). Read, not measured: keeping old and new reference together would need a fourth.
- **Change:** the refreshed evaluation becomes `self.reference`; the old blocks go back as the spare before the evaluation. It is made once per turn, serves the cut attempts,
  and is what `_give_up` reads. It must not change the committed plastic state.

### 2026-12-25, 3. Leaving a hold counts as a turn: settled, keep it (2.4, section 7)

- **Open above:** "Whether the refresh helps after a hold that is followed by more loading. There the plastic tangent would be better".
- **Evidence:** sphere, load 0.9, hold, load on; iterations with every turn / without the turn that leaves the hold / without any refresh:
  27/27/27 (c = 1.3 a), 31/31/31 (1.6 a), 36/36/36 (1.9 a). The hold's own iteration has already replaced the tangent. Unload half and reload: 25/25/26, 27/27/31, 31/31/37.
- **Change:** none to the rule of `turning_points`.

### 2026-12-25, 4. The correction floor: confirmed, also on a large model (2.6)

- **Evidence:** without the floor a hold after yielding stops with "no convergence at load factor 0.300002"; with it the hold takes 2 iterations and no cut. On the GPU with
  55,296 elements (238,875 unknowns) the last `||du||/U` in holds and unloading is at most 1.4e-14 and the relative residual at most 8e-14; on 11,760 elements 1.9e-14 and 4e-14.
  So 1e-12 is 50 times above what was seen here (33 times above the 3e-14 of 2.6, where the text says 40). Peeq from peak to end is equal bit for bit on both.
- A hold at zero load from time 0, where `U = 0`, also converges (1 iteration), because its residual is zero.

### 2026-12-25, 5. Points that nearly coincide (2.2, 2.3, 3.5)

- **Missing above:** "`results`: an increment that ends on one of them" and "`turns` ... a subset of `points`" compare floating-point numbers. `output_times` merges times within 1e-9 of the
  duration and keeps the earlier one, so it can hand over 0.4999999999 beside a corner at 0.5, or drop the exact end.
- **Evidence:** corner 0.5 with result times 0.4999999999 and 0.9999999999 converges, but gives 12 steps where 10 are meant, with increments of 1e-10.
- **Change:** `timeline.py` moves every result time that lies within 1e-9 of a corner or of the end onto it, and always keeps the end. The driver compares with the same tolerance, one named constant in `history.py`.
- `output_times` reads the corners of ALL amplitudes of the study, also those nothing uses. So all of them go through the checks of section 4, not only the used ones.

### 2026-12-25, 6. The message of a run that stops (section 7)

- **Missing above:** "The message must give the time and not only a 'load factor'" names no change. Today the hint of `_give_up` offers arc length and sets `arc_length_offered: True`, which 2.8 refuses with a history.
- **Evidence:** a history past collapse with the prototype stopped at 0.3458 with exactly that hint.
- **Change (package A):** with a history the hint does not offer arc length, `arc_length_offered` is False and the message says "fraction of the event". **Package B** adds the time in seconds. New test A15.

### 2026-12-25, 7. `moved_masters` depends on which corner is asked (2.5): confirmed

- **Evidence:** the same tied run says False when built from the constraints at time 0 and True from those at a corner where the face is moved, with equal stresses.
- **Change:** the summary uses "true at any corner" as 2.5 says. The property itself stays as it is, since `arclength.py:182` and `study.py:419` read it. The tie shift equals `held_weights @ prescribed` to 3.4e-21 m (shift 2.6e-5 m), so the check in 2.5 can be strict.

### 2026-12-25, 8. Temperatures: check the whole study before splitting it (3.3, item 5)

- **Wrong above:** "one pattern per amplitude" skips a refusal. Two loads that take two times of ONE stored result are refused today (`temperature_times`), because only one field per result is handed in.
  Split by amplitude, each group is accepted and both get the same field: a wrong answer without a word.
- **Evidence:** whole study: `temperature_times`; group 0 and group 1 alone: both accepted, both 106.85 K.
- **Change:** `timeline.py` calls `temperature_change_field` once for the whole study, then per group. New row in B11: two times of one result with two histories gives `temperature_times`.

### 2026-12-25, 9. Test A10 cannot be built as written (section 6)

- **Wrong above:** "A1 turned by a rotation". `Displacement` takes global components, so an oblique push has to prescribe all three. That also holds the face sideways, and the stress is no longer uniaxial.
- **Evidence:** built that way the stress is off by 1.0 Y and peeq by 1.6e-2.
- **Change:** A10 uses uniaxial STRAIN: `Frictionless` on the other five faces, the full vector on the moved one, and the one-dimensional return with `q = 2 G e - 3 G ep`.
  Measured with a rotation of 0.7 rad and 41 oblique nodes: stress 1.2e-14 Y, peeq 3.3e-17. The gate 1e-9 stays.

### 2026-12-25, 10. Test B3 needs equal increments (section 6)

- **Wrong above:** "The two study types give the same end state ... 1e-12". Without `output_interval` the two types end their increments at different times (3.5), and 0.5 says the plastic strain depends on that.
- **Evidence:** every increment of 0.1 against result times at every 1/20: peeq 1.6e-4 apart, stress 4.6e-4, displacement 1.9e-4.
- **Change:** B3 gives both types the same `output_interval` and `max_increment`. Then 1e-12 is right.

### 2026-12-25, 11. Test B12 needs a result stored in float64 (sections 2.7, 6)

- **Wrong above:** "Restart through a stored result ... 1e-12". The store writes float32 unless `dtype="float64"` is given.
- **Evidence:** resumed at three fractions; float64: at most 1.1e-14 in stress; float32: displacement 1.7e-8, peeq 3.2e-8, stress 1.3e-7. No point yields falsely on the unloading branch.
- **Change:** B12 runs twice: float64 with 1e-12, and the default float32 with 1e-6. The provenance note of a resumed run gives the precision of its start.

### 2026-12-25, 12. Test A14: when the numbers are recorded (section 6)

- **Change:** the numbers are recorded BEFORE the first edit of `driver.py`, with a direct CPU linear solver named in the call, and the test says how they were made. Nobody may check out an old commit in this working tree.

### 2026-12-25, 13. File lists (section 6)

- **Wrong above:** `src/fea/nonlinear/__init__.py` is in both lists, and A7 of package A needs the sphere whose helper `sphere_cases.py` is in package B.
- **Change:** `__init__.py` belongs to B only, which adds the exports and the text. A and its tests import from `fea.nonlinear.history`. `tests/nonlinear/sphere_cases.py` moves to A; B only reads it.
  "exported from `fea.nonlinear`" in 2.2 is true after B. No file is then in both lists, and none lies outside this stream's folders.
- B can be built on what A leaves: `timeline.py` needs `LoadHistory`, `PiecewiseLinear`, `turning_points`, the tolerance of amendment 5 and `solve_nonlinear(history=)`, and nothing private.

### 2026-12-25, 14. The confidence card of a step of kind `time` (1.2, 3.5, 8)

- **Incomplete above:** the kind `time` avoids the wrong product, but the card then makes no `stress_peak` and no `energy_balance` check: `evidence.py` only screens such steps (`STATIC_STEPS`, line 119).
- **Evidence:** one elastic bar, `nonlinear_static`, card made twice. Kind `increment`: `stress_peak` pass, both error bands pass. Kind `time`: no `stress_peak`, both error bands warn.
- **Change:** the kind stays `time`; a missing check is honest and a wrong load is not. Item 10 of section 8 becomes: `evidence.py` takes the loads at the time of the step from the amplitudes, so that a small-strain
  event gets its error estimate and `stress_peak`, which `gates.py` lists as required for both types. Until then such a card can warn. B adds one test that states this.

### 2026-12-25, 15. Benchmark: confirmed, with stronger reasons for the gates (section 5)

- **Own derivation and evaluation** (radial equilibrium and compatibility integrated numerically, separate from the formulas): every value of the table in 5.4 for both hardenings is reproduced, and the limit 1.463 a for `H = 0`.
  The limit for `H = E/20` was not found in 1.2 a to 1.9 a; the chosen case is at 0.816 of the limit.
- **Mesh errors** on three meshes and with 10 and 20 increments: as in 5.5 for `H = E/20`; for `H = 0` within a tenth. Refinement 4, 6 to 8, 12: hoop rms falls by 2.7, u(a) by 3.6 to 3.7. Unloading: no yielding point, peeq equal bit for bit.
  Each run takes 1 to 4 s.
- **The gates find much less than "tens of percent":** a peak load only 1 % low moves the bore hoop stress by 2.4 % (gate 1 %), peeq by 3.8 % (gate 2.5 %) and u(a) by 6.0 % (gate 1.5 %) for `H = 0`; 2.2, 3.5 and 5.5 % for `H = E/20`.
- **Not for the finest mesh:** the largest RADIAL stress error grows from 0.0088 Y (6, 8) to 0.0189 Y (8, 12). The gate 0.02 Y is for the mesh 6, 8 only.

### 2026-12-25, 16. CalculiX: tolerances of the study (5.6, B4, B6)

- **B6 was open** ("to be measured first"). `b/a = 3`, `H = 0`, `c = 1.9 a`, today's driver against the product's CalculiX path, default tolerances: displacement 3.1e-9, stress 2.1e-7 Y, reactions 3.6e-9 with 10 increments; 2.0e-8 and 2.9e-7 Y with 20.
  Peeq grows from 0.00989 to 0.01135 at 10 increments. The gate 1e-5 Y holds.
- **With `H = E/20` the same case fails that gate** at default tolerances: stress 2.3e-5 Y, reactions 1.3e-5. The cause is where CalculiX stops, not a difference between the programs: with both tolerances at 1e-8 it is 2.0e-7 Y and 3.6e-11.
- **Change:** B4 and B6 set `nonlinear.residual_tolerance = nonlinear.correction_tolerance = 1e-8`. Setting `correction_tolerance` alone, even to 1e-10, changed no digit. Case 5 (`b/a = 2`) then gives displacement 3.5e-11, stress 2.0e-7 Y, reactions 4.3e-11. The gates stay.

### 2026-12-25, 17. What was tested and stands

- **Section 0.2:** with the refresh the first unloading increment takes 1 iteration in all four cases (2 with Newton taken to round-off); without it 2, 7, 20 and a cut and then 9, and 6. Both ways agree to 3e-14 in stress, so A7 holds. "Refresh off" in A7 is `turns=()`.
- **A1**, bar at 0.6 % strain, +, -, +0.5, 0: by hand 295.238, -381.406, 430.796, -169.204 MPa, final peeq 1.807958e-2. Prototype: stress 5.7e-15 Y, peeq 5.5e-17, whichever corner's constraints are handed in.
- **A2:** 3.3e-15 Y with one temperature history, 5.7e-15 Y with two. The gate may be 1e-10 Y instead of 1e-8 Y.
- **A3:** at most 5e-15 of the largest pressure, three elastic laws. **A4:** 5.4e-13 at the moment corner, 9.4e-16 at the pressure corner, no cut.
- **A8:** float64, see amendment 11. **A11:** mortar and collocation, either side following: stress at most 3.0e-14 Y, joint met to 1.2e-19 m, no cut.
- **5.6 across a tie:** hand decks run again: displacement 3.4e-9, stress 2.9e-7, peeq 2.0e-7, as stated.
- **3.6, equilibrium:** with nothing applied and round-off reactions the gate fails against today's reference and passes against the load at the peak.
- **Existing code:** the statements about `driver.py`, `reduction.py`, `restart.py`, `study.py` and the CalculiX and explicit paths agree with the code, with these corrections: the kind of quasi-static CalculiX steps is now set at ccx/solve.py:1029-1030
  (another agent is changing that file), and `core/study.py:623` already refuses `quasi_static` without `transient`, so `no_transient` is reached only by a study that was copied without validation. B11 builds it that way.
- **The test that pins the option table** (`tests/nonlinear/test_nonlinear_extras.py:20`) is not touched, because no `nl_` key is added.

### 2026-12-25, 18. Still open

- The six diverging CalculiX runs with DIRECT (0.4) were not repeated.
- Large strain with plasticity on the way back, against any reference.
- Two histories that turn at different times in a plastic problem: iterations not measured.
- Memory of the refresh on the card (amendment 2) and of long events.
- Tests A9, A12 as pytest files, B7 to B10 and B13 to B15 need the code and were not tried.
- The three decisions for the owner in section 7.

## As built: packages A and B, the review and the repair

Built on 2026-12-25 by two builders (package A, then package B), reviewed by one agent that could not edit and that
shared no code with the builders' tests, and repaired by a fourth agent. The whole suite then gave 10336 passed, 4 failed, 5 skipped and 1 expected failure (before the batch: 10157 passed and the same 4 failures, which are in another stream's folders and are fixed on its branch).

### What exists now

- `src/fea/nonlinear/history.py` (new): `PiecewiseLinear`, `LoadHistory`, `turning_points`.
- `src/fea/nonlinear/driver.py`: `solve_nonlinear(..., history=None)`. Without a history the code path is the old one:
  three recorded runs equal the numbers stored before the change bit for bit (test A14), and the reviewer's eight runs
  without amplitudes equal the last commit bit for bit in every record and field.
- `src/fea/nonlinear/timeline.py` (new): from the amplitudes, the duration and the increments of a study to the driver's
  history, with one list of refusals (`problems`), `is_event`, `with_ramps`, `Timeline`.
- `src/fea/nonlinear/study.py`, `restart.py`: `nonlinear_static` with amplitudes and `quasi_static` with the implicit
  scheme run in the in-house solver; a stored event can be continued, and another history, duration or study type is
  refused with `restart_study_mismatch`.
- `src/fea/nonlinear/reduction.py`, `arclength.py`: prescribed values with a history, also across a tie; arc length
  with a history is refused with `arc_length_needs_proportional_load`.
- Tests: `tests/nonlinear/test_load_history.py`, `test_load_history_tie.py`, `test_history_study.py`,
  `test_history_restart.py`, `test_autofrettage.py`, `tests/ccx/test_load_history_tie_ccx.py`,
  `tests/ccx/test_history_parity_ccx.py`, with the helpers `history_cases.py`, `sphere_cases.py`, `event_cases.py` and
  the recorded numbers `history_records.json`.

### Reach today

A `nonlinear_static` study with an amplitude and `transient.duration` runs in-house through `run_study` with backend
auto (test B15). The `study.run` command still stops it, because preflight (another stream's file) refuses every
`nonlinear_static` study with an amplitude. A `quasi_static` study reaches this solver only through
`run_nonlinear_study` until `studies/run.py` sends the implicit scheme here. Both changes are in section 8 and in the
list below.

### Measured

Package A (gates in brackets):

- A1, bar through four reversals: stress 4.1e-15 Y on the CPU and 3.8e-15 Y on the card (1e-10 Y); peeq 1.7e-17
  (1e-12).
- A2, temperature histories: 3.2e-15 Y with one and 4.9e-15 Y with two (1e-10 Y, tighter than the table's 1e-8 Y).
- A3, follower pressure with three elastic laws, CPU and card: at most 5.9e-15 of the largest pressure (1e-8).
- A4, moment and pressure corners: 1.3e-14 and 3.6e-16 (1e-8). A5: every corner and result time is hit exactly.
- A6, holds: 2 iterations each, no cut; with the correction floor set to 0 the same run stops.
- A7, first unloading increment: 1 iteration in all 8 cases with the fresh tangent (gate 2); without it 2 to 25.
  With equal increments both ways agree to 4.2e-14 Y.
- A8, continued after 5 and after 7 of 10 increments: difference exactly 0. A9: three failed attempts, 1.2e-14 at the
  peak. A10, 63 oblique nodes: 9.5e-15 Y (1e-9).
- A11, a history across a tie: stress at most 1.8e-14 Y, joint met to 3.4e-20 m.
- A12, against `*TIE` of CalculiX, three loads, either side, peak and end: displacement at most 2.8e-9 (1e-6), stress
  1.5e-7 (1e-5), peeq 2.9e-7 (1e-5). Two of the three loads yield on the way back.
- On the card, sphere with 15,360 elements: peak pool 467 MB without the fresh tangent and 470 MB with it.

Package B, the thick sphere (b/a = 2, plastic to 1.3 a), mesh 6,8, after unloading, H = 0 and H = E/20:

| Quantity | H = 0 | H = E/20 | Gate |
|---|---|---|---|
| hoop stress, rms | 0.0027 Y | 0.0025 Y | 0.005 Y |
| hoop stress, largest | 0.0119 Y | 0.0112 Y | 0.02 Y |
| radial stress, largest | 0.0088 Y | 0.0082 Y | 0.02 Y |
| hoop stress at the bore, from nodes | 0.47 % | 0.48 % | 1 % |
| peeq | 1.15 % | 1.10 % | 2.5 % |
| u(a) | 1.02 % | 1.04 % | 1.5 % |
| u(b) | 0.62 % | 0.62 % | 1.1 % |

- B2, from mesh 4,6 to 8,12 the errors fall by 2.7 (hoop rms) and 3.2 (u(a)); gate 2.
- B3, the two study types give the same numbers exactly. B7, five histories against superposition: 8.9e-15.
- B4, against a CalculiX `quasi_static` study, worst of peak and end: displacement 3.5e-11, stress 3.1e-7, reaction
  9.1e-11 (1e-5 each). B5, hand deck: peeq 2.7e-7 (1e-5).
- B6, yielding on the way back (b/a = 3, plastic to 1.9 a): stress 2.0e-7 Y against CalculiX over all steps (1e-5 Y).
  The largest peeq grows on the way back from 0.00986 to 0.01129 (H = 0).
- B12, continued event: 0.0 in float64; float32 store: displacement 2.0e-8, stress 1.1e-7, peeq 3.3e-8 (1e-6).
- B13, event across a tie, mortar and collocation: 1.5e-14 and 6.3e-15 (1e-8).

### Corrections to this design found while building

- A7's "same answer with and without the fresh tangent" holds only when both runs take the same increments. Once the
  bore yields on the way back the answer depends on the increments; the test fixes equal increments.
- Section 5.6: when a point yields on the way back, both programs must take the same unloading increments (5 in-house
  against 50 of CalculiX were 1.6e-4 apart in stress; 50 against 50 are 1.5e-7 apart). A12 and B4 to B6 do so.
- Section 0.4: CalculiX with DIRECT does not always diverge at the turn. With tight controls all four decks tried ran
  with a first unloading increment of a tenth of the load; at a fifth, one of four stopped.
- B10: the platform's equilibrium gate warns above 0.1 % and fails above 1 %, so 1 % more load at the peak warns and
  2 % fails. The test pins that; no limit was changed.
- 3.6: the equilibrium reference of an event also takes the reactions of every kept step, because an event driven
  only by a moved support has no load at any corner.
- Amendment 6: a stopped event reports `time_reached`, `event_fraction` and `duration` in place of
  `last_load_factor`. `studies/run.py` and `verify/harness.py` read that key with `.get`, so nothing breaks, but the
  message of `studies/run.py` lines 804-807 would call seconds a load factor.
- Amendment 5: an amplitude point within 1e-9 of the end of the event is taken as the end.
- Section 4 gained two refusals: `unknown_amplitude` (named, not defined) and `amplitude_order` for a value that is
  not finite. Section 2.2 gained three `history_mismatch` cases: turns that are no corners, held values along a
  direction no support holds, results together with `output_every` other than 1.
- Amendment 14: the card of a time step does have a stress peak once the part has yielded, and after unloading its
  text is false (see the list for other owners).
- Two bodies that share nodes and whose temperatures follow different histories are refused with `temperature_jump`,
  also when two differently named histories are equal.

### The review

The reviewer found no must-fix, two should-fix and two nits. Its own checks, none sharing code with the tests:

- Existing behaviour: eight runs without amplitudes against the last commit, 0 differences.
- A bar through ramp, hold, unloading and reverse loading against hand values: stress 2.4e-14 Y, peeq 5.6e-17; the
  same through both study types; in-house against CalculiX over 20 steps: stress 1.5e-7 Y.
- A cantilever that yields on the way up and again on the way back, two loads with a history each, against CalculiX:
  displacement 4.1e-11, stress 2.3e-7 Y. Card against CPU: 6.5e-14.
- The closed form of the sphere derived again, and a one-dimensional solver of its own: the table of 5.4 is right.
- The benchmark on a mesh the builders did not use (two oblique symmetry planes, 1200 and 5376 elements): hoop rms
  0.0017 and 0.0012 Y, bore hoop stress -0.54 % and -0.21 %. A peak pressure 1 % low moves the bore hoop stress by
  -2.9 %, so the gates of 5.5 would see it.
- Yielding on the way back against its own solver: peeq 1.75 % and 0.61 % of the bore value on two meshes.
- A spike between increments, points before and after the event, a one-point amplitude, two loads with different
  histories, a pushed face and a thermal strain with a history each, a follower pressure that is removed, a history
  across a tie (also against `*TIE`), 19 capability answers against runs, and restarts at ten stops: all as stated.

Findings and what the repair did:

1. (should fix, about the CalculiX path; recorded in stream-1-tie-design.md) A bonded joint with a small gap.
2. (should fix) A factor that is not zero at time 0 is never applied at its value there: the first state solved is the
   end of the first increment, as section 1.1 says and as CalculiX does (3.8e-12 apart). For a factor that falls from
   time 0 and a material that yields, the end state then depends on the first increment (bar: peeq 2.933e-3 with a
   first increment of 1 s, 6.233e-3 with 0.25 s, 7.333e-3 for a load present at time 0). The rule was kept. The run
   now names every such factor in a note, with its value at time 0 and the value reached, and when the material can
   yield the new check `load_at_time_zero` has status warn.
3. (nit, not done) The moment gate of 1e-5 in the patched-deck test of the CalculiX path.
4. (nit, done) Notes at two private helpers that `fea.ccx._reactions` depends on.

### Left open

For the owners of other folders (none of it is in this stream's branch; it goes as a separate small patch):

- `src/fea/studies/run.py`: send `quasi_static` with the implicit scheme to `fea.nonlinear.study.supported` and
  `run_nonlinear_study`; `AUTO_BACKEND` for `quasi_static` after the owner decides; lines 804-807, the message of a
  stopped event.
- `src/fea/studies/preflight.py` lines 1304-1310 and 1282-1284: fail an amplitude in `nonlinear_static` only for
  backend ccx or when `fea.nonlinear.timeline.problems(study)` is not empty; do not call `transient` ignored for an
  event; warn about amplitude points after the duration.
- `src/fea/studies/assumptions.py` about line 949: `settings_not_used` says `transient` is not used in a
  `nonlinear_static` study, which is false for an event. Lines 501-507: name items without an amplitude, and say that
  hardening is isotropic when a plastic study unloads.
- `src/fea/studies/evidence.py` and `gates.py` about line 1228: after unloading the card says the peak stress "is at
  the yield stress of the material" (178.2 MPa against a yield stress of 250 MPa on the sphere). The peak has to be
  compared with the current yield stress.
- `src/fea/studies/evidence.py`: take the loads at the time of the step from `meta['load_factors']`, so that a
  small-strain event gets its error estimate, stress peak and energy check. Until then its card warns.
- The rest of section 8: `extras.py:62`, `gates.py` 861-866, texts of `describe.py`, the docs of `Amplitude` and
  `TransientOptions`, the amplitude rules of the explicit engine, a verification case `autofrettage_sphere`.

In this stream:

- The three decisions for the owner in section 7 (backend auto for implicit `quasi_static`; whether
  `nonlinear_static` with amplitudes stays; amplitudes in `nonlinear_static` on the CalculiX path).
- The CalculiX path says nothing when a factor falls from time 0; the new warning is on the in-house path only.
- Not measured: plasticity at large strain on the way back against any reference; iterations when two histories turn
  at different times in a plastic problem; memory of long events (an event keeps every result time, 20 by default).
- The recorded runs of A14 are compared bit for bit only with the processor, NumPy and SciPy named in
  `history_records.json`; elsewhere the test falls back to 1e-14 and says so. That fall-back was not exercised.

### Not yet checked by a second agent

The repair of this batch: the check `load_at_time_zero` and the note about factors at time 0
(`Timeline.first_end`, `Timeline.passed_over`). Its author ran tests/fem, tests/nonlinear and tests/ccx afterwards
(2354 passed) and the whole suite named at the top ran after that.

## As built: the second look at the repair, and what it changed

Added on 2026-12-25. An agent that could not edit took commit ebd22b1 as an export and tried to break the repair of this
batch with studies of its own (88 bar runs for the check `load_at_time_zero`; 888 joints for the tie builder under hidden
warnings; 352 joints for the hand-over error against a reference by Green's theorem). The repair of the contact batch then
fixed what it found.

Whole suite after this batch: 10612 passed, 5 failed, 5 skipped, 1 xfailed in 589 s (10336 passed before this batch). Four failures are the old ones in the platform stream's folders (two in tests/core/test_units_one_number.py, tests/interfaces/test_cli_fields.py, tests/interfaces/test_engine_stop.py), fixed on that stream's branch. The fifth is one case of tests/commands/test_mesh_jobs.py in which the fTetWild process crashed (access violation); it passed alone in two of three runs, and this batch touched no code of the mesher.

- **Loads that fall together from time 0 (must fix).** `Timeline.passed_over` judged each item alone. A constant pull of
  1.2 Y with an opposing ramp of 1.0 Y ended at a plastic strain of 2.5e-3 with a first increment of 0.1 and 4.75e-3 with
  0.01, against 5.0e-3 by hand, and nothing was said. New `Timeline.start_left_out` judges all factors together: nothing is
  passed over only if nothing acts at time 0, or if everything grows from there by one common factor of at least 1.
  Otherwise a note names every item that acts, with its factors at time 0 and at the end of the first increment. The check
  warns only if the part yields in the first increment or yields under the loads of time 0. That second state is solved
  once more in proportion (`EventLoads.at_start`), for plastic runs whose first increment stayed elastic; it costs one
  extra solve that `summary["linear_solves"]` does not count. If that solve finds no equilibrium the check warns and says so.
- **A continued run named the wrong first increment.** It worked the bound out from the increments of the continued
  study, which may differ (0.24 s and 0.98 where 2.4 s and 0.8 were true). The restart record of an event now holds
  `first_increment` (where it ended and whether the part yielded in it), handed on through a second stop. A record without
  it is answered with the earlier of the start of the continuation and the first corner above 0, worded "at the latest".
- **Wording.** The warning says "can depend", items whose value in the study is zero are left out (`Timeline.acting`), and
  a load of 0.6 Y that falls to zero gives the note and no warning.
- **A facet without area** gave NaN in the covered shares of `tie_pairing` on a joint that was built (only for a mesh that
  `Mesh.validate` refuses). It is refused by name now, `tie_facet_without_area`, before the interface is worked out.
- **Memory of `_outline_error`** (left from the tie batch): mid-side misses and frames are worked out for candidate tiles
  only, in chunks. Peak up to and including that step on 7200 against 5000 curved facets: 9088 MB before, 6304 MB after;
  the peak of the whole `_interface` on that joint (20963 MB) is set later, by the pairs, and is unchanged. Weights, areas,
  shifts, covers and hand-over errors are bit for bit the same on 124 joints.
- **Confirmed without a finding:** the numbers in the note and the details in every run not continued; the converged first
  increment is the one named when the driver cuts back; reported over true hand-over error 0.71 to 17.4 (inside the stated
  0.47 to 31; where below 1 the true error is at most 6.3e-6); covered shares within 1.33e-4 (the stated 2e-4 holds).

More events carry the note about time 0 now, elastic ones too: any load that is constant from time 0 beside one that
changes gets it, for example weight beside a ramped pressure.

## As built: what the friction batch changed here

Added on 2026-12-25. The second look of the friction batch took commit 8d10d97 as an export (92 bar runs and 24 runs with a
contact for the check `load_at_time_zero`, 12 chains of stopped and continued runs). The repair of that batch fixed what it
found.

- **A starting overlap of a contact acts in full from time 0 (should fix).** It has no factor, so nothing was said when a
  support relieved it within the first increment: the end plastic strain was 4.03e-4, 7.06e-4 and 8.68e-4 at first
  increments of 0.25, 0.1 and 0.02. In an event, a contact whose starting overlap is above 1e-6 of an edge now counts as an
  item with the factors 1 and 1 (`Timeline.start_left_out(first, standing)`). It is named beside the loads and supports, and
  `load_at_time_zero` warns. In a run without a time axis nothing warns; that is open.
- **Wording (nit).** For a continued run whose record names the first increment, the text ends at "in the stopped run this
  one goes on from". The words "at the latest" stay for the case where only a bound is known.
- **A known false alarm.** A constant load beside a ramp that adds to it in the same pattern is warned of too, although the
  run ends in the right state: the factors do not say which way the loads act.
- **Equilibrium of a part on which nothing acts.** Where loads and reactions are below 1e-4 of the force that the run
  converged against (`ROUND_OFF_FORCE` in `study.py`), the equilibrium check judges them against that force. Before, a free
  part that a change of temperature only expands failed the check on round-off reactions of 1e-11 N.
- **What held.** No load case with a different end state was silent in the 92 bar runs. The extra solve of the check changes
  no field (46 of 46 runs bit for bit). `first_increment` survives two stops in all 12 chains.

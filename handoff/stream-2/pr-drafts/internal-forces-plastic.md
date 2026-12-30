Stream 2 work list, the item "internal_forces refuses the plastic model" (`research/synthesis/takeover-stream-2.md`, line 325). `fea.explicit.internal_forces` raised `NotSupportedError` as soon as a body used the j2 model, with the words "the j2 model needs a load history". This branch gives it one: a call is one step of the material law from a state the caller hands in.

Base: `stream-2/event-peak-stress` (#22). Every changed file is in `src/fea/explicit` or `tests/explicit`; no file of another stream is touched.

## What a call does now

- **Elastic models: as before.** A call returns `(forces, stress)`. Compared with the base on 120 arrays (linear, neo-Hookean and SVK; both precisions; with heat, velocity, stiffness damping and with the peak-stress record off), every array is equal bit for bit.
- **Plastic model:** a call returns `(forces, stress, state)`. `state` is the new public record `PlasticState(displacement, elastic_shape, plastic_strain)`. Passing the returned state to the next call walks a load history; `state=None` is material that has not yielded, at no displacement.
- The docstring says what one call means for a material that depends on its path, with measured numbers: steps in which nothing yields add up; a step that yields depends on the steps taken (one direct step to an unloaded shape gives 258 MPa where the walked history gives 130 MPa).

## How

The element kernel of the time loop is launched once, with the change of displacement in place of the velocity and a step length of one. Bulk viscosity and stiffness damping are set to zero for that launch and restored after, because that "velocity" is no speed of the material.

**One change reaches the time loop's source, and it is the thing to look at in review.** In single precision, a far rigid turn in one call lost digits with the size of the mesh (forces off by 0.4 % on the small test bar, 6 % with 1600 elements along it, 43 % on a bar 4 m long). The cure is a fourth variant of the element kernel, `wide`, chosen at compile time with `wp.static` like the others and kept in Warp modules of its own: it reads the change of the step in double precision. Only the plastic step of `internal_forces` launches it. The plain variants are what every event run uses; their source text changed by the one `wp.static` branch, so their modules get a new hash and compile once more on each machine. RECHECK_KERNEL

## Refused by name

- `velocity` with the plastic model (`plastic_step_velocity`): the viscous part of the forces of a j2 body cannot be had from one step.
- A `state` when no body uses j2; a state of the wrong type or shape, with values that are not finite, with negative plastic strain, or with values in elements of a body that is not j2.
- A state whose elastic shape no material can hold (not positive definite, or not at unit volume to what the kernel's own series leaves).
- A displacement that is not finite, of the call or of the state, for the plastic model.
- A `dtype` that is neither `'float32'` nor `'float64'`. Before, any other name (`'double'`, for one) was computed in single precision without a word, also for the elastic models and for `pressure_forces` and `moment_forces`.

## Checks (relative errors, double / single precision; each limit is ten times the measured value unless said)

| What | Measured |
| --- | --- |
| One step past yield in uniaxial stress against the closed form: stress | 9.0e-13 / 1.3e-5 |
| The same: forces on the end faces | 3.6e-12 / 2.6e-5 |
| The same: plastic strain | 1.4e-15 / 3.6e-8 |
| Unloading: slope over E, less one (closed form of the law 6.645e-5) | 6.64e-5 / 6.68e-5 |
| Unloading: plastic strain | the same to the bit |
| A walk to 5 % plastic strain against the stress-strain curve, 50 steps | 2.0e-3 (limit 4e-3: twice, so that five steps, 6.4e-3, do not pass) |
| Below yield at small strain, forces against K u from scikit-fem | 1.3e-8 / 4.3e-7 |
| A rigid turn of 137 degrees of yielded material, double precision, near and 112 m away: forces | 1.3e-11 and 5.0e-8 |
| The same in single precision after the `wide` variant: forces / stress | 2.9e-3 / 1.1e-3 with elements four times as long as wide, 3.7e-4 / 7.2e-4 with cubes; the same with 48 and with 384,000 elements |
| Against the implicit solver's return mapping (`fea.nonlinear`, `j2_small`), three steps: forces | 5.5e-3 at full size, 5.5e-5 at a hundredth (limit about twice: the difference is that of the two laws and scales with the strain) |
| A bar twisted in 25 steps against `j2_log`: forces | 5.1e-3 / 5.2e-3 (limit 1e-2) |

46 new tests in `tests/explicit/test_internal_forces_plastic.py`, on the GPU in both precisions, on small meshes. One test in `tests/explicit/test_explicit_kernels.py` was replaced: the old one held the refusal that is gone.

## Review

An independent reviewer went through the first version and found four defects; all four were reproduced and corrected: the single-precision loss above (the docstring had given the small test bar's figure as if it held for any mesh), a state no material holds taken without a word, a NaN at one node spreading to a whole part, and the `dtype` name.

RECHECK_HERE

## Whole suite

| | Passed | Failed | Skipped | Expected to fail |
| --- | --- | --- | --- | --- |
| Before: #22's tip (a549eff) | 9447 | 5 | 3 | 1 |
| After: this branch (a2dbb35) | 9493 | 5 | 3 | 1 |

47 tests more, one replaced (above), none dropped. The five failures after are the five that `main` has. Before, four of those and a timing test of the mesher that fails when other work shares the machine. Run with 8 workers in 14 min 45 s.

## Not done, not verified

- In single precision a far turn in one call still loses digits in the element's own arithmetic (the figures in the table). It no longer grows with the mesh. Small steps do not show it.
- The elastic models still take a displacement that is not finite and hand back NaN at the nodes of the elements that hold it. Left as it was: their results were to stay bit for bit.
- A plastic state is not checked for being reachable (a plastic strain that does not go with the stress is taken). The docstring of `PlasticState` says so.
- Above an elastic stretch of two the kernel's own state is not positive definite and the next call refuses it. That needs a material that does not yield at 3.5 times its shear modulus. In a run the same kernel goes on from such a state without a word; that is older than this work and was not changed.
- The state carries no thermal history; the plastic work of the step and the stresses at the integration points are not returned.
- The Warp CPU device was checked by a scratch script only, before the last two commits; the repository has no CPU test of the event engine.
- Speed and memory of a plastic call were not measured.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

# Strong coupling between Mochi shells and AERO

Use strong coupling when the air load should change the shell's position and
contact response within the current substep. The default [split solver](aero-sheet.md)
corrects velocity after Mochi has advanced the shell. Strong coupling repeats the
implicit shell solve until the corresponding air and shell velocities agree.

## Compare trajectories

```bash
uv run python examples/recipes/physics/aero_strong.py --case all --video
uv run python examples/recipes/physics/aero_strong.py --case jet --record
uv run python examples/recipes/physics/aero_strong.py --case jet --replay
```

Use `--cpu` for CPU simulation. Recording and replay can run on different
machines. Video export needs FFmpeg with libx264.

| Case | Experiment |
| --- | --- |
| `gust` | An initial wind lifts a 12 cm square sheet pinned along one edge. |
| `jet` | A 9 cm upward jet drives an unsupported sheet in zero gravity. |
| `landing` | A sheet falls 45 mm onto a fixed plane under gravity. |

The two panels use the same initial conditions, timestep and camera. The arrows
show recorded x–z midplane velocities. **Step velocity mismatch** is the maximum
over vertices of the norm of `(x_new - x_old) / dt - v_new`. This measures
backward Euler consistency. Air slip is a separate measurement. Neither metric
establishes physical accuracy. The landing uses Mochi penalty contact, so some
penetration is expected. The plane acts on the shell only.

The NPZ files under `renders/aero` contain `dt` and, for each of the `split_`
and `strong_` prefixes, `vertices` (m), `air` (m/s), and `stats`. The five
columns are step velocity mismatch, maximum absolute normal slip, outer residual
(all m/s), coupling sweep count and vertical air force on the sheet (N).
The first sample is the end of the first step. Split mode reports zero for
the unused outer residual and sweep count.

## Set up a scene

Start with double precision, backward Euler, sleeping disabled and a small
timestep. These settings match the solver tolerances in the examples.

```python
from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.mochi import MochiOptions

air = AeroOptions(
    coupling="strong",
    coupling_iterations=40,
    coupling_tolerance=5e-5,
    iterations=100,
    tolerance=1e-7,
)
options = MochiOptions(
    aero=air,
    step_kernel="pipeline",
    n_newton_iterations=32,
    newton_abs_tol=1e-4,
    pcg_abs_tol=1e-12,
    linear_tolerance_strategy="constant",
)
```

Pass the options to `create_mochi_scene` or `EnvOptions`. Set the air box to
fit the scene. Both periodic and [open boundaries](aero-open-flow.md) work.
The automatic step kernel selects the pipeline for strong mode. The monolithic
and graph kernels cannot run this outer iteration.

## How one substep works

1. Mochi stores the stage start and AERO transports air once. The previous
   accepted impulse initializes the trial load.
2. On each sweep, Mochi refreshes fixed-collider contact candidates for the
   trial air impulse and solves elasticity, inertia, damping and contact with
   the trial impulse divided by the timestep as a constant force. This
   contributes to the Newton residual and the work term for energy line search.
   Each trial starts at the same stage, with the same prescribed pin targets.
3. AERO updates sample positions and normals and solves for a new impulse.
   For trial impulse L and new impulse J, the interface approximates shell
   velocity by `v(L) + W (J - L)`. W is inverse lumped mass on free vertices
   and zero on pins. At a fixed point J equals L, leaving the velocity from
   Mochi's consistent mass solve.
4. Aitken relaxation updates the trial impulse independently in each environment.
   The residual bounds both the remaining normal slip against the actual shell
   velocity and the change predicted by W. A converged environment keeps its
   solution while the others finish.

Inspect `scene.mochi_solver.aero.sweeps` and `.residual` for the last substep.
Checkpoints include both and the impulse used to warm start the next solve.
The inner pressure/interface solve has its own `iterations` and `tolerance`.
Choose a tighter inner tolerance than the outer `coupling_tolerance`.

The Mochi side supports shells and fixed colliders. Use [native rigid links](aero-mixed.md)
for moving rigid bodies. Each sweep uses the same native rigid predictor.
The solver applies the accepted native correction once. Native contact and joint
limits stay outside the outer loop.

A failed Newton solve or exhausted coupling budget raises an error. The solver
restores the shell's stage-start position and velocity and discards trial air
updates. Restore a scene checkpoint before retrying, since the simulator clock
and other solvers can already have advanced. Try a smaller timestep and check
the indicated solver's iteration budget. Tight Newton tolerances can be
unattainable in single precision.

## Accelerating the interface solve

For stiff shells or closely spaced folds, set `anderson_depth=8` in
`AeroOptions(coupling="strong", ...)`. Each environment mixes its own recent
load predictions by minimizing the residual of their affine combination.
The history starts empty at every substep. Convergence still requires a
fresh shell solve and air projection at the proposed load. Depth zero
keeps the default Aitken relaxation. Larger histories cost extra storage
and a small dense solve per iteration.

See [Paper flight and landing benchmarks](aero-benchmarks.md) for free-flight and contact measurements.

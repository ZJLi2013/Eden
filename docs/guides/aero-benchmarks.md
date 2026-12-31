# Paper flight and landing benchmarks

Run the four Mochi shells in initially still air. Each movie shows the
deforming mesh, a side view of its centre of mass and a trace of the measured
motion. The camera follows the falling cards and the airplane. The landing
camera stays fixed on the floor.

```bash
uv run python examples/recipes/physics/aero_benchmarks.py --case all --video
```

Choose `plane`, `card`, `flutter` or `landing` for a single run. The default
is `card`. Use `--record` on a compute node and `--replay` with the same case
and output directory on a machine with FFmpeg and libx264. The default
directory is `renders/aero`. The NPZ contains times, vertex positions and
velocities in SI units, triangle indices, triangle areal densities (kg/m²) and a floor contact flag. The `sweeps` and `residuals`
arrays store iteration counts and maximum interface errors (m/s) for
each physics step, starting with the first step after release. JSON
includes the reference values and signed differences. Use `--steps 10` for
a short release test. One sample spans 5 ms. The cards take four 1.25 ms steps per sample.
The airplane and landing take two 2.5 ms steps. All cases save positions
and velocities every 2.5 ms, including the initial state. For each card
we also save horizontal centre velocity after every solver step (`drift`)
and run a separate ten-step release probe. The `release_*` arrays store
probe times, centre velocities, sweeps and residuals.

## Reading the comparison

The following measurements come from one double-precision run per case on
Babel and published STRING results at commit `6f8f6c6`. The STRING checkout
lacked the folded OBJ and build files for a new run. These are reference
observations. The tests check measurement logic independently of the
observed trajectories.

| Experiment | Eden | STRING |
| --- | --- | --- |
| [Unclipped E1 airplane](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s5/ledger.md#L7-L18) | Glide ratio 1.544 | 0.809 |
| [V5 square card](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L158-L160) | Release 0.8681, net pitch −22.9°, transient | 0.8827, +276°, tumble |
| [V5 wide card](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L189-L201) | Release 0.8702, net pitch −9.1°, transient | 0.8388, +17.4°, flutter |
| [V6(a) landing](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L158-L160) | First force at 0.5675 s, minimum clearance +0.106 mm | First pair at 0.56372 s, no reported penetration |

### Launch

The [E1 release](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/app/config/aero/launch_e1.json) starts 0.9375 m above
the floor with the nose up 5° at 2.8 m/s. The [crease pattern](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/tool/plane/crease_pattern.py)
keeps the full wing width for the aft 192 mm. The 45° corner folds put
two layers of stock forward of this line. The [reference design](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/asset/aero/plane_a4.json)
has a 20 mm keel, 297 mm length, 174.54 mm span and 4.9896 g mass.

Eden uses a single connected shell. Before building the scene,
`sheet.set_shell_density(...)` assigns 80 or 160 g/m² to each triangle.
This affects inertia, gravity, the AERO coupling solve and measured centre of
mass. Elastic coefficients stay uniform. The centre is 142.31 mm from the
tail, within 0.11 mm of the reference. The earlier taper put it about 20 mm
farther aft. Separate flap motion, self-contact and the relaxed folds are
absent. Eden exposes both sides of the keel to air. STRING masks one side.

With the previous elastic properties and the corrected outline, a uniform
4.9896 g shell gave a glide ratio of 0.711 on Babel. Moving the same mass
into the folded distribution raised the ratio to 2.338. The new plane uses
0.1 mm stock with a 2 GPa modulus and ten times its flat plate rigidity.
Linear air interpolation gave a glide ratio of 2.425 and a peak pitch of 20.4°.
With the same three-point kernel as the cards, the plane pitched up to 39.1°
(STRING reported 53°), stalled and moved back after reaching 1.395 m. It travelled
1.217 m net over a 0.788 m drop before crossing at 1.430 s. The longer
flight distance increases the discrepancy with E1's failed glide.

The [flight metric](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/tool/plane/check_glide.py) divides horizontal
centre displacement by height lost. Eden stops at the first vertex crossing
of the floor or 3 s. STRING uses a contact margin. Both miss its target
of 3. The pitch trace follows the launch axis using a least-squares rigid fit.

### Card motion

Both cards start at rest at 1.5 m, pitched −10°, with a 50 mm chord,
a 50 or 125 mm span and 200 g/m² areal mass. They use 0.25 mm stock,
density 800 kg/m³, Young’s modulus 3.5 GPa and Poisson ratio 0.3.
The shell vertices start 6.25 mm apart along the sheet axes.

The [V5 release code](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/tool/aero_v6.py#L503-L511) reads the tenth
solver step. The [S7 run](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L107)
used 10,300 steps in 100 frames. The release probe therefore restarts
from the same initial state and divides downward centre speed at
10 × 5/103 ms by free-fall speed at that instant. It uses a 0.00001 m/s
coupling tolerance. The old 50 ms measurement is still available as
`speed_ratio_50ms`. Old recordings without probe data give a null
`release_ratio`.

At 5 ms intervals we unwrap the pitch between the two edge centroids.
An absolute net turn of at least 180° counts as tumbling. Otherwise flutter
requires two pitch reversals exceeding 2° and at least one horizontal
drift reversal after excluding speeds at or below 0.01 m/s. The comparison
ends at 0.5 s. Both cards continue to 0.8 s, reported under `extended`.

The three-point immersed-boundary kernel (`peskin3`) keeps the sum of
squared interpolation weights constant as a vertex crosses a cell. It uses
the same weights to transfer momentum back to the air. Both release
errors still exceed STRING’s ±0.005 band.

The square’s pitch spans 55.0° in the first 0.5 s. It reaches +22.1°
and then reverses to −32.9°. The wide card also reverses once. Both
satisfy the flutter rule by 0.8 s. Neither tumbles. The previous linear
kernel produced wide-card flutter sooner, with +23.7° net pitch at 0.5 s,
but its ten-step release ratio was 0.9426. Run both kernels with the same
air grid to check the tradeoff.

```bash
uv run python examples/recipes/physics/aero_benchmarks.py --case flutter --card-kernel linear --video -o renders/linear
uv run python examples/recipes/physics/aero_benchmarks.py --case card --card-steps 103 --steps 100 --record -o renders/fine
```

The second command matches the S7 step count, uses a 0.00001 m/s
coupling tolerance, saves one sample per 5 ms and stops at 0.5 s.
The square’s pitch span increased to 62.7° but its net turn was −29.5°.
The timestep alone does not explain the missing tumble.

The [published repeats](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L189-L201)
also differ in regime. STRING transports particles on an adaptive air grid.
Eden uses donor-cell transport and enforces normal velocity at discrete
vertices. The resulting wake and stability of the falling sheet depend on
both grid spacing and shell resolution. Grid convergence remains unverified.

### Landing and numerical limits

A level 297 × 210 mm sheet falls 200 mm onto a Mochi plane. Its 1 mm
effective shell preserves the 80 g/m² areal mass and nominal bending
stiffness of 0.1 mm paper, with lower in-plane stiffness. The lower air
wall is half a cell (15 mm) below the plane. Five faces are open.

Mochi's default interior triangle samples can miss a corner crossing the
floor. This case uses `boundary_element_type="vertex"`, which divides
each triangle's area equally among its corners. The contact ramp begins
at 0.15 mm with a 0.05 mm smoothing half-width. The first nonzero force
appears 3.78 ms after STRING's first reported floor pair. The events use
different criteria. The clearance is the minimum signed vertex height
across the full run. No post-step clamping is applied. This test does
not measure air leakage or the pressure plateau.

### Air window and coupling

All cases use [strong coupling](aero-strong.md). The airplane and landing
use Anderson mixing with eight previous loads. The cards use Aitken
relaxation. Each step must converge within 180 sweeps. The summary
reports the worst residual and maximum sweep count over the run.

The airplane (10 mm cells) and cards (3 mm cells) fly in initially still air with
open boundaries. A moving window follows the shell in whole-cell
increments. It preserves overlapping face velocities in world space,
fills new cells with still air and projects the result to restore
incompressibility. The finite window discards the distant wake. The
landing grid stays fixed. These differences from STRING's adaptive
air discretization limit quantitative agreement.

## Wake transport and moving refinement

Run each variant in a separate directory. This keeps release conditions,
the coupling tolerance and the scoring windows fixed.

```bash
uv run python examples/recipes/physics/aero_benchmarks.py --case all --fine-landing --record -o renders/donor
uv run python examples/recipes/physics/aero_benchmarks.py --case all --transport muscl --record -o renders/muscl
uv run python examples/recipes/physics/aero_benchmarks.py --case all --transport muscl --adaptive --record -o renders/patch
```

The default `AeroOptions(transport="donor")` uses donor-cell fluxes.
`transport="muscl"` reconstructs left and right velocities with a
monotonized central slope limiter. Adjacent cells share a momentum flux.
Both Runge–Kutta stages project the velocity. The advective and diffusive
CFL limit falls from 0.85 to 0.45. Each environment advances on its own
clock. The recipe allows 128 subcycles for this more expensive option.
Near the box boundary, the end cells revert to piecewise constant states.
Open faces use interior momentum on outflow and ambient `wind` momentum
(zero in still air) on backflow. Prescribed inlets still supply their configured velocity.

The `--adaptive` option tracks the shell with a fine patch inside an open
coarse grid. The original fine spacing and cell count stay fixed. Coarse
cells are twice as wide. Together these grids cover eight times the fine
volume with twice its cell count. A uniform fine grid covering the same
volume would require eight times the cells. This comparison counts grid
cells only. It excludes interpolation buffers and pressure workspaces.

At each recording interval the outer grid advances over the elapsed time.
Each covered coarse face receives the average of four fine faces. The
grids then move in whole coarse cells. Coincident fine faces keep their
values. Trilinear interpolation at staggered face positions supplies new
fine faces and the patch's exterior normal velocities. The coarse exterior
receives quiescent air. Both grids project again after transfer.

This is a body-following, two-level approximation with separate pressure
solves. The projections can change interface fluxes. The shell couples
only on the fine grid, and the far wake is lost when it leaves the coarse
box. STRING uses particle flow maps and an adaptive octree. The two-level
mode supports a single environment without wind or sources, six open faces
and axis lengths divisible by four with at least eight cells. The landing
case retains a fixed grid and floor even with `--adaptive`.

The default donor landing keeps its original 30 mm spacing. MUSCL uses
20 mm cells for landing because the 30 mm run failed to converge near
touchdown, even with additional Newton iterations. Use `--fine-landing`
for a matched donor control. Both runs keep the original contact ramp,
2.5 ms timestep and convergence tolerances. The 20 mm box spans
0.68 × 0.56 × 0.42 m, with the floor half a cell above the lower wall.

Run `uv run pytest -q tests/engine/solvers/aero/test_wake.py` for a
translating Taylor–Green vortex, per-environment timing and a return trip
through the coarse wake. The vortex test compares velocity error against
an exact translating solution and measures kinetic energy after subtracting
the uniform drift. The flight metrics separately measure motion of the
coupled shell.

## Particle wake transport and triangle sampling

```bash
uv run python examples/recipes/physics/aero_benchmarks.py --case all --transport particles --sampling centroid --video
```

The two options are independent. Use `--sampling vertex` for a control
with identical transport. The default remains donor transport and vertex
sampling. The particle landing uses the same 20 mm box as MUSCL.

With `AeroOptions(transport="particles")`, each active staggered face
seeds one particle carrying its velocity component. A midpoint step
moves the particles with all three velocity components. Each deposits
mass and momentum on up to eight nearby faces of its own component.
A limited linear reconstruction reduces smoothing. Periodic domains
restore the mean momentum per component. At open boundaries particles
can leave and the missing volume is filled with ambient `wind` (still air
when `wind` is zero); prescribed inlets supply `inlet_velocity`. The grid
applies viscosity, sources and a pressure projection each substep.

The solver re-seeds from the grid every CFL substep. Strong coupling
can retry a shell step without advancing the air twice. This approach
uses temporary storage for the eight deposition weights and indices per
particle. It discards subcell history on remeshing, unlike STRING's
persistent flow maps. With `--adaptive`, both levels transport particles
and exchange grid velocities.

With `AeroOptions(shell_sampling="centroid")`, each triangle supplies
one normal and one velocity at its centroid. This keeps the two normals
on either side of a fold distinct. The transpose of the velocity
interpolation shares each impulse equally among the three vertices,
preserving work, force and torque. The projection accounts for shared
vertices when computing how one triangle's impulse changes its neighbors'
normal velocities. Fixed vertices transfer their reaction to the support.
The shell solver reports slip per triangle and impulse per vertex.

### Wake retention

On Babel, an inviscid translating Taylor–Green vortex on a 32 × 32 × 4
periodic grid gave the following results after 32 steps of 1/128 s.
Velocity error is the L2 norm of the difference from the analytic field
divided by the norm of the analytic velocity fluctuation.

| Transport | Relative error | Fluctuation energy retained |
| --- | ---: | ---: |
| Donor | 12.18% | 77.34% |
| MUSCL | 1.01% | 99.63% |
| Particles | 1.16% | 100.04% |

Particles gained a small amount of energy at 0.25 s. At 4 s (512 steps)
they retained 99.76% with 4.43% relative error. This test checks
smooth advection in free air. It does not measure wake shedding at a
moving paper edge.

### Flight and contact with particle transport

One FP64 Babel run per configuration, with the single-level grid and the reference windows above.

| Metric | Particle + vertex | Particle + centroid | STRING |
| --- | ---: | ---: | ---: |
| Square release ratio | 0.8681 | 0.8792 | 0.8827 |
| Square pitch at 0.5 s | −24.0° | −19.9° | +276° |
| Wide release ratio | 0.8702 | 0.8671 | 0.8388 |
| Wide pitch at 0.5 s | −5.9° | −10.3° | +17.4° |
| Airplane glide ratio | 1.545 | 0.862 | 0.809 |
| Landing time | 0.5500 s | 0.5025 s | 0.56372 s |

The airplane reached 52.5° peak pitch against STRING’s 53°. Triangle sampling reduced the absolute glide-ratio error by 93% relative to the vertex control.

Triangle sampling cut the square release error by 76%. Both cards were transient at 0.5 s and fluttered by 0.8 s with triangle sampling. The square still did not tumble. The wide card’s initial acceleration improved slightly while its pitch moved farther from the reference. Both landing runs used the same 20 mm spacing. Triangle sampling gave 0.113 mm minimum clearance but landed 61 ms early. Eden detects the first force and STRING reports the first contact pair.

## Persistent flow maps

Run the four cases with the same triangle constraints and grid spacings
as the particle comparison. This option is independent of the moving outer patch.

```bash
uv run python examples/recipes/physics/aero_benchmarks.py --case all --transport flowmap --sampling centroid --video
```

### Material history

`AeroOptions(transport="flowmap")` tracks the forward displacement of
each staggered seed and its carried momentum. A midpoint trace uses the
current velocity at the particle location. The difference between the
accepted grid velocity and the previous deposit contains the pressure,
viscous, actuator and shell corrections. Sampling that difference at
the particle updates its reference momentum. The solver averages the
mapped deposit and a fresh particle deposit to limit distortion and
fill gaps. The map restarts after `map_steps` CFL substeps (default 3,
range 2–4). This bounds displacements within the interpolation halo.

The predicted maps remain separate from accepted history until the
coupling solve succeeds. Direct users of `MACGrid` should call
`grid.commit(grid.advance(dt))` to advance both velocity and history.
Mochi checkpoints include displacement, reference momentum, the last
deposit and the clock for each environment. A moving window shifts
the histories with their reference lattice and clears newly exposed cells.

### Flow-map accuracy

On Babel, the same translating vortex with three-step maps gave 1.006%
relative velocity error and 100.009% energy retention after 32 steps.
At 512 steps it retained 99.74% of the energy but had 14.33% velocity
error, above the remeshed particles' 4.43%. Energy alone misses this
drift. In a local CUDA sensitivity check, rebasing every two steps
reduced the 512-step error to 7.46%. Four steps gave 14.03% error and
103.04% energy retention. The coupled comparisons keep the default
three-step window throughout.

### Coupled results on Babel

Each configuration uses triangle sampling and FP64 with the original
interface and strong coupling tolerances.

| Metric | #109 particles | Uniform flow maps | STRING |
| --- | ---: | ---: | ---: |
| Airplane glide ratio | 0.862 | 0.870 | 0.809 |
| Airplane peak pitch | 52.5° | 52.3° | 53° |
| Square release ratio | 0.8792 | 0.8792 | 0.8827 |
| Square pitch at 0.5 s | −19.9° | −21.1° | +276° |
| Wide release ratio | 0.8671 | 0.8671 | 0.8388 |
| Wide pitch at 0.5 s | −10.3° | −10.3° | +17.4° |
| Landing time | 0.5025 s | 0.5075 s | 0.56372 s |

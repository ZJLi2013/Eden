# Couple a Mochi shell to air

![Pinned sheet lifting beside the air velocity field](../assets/aero/gust.webp)

Run a free drop into still air and a pinned sheet in an upward gust. Each run simulates
200 ms in 100 steps. The recipe defaults to CUDA and double precision. Add `--cpu` to
any recipe command to run locally.

```bash
uv run python examples/recipes/physics/aero_sheet.py --case gust --vis
uv run python examples/recipes/physics/aero_sheet.py --case drop --record
uv run python examples/recipes/physics/aero_sheet.py --case gust --record
uv run pytest -q tests/engine/solvers/aero
```

Use `--vis` on a machine with a display to orbit the 3D sheet in the Genesis viewer.
Use `--record` on a headless machine to write an animated WebP and an NPZ file under
`renders/aero/`. Combine both flags to save the run while watching. Override the
directory with `--output-dir`.

The animation plays at 30× slow motion. The left panel tracks the shell with red
dots at fixed vertices. The right panel shows the central row of the sheet in orange
and the surrounding air in the x-z plane. Arrows show flow direction and color
shows in-plane speed. The color scale is fixed within each run and differs between cases.

Both cases use a 10 cm square sheet with 81 vertices, 128 triangles and an areal
density of 80 g/m². The free sheet starts at 0.50 m. The gust case starts at 0.40 m
with the negative x edge fixed and an initial air velocity of (0.65, 0, 1.2) m/s.
The wind evolves with the flow. Changing the support and starting height makes these
different demonstrations, so their difference does not isolate the effect of wind.

The recipe prints mean vertex height, peak absolute normal velocity mismatch and
peak absolute grid divergence. With `--record`, `renders/aero/{drop,gust}.npz`
contains the initial state and every step. Use `time` (s), `vertices` (m), triangle
indices `faces` and fixed indices `pins` for the shell. The `air` array holds the
cell-centered x, y and z velocities in m/s averaged across the two layers adjacent
to y = 0. Its axes are time, component, x and z. Cell centers lie at
`origin + (index + 0.5) * dx`.

## Enable air in another scene

```python
from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.mochi import MochiOptions

mochi_options = MochiOptions(aero=AeroOptions(iterations=48))
```

Pass these options to `EnvOptions` or `create_mochi_scene`. Add a Mochi shell before
building the scene. With the default `aero=None`, Mochi allocates no air grid.
Use backward Euler with sleeping disabled. Use `set_vertices_fixed` for pins.
Rigid attachments are unsupported. Each environment has its own grid shared by
all its shells. Scene checkpoints include the air velocity, shell impulses and
normal velocity mismatch, including for partial resets.

## Numerical method and limits

To solve for motion and air load in the same substep, see [Strong coupling](aero-strong.md).

In the default split mode, Mochi predicts shell motion with its implicit elasticity
and contact solve. AERO transports face velocities on a periodic staggered grid
with conservative upwind fluxes, explicit viscosity and CFL substeps. A discrete
FFT pressure projection removes divergence while preserving mean velocity.

A preconditioned conjugate gradient solve matches normal velocity at each shell
vertex. Trilinear interpolation and its transpose exchange equal and opposite
impulses between air and free vertices. Pins transfer their reaction to the support.
Tangential flow is unconstrained. The corrected shell velocity enters the next
Mochi predictor. Positions already advanced in this substep are unchanged.

Inspect `scene.mochi_solver.aero.grid.velocity` (environment, component, x, y, z),
`aero.impulse` (N·s per vertex) and `aero.slip` (m/s per vertex). If the normal
residual exceeds `tolerance`, increase `iterations` or refine the grid. Keep grid
spacing close to the vertex spacing to resolve nearby constraints.

This Eden implementation takes inspiration from
[STRING AERO](https://github.com/ExcitedButter/String/tree/ed8d6f8c0fc610da7dc59f6700e1335e4e1eefd9/String_World/AERO).
Eden defaults to a uniform periodic grid and split velocity projection. STRING uses adaptive
air discretization and consensus ADMM. The default box measures 30 × 30 × 40 cm
with 12.5 mm cells. Flow wraps across boundaries, so increase the domain to study
sensitivity to periodic images. The examples exercise two-way coupling and do not
establish agreement with physical paper or STRING. For native rigid bodies, use the
separate [rigid coupling](aero-rigid.md).

To add native Genesis rigid bodies or robots, see [Shells and Robots in Air](aero-mixed.md).

## Virtual wind tunnel

For an inlet and a pressure outlet, see [Open air boundaries and flow sources](aero-open-flow.md). The following recipe uses periodic flow.

Compare three fixed plates in parallel at 0°, 15° and 35° angle of attack.
The `aero_wind_tunnel.py` recipe
runs for 1.2 seconds (600 steps of 2 ms), giving about 24 seconds of
video at 20x slow motion. Use `--steps` to adjust the duration. The movie shows the midspan air speed, smoke bands carried by
the recorded velocity in that plane and the instantaneous plate loads. The terminal reports mean
forces over the last 50 steps (100 ms by default).

```bash
uv run python examples/recipes/physics/aero_wind_tunnel.py --speed 2 --video
```

Add `--cpu` to use the CPU. For headless runs, use `--record` and then
`--replay` with the same `-o` directory. The NPZ contains the time, angles,
grid spacing, chord, target speed, mean velocities, midspan flow, force
vectors in newtons, normal slip and divergence. MP4 rendering uses FFmpeg.

Each 20 × 15 cm plate sits in its own periodic box. The driver ramps up
over 80 ms, then maintains the requested mean flow along +x before each
projection. The plate removes momentum from the air. AERO sums the normal
impulses on the plate and divides by the timestep to obtain drag (+x)
and lift (+z). At zero incidence, the free-slip model predicts zero drag.
The periodic domain has no tunnel walls or open inlet and outlet. Use
these loads for comparisons within this model.

### Three-dimensional test models

Use the textured OBJ models shipped with Genesis. These options load
`Airplane/airplane.obj`, `dragon/dragon.obj` and `duck/duck.obj` under
`genesis/assets/meshes`. The recipe centers each bounding box, turns the
model into the wind and scales its longest dimension to 430, 320 or
265 mm respectively. The airplane's propeller stays fixed.

```bash
uv run python examples/recipes/physics/aero_wind_tunnel.py --model airplane --video
uv run python examples/recipes/physics/aero_wind_tunnel.py --model dragon --video
uv run python examples/recipes/physics/aero_wind_tunnel.py --model duck --video
```

Use `plane` for the procedural swept-wing model.

```bash
uv run python examples/recipes/physics/aero_wind_tunnel.py --model plane --video
```

AERO samples triangles at roughly one grid spacing (10 mm). The procedural
plane uses mirrored samples on the union of its solids. The Genesis models
use the full OBJ surface so asymmetric details are preserved. Thin features
and gaps below the grid spacing may be under-resolved.

Seven smoke streams make the airflow visible. The upstream feed contains
57,344 passive particles. Fresh smoke enters at intervals set by the
distance the feed travels, even if particles linger in the wake. Inside the box they follow the three staggered
velocity components. The renderer hides particles behind the model and
combines the visible particles into translucent wisps. Smoke has no effect
on lift or drag. The camera moves around the fixed model and the force
charts scale independently.

Use the same `--model` when replaying a recording. The NPZ contains the
triangles, face colors or UV coordinates and texture, boundary samples and
half-precision `smoke` positions. Budget about 197 MiB for 601 frames of
uncompressed particle positions. Older recordings with sparse `tracers`
still play back, with less detail than a fresh run.

These are simplified scale models with free-slip surface constraints.
The grid still contains air inside them. The models differ in frontal area, so compare the measured
loads without interpreting them as drag coefficients.

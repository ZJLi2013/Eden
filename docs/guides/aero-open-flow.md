# Open air boundaries and flow sources

Use a finite air box when a wake should leave the scene or when a nozzle supplies
or removes air. The same options work with [Mochi shells](aero-sheet.md),
[native rigid links](aero-rigid.md) and [mixed scenes](aero-mixed.md).
Existing scenes default to the periodic FFT solver.

## Run the four examples

```bash
uv run python examples/recipes/physics/aero_open_flow.py --case all --video
uv run python examples/recipes/physics/aero_open_flow.py --case jet --cpu --record
uv run python examples/recipes/physics/aero_open_flow.py --case jet --replay
```

Each run covers 360 steps of 4 ms. Use `--steps` to change the duration.
The simulation saves the velocity slice and diagnostics under `renders/aero`.
Video export requires FFmpeg with libx264. The renderer advects passive dye
through the recorded x–z midplane. Arrows show the local velocity direction.
The overlay reports flow out of the whole box, including negative inlet flux.

| Case | What to inspect |
| --- | --- |
| `tunnel` | Smoke deflects around an immersed plate. Air enters at 1.3 m/s and exits on the right. |
| `fan` | A disk transfers momentum to the air without adding volume. |
| `jet` | The nozzle oscillates through ±0.32 radians. The plume follows with a delay. |
| `suction` | A 0.22 m/s inlet and an open face supply air to a localized sink. |

## Choose the six faces

```python
from eden.engine.solvers.aero import AeroOptions, AirSource

options = AeroOptions(
    resolution=(64, 20, 32),
    origin=(-0.48, -0.15, -0.24),
    spacing=0.015,
    boundaries=("inlet", "open", "wall", "wall", "wall", "wall"),
    inlet_velocity=(1.3, 0, 0),
    sources=(AirSource(kind="fan", center=(-0.27, 0, 0), radius=0.09, speed=2.8),),
)
```

The order is **x−, x+, y−, y+, z−, z+**. Each inlet fixes the inward normal
component of the shared velocity vector and uses its tangential components
for incoming transport. A wall fixes normal velocity to zero and allows free slip.
An open face sets exterior pressure to zero and extends velocity with zero
normal gradient for transport. It allows reverse flow. Include at least one open
face to fix the pressure reference. Keep immersed samples inside the box.

The finite grid stores both end faces in a padded velocity tensor of shape
`(batch, 3, nx+1, ny+1, nz+1)`. Use `grid.box.component(grid.velocity, axis)`
to select the physical faces. Only the component's own axis has an extra sample.
The pressure solve diagonalizes three one-dimensional difference operators
once and applies dense transforms at each projection. Cost grows with each
axis length. Use moderate grids and double precision when measuring small
residuals. The air step enforces inlet speeds and port fluxes, while the solid
impulse solve projects increments with homogeneous boundary values.

## Control a source

Use SI units and world coordinates. Choose a radius of at least one cell,
preferably several cells, and keep the disk away from the box edges.
Each actuator has a smooth radial profile and a thickness of a few cells.

- A **fan** relaxes velocity toward the directed target over a cell crossing
  time. Fans also work in periodic boxes.
- A **jet** adds volume at π × radius² × speed and injects momentum along the
  normalized direction.
- **Suction** removes the same volume rate and the local momentum it carries.
  Direction sets the disk orientation. Air can enter from either side.

For a moving nozzle, replace the sources before stepping. Pass an empty list
to switch them off. For example, given a built Mochi scene, run

```python
grid = scene.mochi_solver.aero.grid
jet = AirSource(kind="jet", center=(-0.32, 0, 0), direction=(1, 0, 0.2), radius=0.045, speed=3.2)
grid.set_sources([jet])
scene.step()
grid.set_sources([])
```

Source settings are shared across environments. Each environment has its own
flow state. Reapply time-dependent controls when restoring a trajectory:
Mochi's `scene.reset()` restores the build-time velocity checkpoint (projected
with the initial `options.sources`), whereas `SharedRigidAero.reset()`
re-projects against the current `grid.sources`.
Prescribed actuators exchange momentum with an external supply. They do not
model blades, a solid casing, or reaction forces on a robot holding the nozzle.
To check continuity, monitor `grid.divergence(grid.velocity) - grid.target_divergence`.
The target integrates to the signed source flow rate.

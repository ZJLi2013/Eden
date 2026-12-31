# Couple a native Genesis rigid body to air

AERO can exchange momentum with a free body, a hinged rotor or a slider in the
native Genesis rigid solver. To include Mochi shells, use the [mixed scene setup](aero-mixed.md).

![Rigid AERO examples showing each mechanism and a vertical velocity slice](../assets/aero/rigid.webp)

## Run the four examples

```bash
uv run python examples/recipes/physics/aero_rigid.py --case plate --vis
uv run python examples/recipes/physics/aero_rigid.py --case card --vis
uv run python examples/recipes/physics/aero_rigid.py --case turbine --vis
uv run python examples/recipes/physics/aero_rigid.py --case piston --vis
```

The 3D viewer shows the body while Genesis steps. Use `--cpu` for local CPU execution.
The headless workflow records a trace and renders the body and air side by side.
Use FFmpeg with libx264 on the rendering machine.

```bash
uv run python examples/recipes/physics/aero_rigid.py --case all --video
# Alternatively, record on a cluster and replay the files on a workstation.
uv run python examples/recipes/physics/aero_rigid.py --case all --record -o renders/aero
uv run python examples/recipes/physics/aero_rigid.py --case all --replay -o renders/aero
```

| Case | Native motion | What drives it |
| --- | --- | --- |
| Plate | Free 140 × 120 mm plate | Gravity from rest in still air |
| Card | Free 120 × 80 mm card | Gravity and an initial 85 rad/s spin about y |
| Turbine | Three pitched blades hinged about x | An initial 2.5 m/s flow along x, with no motor |
| Piston | 160 × 160 mm face sliding along z | A spring and damper tracking a 5 Hz sinusoidal target |

The wind evolves freely. The piston moves in open air with flow around its edges.
The guide rod, hub, spokes and floor grid in the replay are visual references.
Only the sampled panels interact with air.

Each default run includes the initial frame and 144 steps at 2 ms. The MP4 shows one
sample per frame at 25 fps. The NPZ file contains seconds, world link positions in
meters, wxyz quaternions, generalized velocities, local panel corners and sample points,
and world impulses on the body in N·s. The `air` array has axes time, component, x, z.
It averages cell-centered velocities across the two layers adjacent to y = 0. Color
encodes in-plane speed with a fixed scale per case. Orange lines show intersections
of panels with this slice. A blade outside the slice leaves no line.

## Integrate with a scene

Build a Genesis scene with `SimOptions(substeps=1)` and double precision. For
a horizontal 10 cm square centered on a moving link, sample its mid-surface once.

```python
import numpy as np
from eden.engine.solvers.aero import AeroOptions
from eden.engine.solvers.aero.rigid import RigidAero

axis = np.linspace(-0.04, 0.04, 5)
points = np.array([(x, y, 0) for x in axis for y in axis])
normals = np.tile([0, 0, 1], (len(points), 1))
options = AeroOptions(origin=(-0.15, -0.15, -0.20), iterations=80)
aero = RigidAero(scene, body.links[0], points, normals, options)
for _ in range(100):
    aero.step()
```

Use the internal link frame reported by `relative=False`. Use `align=False` when
authoring samples in the original mesh frame without a morph offset. Aim for sample
spacing near the grid spacing. Dense, nearly coincident constraints can make the
projection ill-conditioned. Increase `iterations` or coarsen the surface samples
if the solver reports excessive normal slip.

Call `aero.step()` once per advance. It calls `scene.step()` internally. Apply controls
before that call. AERO projects velocities before Genesis samples the sensors.
Genesis 1.6 has no public hook at this point, so the wrapper temporarily wraps
the scene's sensor manager step and restores it even if stepping raises.
Use `aero.reset(envs_idx)` alongside the corresponding scene reset.
Air lives in the wrapper, outside the native scene checkpoint. Save and restore
`aero.grid.velocity` separately for a mid-flight restart.

## Share one grid between bodies and robots

![Two free plates, a robot beneath a plate and two articulated arms](../assets/aero/shared.webp)

```bash
uv run python examples/recipes/physics/aero_shared.py --case plates --vis
uv run python examples/recipes/physics/aero_shared.py --case paddle --vis
uv run python examples/recipes/physics/aero_shared.py --case arms --vis
uv run python examples/recipes/physics/aero_shared.py --case all --video
```

These zero-gravity examples isolate the response to initially still air. The
orange body supplies the motion. The blue body begins at rest. No joints connect
the two bodies. Use `--record` on a compute node and `--replay` on the rendering
machine to split simulation and MP4 export. Each default run covers 360 ms.

| Case | Orange driver | Blue receiver |
| --- | --- | --- |
| `plates` | Free plate launched upward at 0.85 m/s | Second free plate |
| `paddle` | Two revolute joints tracking sinusoidal targets at 4 Hz | Free plate above the arm |
| `arms` | Same driven two-link arm | Second two-link arm with passive springs and damping |

The video shows vertical displacement relative to the initial position. It tracks
the plate center or the midpoint of the passive arm's outer edge. In the air
slice, the two colors identify intersections with the respective bodies.

Register the sampled surfaces in a single wrapper after building the scene.
For example, given a robot, a separate free body and samples in each link's
internal frame, use the following pattern.

```python
from eden.engine.solvers.aero.rigid import SharedRigidAero

surfaces = [
    (robot.get_link("shoulder"), shoulder_points, shoulder_normals),
    (robot.get_link("elbow"), elbow_points, elbow_normals),
    (plate.links[0], plate_points, plate_normals),
]
air = SharedRigidAero(scene, surfaces, options)
air.step()
elbow = robot.get_link("elbow")
impulses = air.impulse[:, air.sample_slices[elbow.idx]]
```

Each link takes one pair of matching (N, 3) arrays. Concatenate samples from
multiple panels on the same link before registration. Unsampled links contribute
to the robot's native dynamics but have no direct air boundary. Use one wrapper
per scene because each call to `step()` advances the entire scene. Each batch
environment has independent air. The original `RigidAero` constructor registers
one link through the same implementation.

In shared recordings, `position` and `quat` include a link axis after time.
`counts` gives the sample count per link. Split `points` and the sample axis of
`impulse` at the cumulative counts. Joint coordinates `q` and generalized
`velocity` concatenate driver and receiver states in native Genesis order.

## Coupling and limits

Genesis predicts the pose and generalized velocity. At the updated pose, each
sample has normal **n** and offset **r** from the link origin. The row
`[n, r × n]` times the link spatial Jacobian gives the normal-speed Jacobian B.
For native mass matrix M and scalar sample impulses λ, the velocity correction
is `solve(M, B.T @ λ)`. The projected air receives the opposite impulses. The
shared AERO conjugate gradient solve matches normal speeds using the rigid mobility
`B @ solve(M, B.T)`. Tangential slip is allowed.

For each robot, the solver stacks the rows from every sampled link before
solving with its full mass matrix. An impulse at the elbow can therefore change
the shoulder velocity. Different entities have independent mass matrices, but
all samples participate in one pressure and normal-velocity projection. The
solver writes the resulting generalized velocity once per entity.

This split correction influences the next pose update. The projection does
not jointly resolve contact, joint limits or closed chains. The incompressible air defaults to periodic boundaries. See [open boundaries and sources](aero-open-flow.md). It treats
panels as thin immersed surfaces and does not remove enclosed solid volume.
These short examples demonstrate feedback. Aerodynamic coefficients remain uncalibrated.

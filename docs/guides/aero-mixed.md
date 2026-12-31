# Couple Mochi shells and Genesis rigid bodies through air

The three scenes below share one air grid across a sheet and one or more
native rigid links. Gravity is off and the air starts at rest. The gaps
between surfaces let you see the response without direct contact.

![A launched sheet and plate, a pinned sheet above an arm, and a sheet between an arm and a plate](../assets/aero/mixed.webp)

| Case | What to watch |
| --- | --- |
| `launch` | A sheet starts upward at 0.52 m/s. Air accelerates the initially stationary free plate above it. |
| `flag` | A powered two-joint arm moves below a sheet. The left edge stays pinned as the free edge bends. |
| `stack` | A powered arm, a free sheet and a passive plate exchange momentum on the same grid. |

Run one case in the live viewer or record all three with an air velocity slice.

```bash
uv run python examples/recipes/physics/aero_shared.py --case stack --vis
uv run python examples/recipes/physics/aero_shared.py --case mixed --video
```

Use `--cpu` for CPU simulation. To render elsewhere, replace `--video` with
`--record`, copy the NPZ files and run with `--case mixed --replay` in place
of `--case mixed --record`. Use `-o` to select the trace directory in both
commands. Rendering requires FFmpeg with libx264. Each movie shows 360 ms of
simulation at 20× slow motion. The right panel samples the air at y = 0.

## Register links before building the scene

Install Mochi with `MochiOptions(aero=AeroOptions(...))` before adding entities.
Add [Mochi shells](aero-sheet.md) and ordinary Genesis rigid entities. Supply
one entry per moving link, using points and normals in the link's internal
frame (`relative=False`). For example, given a paddle and a free plate,

```python
scene.mochi_solver.bind_rigid_air([
    (paddle, paddle_points, paddle_normals),
    (plate, plate_points, plate_normals),
])
scene.build(n_envs=1)
scene.step()
aero = scene.mochi_solver.aero
samples = aero.rigid.sample_slices[paddle.idx]
paddle_impulse = aero.rigid.impulse[:, samples].sum(dim=1)
```

The `aero_shared.py` recipe constructs the
geometry and sample arrays. Register all links in one call. Only registered
points and shell vertices interact with the air. Mochi owns the grid and
steps it with the scene. Use [SharedRigidAero](aero-rigid.md) only in
rigid-only scenes.

## How the solvers exchange momentum

In split mode, each physics substep starts with both solid solvers predicting motion.
AERO advances the air once and solves for normal impulses at all interfaces
together. Each articulated tree uses its full generalized mass matrix.
Shell vertices use lumped masses and pins have zero mobility. AERO applies
the opposite impulses to the air and corrects the solid velocities. The
position changes take effect on the next predictor.

[Strong coupling](aero-strong.md) repeats the Mochi solve with the updated air
load. Native rigid dynamics still advance once per substep.

Inspect `aero.grid.velocity`, shell `aero.impulse` and `aero.slip`, and native
`aero.rigid.impulse` and `aero.rigid.slip` after stepping. Slip measures the
remaining difference in normal velocity in m/s. Environments have separate
air states. Scene checkpoints include the grid and both sets of diagnostics.

Use the default Genesis LegacyCoupler, backward Euler and disabled sleeping
for Mochi. Mixed mode supports only shells on the Mochi side and native
rigid dynamics on the Genesis side. There are no cross-solver contact or
attachment constraints. Keep surfaces separated. The default air box uses periodic
boundaries and free slip. For [open boundaries and sources](aero-open-flow.md), set the same options on the shared grid. This split update is forward-only.

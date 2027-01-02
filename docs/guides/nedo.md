# Standalone NeDO inference in Eden

The runner reads the 15 example plans from [zhojyu/nedo at 7fdfb8c](https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933) and the released three-axis checkpoints. It runs the learned optimizer, mechanics and contact kernels in Quadrants by default. The optional Triton network runs on CUDA or ROCm. NeDO inference needs neither Warp nor training code. Existing Newton checkpoints keep the default one-scale deformable path.

## Run one scene

Run the NeDO recipe in `examples/recipes/nedo/standalone.py` from an Eden source checkout. Keep the standalone checkout for its config files, weights and optional renderer. Unpack the [example assets](https://github.com/zhojyu/nedo/tree/7fdfb8c#readme) next to that checkout or pass the extracted directory via `--assets`. The procedural beams and sphere need no asset download.

From the Eden repository root, with both checkouts side by side, run

```bash
uv run python -m examples.recipes.nedo.standalone \
    --config ../nedo/examples/configs/beam-stiffness-ratio.yaml \
    --weights ../nedo/checkpoints/2026-12-05.pt \
    --output outputs/beam --backend cpu
```

Add `--steps 1` to export the initial and first frames for a quick check. Omit the flag for the duration from the plan. Select NVIDIA with `--backend cuda` or AMD with `--backend amdgpu`. Dense garment scenes and the 76,309-vertex ball require considerable memory. The runner checks for contact overflow and non-finite results.

Each output directory receives `plan.yaml`, `rollout.npz`, `metrics.jsonl` and `result.json`. The archive contains saved step numbers and times, deformable and body positions, display faces, and component labels. The last interval may be shorter than the recording stride. Use the original rendering environment with `python render.py /absolute/path/to/outputs/beam` from the standalone checkout. This export handles the teapot surface skin and the full display mesh for bodies whose hands are excluded from contact. Genesis cameras also display the embedded teapot skin and animated bodies. The body uses a separate display mesh with the same entity segmentation ID as the deformable.

## AMD GPUs (ROCm)

Use the [ROCm installation instructions](../getting-started/installation.md#amd-gpus-rocm) with a matching PyTorch, torchvision and Triton stack. Genesis 1.7.0 requires PyTorch 2.11 or newer on AMD. From the repository root, install the checkout with `PIP_CONSTRAINT=rocm-constraints.txt pip install -e .` in the project’s ROCm virtual environment. Use `uv run --no-sync` to keep the pinned wheels.

Start with the default Quadrants FP32 network, then repeat with Triton. Check `backend`, `network_backend`, `precision` and `status` in each `result.json`.

```bash
for network in quadrants triton; do
    uv run --no-sync python -m examples.recipes.nedo.standalone \
        --config ../nedo/examples/configs/beam-stiffness-ratio.yaml \
        --weights ../nedo/checkpoints/2026-12-05.pt \
        --backend amdgpu --network-backend "$network" --precision auto \
        --no-warp-contacts --steps 10 --output "outputs/beam-amd-$network"
done
```

In Python, call `eden.init(backend=gs.amdgpu)` or use `gs.gpu` for automatic GPU selection. With AMD, `NedoOptions()` uses Quadrants for both the deformable and rigid networks. To run Triton, use `NedoOptions(network_backend="triton", precision="auto")` with Genesis' default zero-copy ndarrays. PyTorch exposes HIP tensors through its `cuda` device type. Automatic precision uses TF32 when the selected AMD target supports it in the installed Triton build, otherwise FP32. Explicit unsupported TF32 raises at build time. Use `--precision fp32` for comparisons across devices.

For recorded outfits, keep `--no-warp-contacts` and omit `--predictor-stretch`. The optional [garment graph](nedo-garment-graph.md) depends on NVIDIA's driver, NVRTC broad phase and CUDA conditional nodes. The native solver can still use Triton inference.

Run GPU suites in separate processes to isolate Genesis runtime initialization. The CLI test generates its own garment and weights. The recording comparisons additionally need the external reference data.

```bash
V=tests/engine/solvers/nedo
uv run --no-sync pytest -q "$V/test_standalone.py" -k standalone_backend_in_fresh_process
for module in test_network_triton test_network_graph test_optimizer_cuda collision/test_self_contact_cuda \
              test_launch test_stepper_cuda test_quadrants_cuda rigid/test_forces_cuda rigid/test_optimizer_cuda rigid/test_step_cuda; do
    uv run --no-sync pytest -q "$V/$module.py" || exit 1
done
```

## Multiple garments on a moving human

The initial port in [Eden PR #82](https://github.com/embodied-ai-nexus/Eden/pull/82) was too slow compared with original NeDO. The reimplementation builds on that code at `ee180c9` on a separate branch. Use the original standalone solver as the baseline for these scenes. The smaller Newton examples exercise different workloads.

With the released assets and the standalone checkout described above, run the full stair climb or the first two seconds of basketball from the Eden repository root.

```bash
uv run python -m examples.recipes.nedo.standalone \
    --config ../nedo/examples/configs/two-layers.yaml --assets ../nedo-examples \
    --weights ../nedo/checkpoints/2026-12-05.pt --output outputs/two-layers \
    --backend cuda --network-backend triton --precision fp16

uv run python -m examples.recipes.nedo.standalone \
    --config ../nedo/examples/configs/basketball.yaml --assets ../nedo-examples \
    --weights ../nedo/checkpoints/2026-12-05.pt --output outputs/basketball \
    --backend cuda --network-backend triton --precision fp16 --steps 600
```

The stair climb uses two garments on a prescribed body. Basketball uses three garments and a deformable body with two-way contact. Omit `--steps 600` for the entire recording. Add `--component-ids 0 2` to the basketball command to simulate only those components. A selection must keep both sides of every retained seam.

By default, all components come from the sequence's `garment.npz`. To combine archives fitted to the same body, add e.g. `garment_files: [skirt.npz, shirt.npz]` at the top level of a recorded YAML plan. Each path is relative to the sequence directory. Each archive uses local cloth indices and the same `body.npz` vertex order. Supply the fitted starting positions, rest geometry, triangles and integer component labels. Velocities default to zero. All layers share the plan's material and collide with each other. With several files, IDs start at zero and follow file order and then sorted local label order. A single archive retains its labels. The optional YAML field `component_ids` uses these IDs and the CLI overrides it.

Render with the upstream renderer in its own environment. To compare against a matching upstream export, run the following from Eden.

```bash
uv run python -m tests.engine.solvers.nedo.validation.compare_standalone \
    outputs/two-layers/rollout.npz reference/two-layers/rollout.npz
```

The comparison reports world-space RMS in millimeters for each component over all saved vertices and times, at the peak frame and at the final frame. A component can be a sewn panel. Compare the same components, vertex order and saved timeline. Repeat the original run to estimate contact variation.

## Python API

After initializing Eden, use

```python
from examples.recipes.nedo.standalone import load_example, rollout

example = load_example("../nedo/examples/configs/kick.yaml", assets="../nedo-examples")
rollout(example, "../nedo/checkpoints/2026-12-05.pt", "outputs/kick", steps=1)
```

For interactive control, `scene, entity, motion = example.build(weights)` builds an unbatched scene. Call `example.advance(scene, motion, step)` with steps starting at 1. For custom trajectories call `motion.set_target(vertices)` before each `scene.step()`. The target must preserve the original vertex order and connectivity. Recorded motion uses one substep, one subcycle and no additional rigid colliders. Destroy the scene when finished.

To capture RGB directly with a Genesis camera, add it before scene construction. For the Y-up teapot scene, use

```python
example = load_example("../nedo/examples/configs/teapot-flat.yaml", assets="../nedo-examples")
camera = {"pos": (0.05, 0.07, 0.45), "lookat": (0, 0, 0), "up": (0, 1, 0), "res": (512, 512), "fov": 40, "GUI": False}
scene, entity, motion = example.build("../nedo/checkpoints/2026-12-05.pt", camera=camera)
try:
    for step in range(1, example.steps + 1):
        example.advance(scene, motion, step)
    rgb = scene.visualizer.cameras[0].render()[0]
finally:
    scene.destroy()
```

For custom meshes use `NedoMesh(mesh=mesh, initial_positions=start)` with `ClothMesh` and `NedoCloth()` or `SolidMesh` and `NedoElastic()`. Positions are world coordinates. The mesh carries rest geometry, masses, stiffnesses, initial velocity and pin flags. The optional start array changes the reset positions while preserving rest geometry.

## Comparing rollouts

Use the same plan, assets and checkpoint for both runs. With the standalone reference environment active in the upstream checkout, run

```bash
python infer.py --config examples/configs/beam-stiffness-ratio.yaml \
    --weights checkpoints/2026-12-05.pt --output outputs/reference
```

From Eden, compare the exports in the original vertex order

```bash
uv run python tests/engine/solvers/nedo/validation/compare_standalone.py \
    outputs/beam/rollout.npz ../nedo/outputs/reference/rollout.npz
```

The command checks the saved steps, times, shapes and finite coordinates. It reports RMS position differences in millimetres separately for deformable and body vertices. The first saved sample after initialization can span several steps. The final aligned metric removes a best-fit translation and rotation to isolate shape differences. It does not measure pose accuracy. Use the world-space metrics for trajectory comparisons.

Pass `--morton` or `rollout(..., morton=True)` to spatially reorder unpinned meshes for simulation. Exports keep their original vertex and face order. Pinned meshes keep their simulation order as well. The `morton` field in `result.json` indicates whether reordering ran. Changing element order can change floating-point reductions and the resulting motion.

## Inference options

### CUDA garments in the regular solver

Use `warp_contacts=True` with a recorded outfit to run the fused counting and divide-and-truncate kernels through Eden's `MotionStepper`. This is an opt-in mode of the same `NedoSolver` used by `scene.step()`. The default remains Quadrants. The CUDA path supports an unbatched garment mesh with a prescribed body or a deformable body, including the basketball plan's attachments and hand exclusions. It requires one substep, one subcycle, FP32 particle state, Triton FP16 inference, CUDA graphs and counting contact reuse. For pinning, external force overrides, additional colliders, rigid bodies or multiple environments, use the Quadrants path.

The recorded CUDA graph uses Quadrants for motion, contact detection, gradients and projection. The remaining custom CUDA kernels enumerate broad-phase candidates and set graph conditions. The existing `warp_contacts` option and `nedo-warp` extra retain their names for compatibility. It requires Linux, Quadrants 1.6.0, a C++17 compiler and CUDA 13 headers for the runtime compatibility layer. See the [garment graph guide](nedo-garment-graph.md) for setup, supported operations and graph lifetime constraints.

The garment evaluator in `eden/engine/solvers/nedo/network/garment_triton.py` shares checkpoint packing, linear layers, normalization and the graph MLP with `network/triton.py`. Cloth and body use the same packed weights with separate mesh graphs and histories. The garment kernels are adapted from [NeDO 7fdfb8c](https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933) under Apache-2.0. No upstream Python package, checkout or training environment is needed. Supply the recording, example YAML, base configuration and learned weights as data. These examples assume the plans under `data/examples/configs`, `data/config.yaml`, the weights under `data/checkpoints` and a sibling `nedo-examples` directory.

```python
import eden
import genesis as gs
from examples.recipes.nedo.standalone import load_example

eden.init(backend=gs.cuda)
example = load_example("data/examples/configs/basketball.yaml")
scene, cloth, motion = example.build("data/checkpoints/2026-12-05.pt", warp_contacts=True)
try:
    for step in range(1, 61):
        motion.set_target(example.body_at(step * example.dt))
        scene.step(update_visualizer=False)
    positions = cloth.get_particles_pos()
    scene.reset()
finally:
    scene.destroy()
    gs.destroy()
```

For a garment that stretches excessively, try `--warp-contacts --predictor-stretch 1.5` or set `solver.predictor_stretch: 1.5` in the recorded plan with `warp_contacts=True`. The ratio must be finite and greater than one. Omitting it preserves the original NeDO initial guess.

The optional predictor uses one Jacobi sweep on the previous positions. For each edge longer than the specified multiple of its rest length, the endpoints share the excess in proportion to their inverse masses. Each vertex averages these corrections over its overstretched edges. This changes only the starting guess before contact projection. Inertia, material coefficients and the learned iteration count stay fixed. With a finite number of iterations the resulting trajectory can change and individual edges can still exceed the trigger ratio. Compare several repeats with and without the option using the [garment graph validation instructions](nedo-garment-graph.md).

For prescribed body motion, the CUDA graph also damps separating motion along edges already longer than twice their rest length at the start of a step. On the last optimizer iteration, the solver targets a closing speed equal to the excess length divided by 0.1 seconds, capped at full recovery in one step. It preserves faster recovery. The endpoints share the axial correction according to their inverse masses. Each vertex averages its corrections. If the proposed position is inside a body contact plane, the solver moves it back to the plane before collision projection. This applies with either predictor setting and does not impose a hard stretch limit. Coupled deformable bodies keep their original update.

For headless recording, the CLI stages the animation and batches error checks at save and diagnostic boundaries. It calls the same solver substep and restores the original vertex order on export. The flag enables Morton ordering for simulation. An overflow invalidates the run. Raise the relevant buffer reservation and restart from frame zero.

```bash
for scene in two-layers basketball; do
    uv run --extra nedo-warp python -m examples.recipes.nedo.standalone \
        --config "data/examples/configs/$scene.yaml" \
        --weights data/checkpoints/2026-12-05.pt \
        --output "outputs/$scene-warp" --backend cuda --warp-contacts
done
```

### Native options

- Leave the backend at Quadrants FP32 for reference comparisons. On CUDA and ROCm with zero-copy ndarray storage, `--network-backend triton` selects the fused network with TF32 products where supported. Use `--precision fp32` for IEEE products. The optional `--precision fp16` path uses half-precision matrix operands and hidden state, FP32 accumulation, folded normalization and an FP32 scale head. This matches the precision choices of the released fused network. Floating-point reductions and geometry can still cause drift. Mechanics and contact stay in Quadrants.
- `solver.cuda_graph` controls replay of the particle step kernels and network. When false, the kernels use ordinary launches.
- For coupled motion with graph replay, Quadrants can run the cloth and body proposals in parallel. With Triton, Quadrants prepares both networks' inputs in parallel, then a single PyTorch graph runs both networks. On CUDA, the networks run on separate streams that rejoin before Quadrants reads either result. On ROCm, they run sequentially on one stream to preserve input ordering without synchronizing with the host. Both paths apply joint DAT limits and commit the two clipped updates to optimizer history in the same projection graph. Predictor projections leave history untouched. Eager execution and runtimes without parallel graph support run the networks sequentially.
- When both contact sets use counting with symmetric force accumulation and the runtime supports parallel graph loops, each search runs in the same branch as its force calculation. Reusing a contact list skips the search but still recomputes the forces at the current positions. Garment constraints run after both branches finish.
- The plan selects `solver.initialization` from `inertial`, `gravity` and `adaptive`. With `solver.dat: false`, self-contact forces can still run, but updates have no displacement bound. Joint body projection requires DAT.
- With DAT, clipping a displacement to the query budget triggers a refresh even when rounding places the endpoint just inside the boundary. Hitting only a separation plane ends the predictor. The continuous unpinned runner can reuse valid queries across steps, including for co-simulated surfaces. The two meshes share a motion budget and refresh together. With Quadrants graph loops, coupled prediction runs up to `init_substeps` passes and exits when the query budget allows. The last pass leaves any pending refresh for the first learned iteration. By default each learned iteration packs the two meshes and runs both masked searches in one graph. GPUs with conditional graph support evaluate the loop on the device. Other runtimes may check the counter on the host. Eager execution and runtimes without graph loops check the predictor refresh flag in Python. Both pair sets lower a shared array of displacement limits before either mesh moves. Direct scene stepping always starts a fresh query. Moving attachments on prescribed bodies default to fresh queries. Use `--fresh-contacts` or `--reuse-contacts` to override the policy. Check `continuous_contacts` in the result for the effective behavior.
- `solver.collision_backend` selects `grid` or `counting`. The CLI accepts `--collision-backend`. Older plans without a setting keep the grid layout. Explicit vertex or edge row limits always select grid.
- Ordinary counting uses two passes over the spatial hash. The first counts contacts and reserves a span per vertex or edge in an environment-wide pool. The second fills those spans. Ordinary gathers use sorted lists. Coupled standalone scenes with symmetric filters and no rest exclusion store one copy of each edge pair and atomically add the four force contributions. This skips the reverse index and can change the last bits across runs. These scenes write pairs during counting. If a row exceeds its storage budget, the solver repeats the search for that table using pooled storage. Vertex-triangle and edge-edge tables make that decision independently in each environment. For meshes with large primitives, a second grid level prevents large floor triangles from widening every search. Both levels use the same pool. DAT rejects pairs with disjoint motion-expanded bounds before computing separation planes. The coupled scatter path rebuilds edge and triangle bounds once per projection, even when it reuses the contact list. Each edge and each triangle requires 32 bytes of scratch storage per environment. In the standard coupled counting configuration, removing the reverse index frees enough storage to double the default vertex–triangle row size. Compact mode keeps its smaller rows. Row sizes set the average storage budget. A dense row can use space left by sparse rows. The bounds use full precision. Pool exhaustion raises a solver error.
- Grid stores pairs in fixed rows. `grid_row_reserve` sets minimum row lengths and `graph_pair_reserve` sets minimum aggregate slot counts, rounded up per row. Explicit `vt_buffer_size` and `ee_buffer_size` take precedence. The two entries correspond to vertex-triangle and edge-edge contacts. If a continuous rollout overflows, the runner retries once with fresh queries. This can change the trajectory. An overflow of an explicit limit is an error. Passing `reuse_contacts=True` directly to `rollout` prevents the fresh-query retry. Check `contact_retries`, `reuse_contacts`, and `contact_rows` in the result for the effective settings.

## Diagnostics and recovery

Each `check_stride` and the final step produce a JSON line with elapsed time, edge stretch ratios and energy terms. Contact scenes also report candidate counts, dropped pairs at the last query and, when a body is present, penetration depth in millimetres. Coupled scenes report body target errors, maximum relative edge stretch and joint detection counts. Pair energy excludes the prescribed plane potential in these scenes. These diagnostics sample the accepted simulation mesh before skinning. They require host reads and affect elapsed time. They are estimates from Eden's contact geometry and force model.

If advancement or measurement raises after a frame was recorded, the runner exports the recorded prefix, marks the result `failed`, records the error and re-raises it. Check `status` and compare `steps` with `requested_steps` before using an archive. This recovery handles Python exceptions and keyboard interrupts. A process kill or device crash can leave only the flushed metrics. Partial archives are for inspection and do not contain the optimizer state for resuming.

## Deformable bodies

Basketball, Breakdancing and Kick in `7fdfb8c` use a deformable collision surface. The full display mesh follows the recording at vertices excluded from collision. The active vertices use a second optimizer with the cloth checkpoint, their own graph and independent history. Both meshes use the same contact snapshot and displacement budget. Attachments sample the accepted body. Only the accepted displacements enter the optimizer histories.

Use `--no-deformable-body` to disable co-simulation or `--deformable-body` to enable it on a recorded mesh with cloth self-contact and DAT. The plan accepts the following defaults.

```yaml
deformable_body:
  target_stiffness: 100.0
  membrane_stiffness: 800.0
  regularization: membrane
  query_radius_scale: 1.2
  init_substeps: 8
  refresh_interval: null
  self_contact: false
  distance_bins: false
  iteration_graph: false
```

When cloth edges precede body edges and body self-contact is disabled, the counting backend with symmetric scatter builds the joint edge grid from body edges alone. Cloth edges query that grid. Each cross-surface edge pair is stored once in its cloth row. Interleaved edges retain the full edge search. The joint grid also tags triangles by surface so each vertex queries only the opposite surface, regardless of edge order. Enabling body self-contact restores the full joint search. The separate cloth self-contact pass is unchanged.

The last two switches are experimental and independent. Use them with the counting backend and symmetric scatter contacts.

- `distance_bins` groups each contact row into 16 bins at refresh using a conservative lower bound on box separation. Force evaluation visits a prefix based on the contact band and measured drift. DAT also accounts for the proposed motion. Each row uses the measured drift and motion of its vertex or edge endpoints plus the global maxima for potential partners. This keeps a fast-moving region from expanding both sides of every row's search. Larger motions can bring the entire row back into use without another query. Each table stores 16 extra 32-bit counts per vertex and edge per environment. GPU rows over 512 partners always use the full row. Both meshes need a query radius of at least 16 µm and at most 2²⁷ edges and 2²⁷ faces each.
- `iteration_graph` uses the Quadrants network and requires graph replay. One outer loop handles search and one inner loop repeats force evaluation, constraints, optimizer proposals and joint DAT until the snapshot expires or the iteration budget runs out. The predictor and step finalization remain separate. Quadrants 1.5 runs the loop control on the host below SM 9.0, which can reduce throughput. This mode uses strict arithmetic across the graph. Compare trajectories as well as throughput before using it for a new scene.

`--body-regularization` accepts `membrane`, `laplacian` or `none`. The membrane uses each target triangle as its rest shape. The Laplacian penalizes differences of neighboring offsets from the recording. Both use `--body-membrane-stiffness`. Target springs use `--body-target-stiffness`. The joint query radius is the cloth query radius times `--body-query-radius-scale`. Set `refresh_interval` to force additional queries and `self_contact` to include body-body pairs. Earlier plans with only `body_motion` keep the prescribed joint projection.

## Scope and tests

- Ballet, Jump, Two Layers, Basketball, Breakdancing, Rumba and Kick use interpolated vertex trajectories. The solver refits a hierarchy per body component. It derives tangential motion from the closest point's barycentric coordinates. Rumba and Kick have finite-stiffness seams. Kick also limits cloth and body movement together. Franka replays recorded geometry including the hold.
- Sphere uses five rotated grids, an animated sphere and a static ground mesh. Twist prescribes its end rows before each step.
- The beams carry alternating tet properties. Both teapots use distinct starting and rest positions. Squishy Ball uses a fixed Genesis box. Standalone solid self-contact tests boundary vertices and edges, excluding internal particles.

Contact geometry near open boundaries and floating-point reduction order can change long trajectories. Successful export alone does not establish numerical equivalence.

Run `uv run pytest tests/engine/solvers/nedo/test_standalone.py` for synthetic tests. Set `NEDO_STANDALONE_ROOT` to the absolute standalone checkout path and optionally `NEDO_EXAMPLES` to the asset root to enable one-step integration tests for all 15 plans. These use the released December 8 checkpoint. They check simulation and the exported mesh arrays. They do not establish full-trajectory parity.

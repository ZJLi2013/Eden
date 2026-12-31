# Recorded garment graph

Quadrants is the default solver. With `warp_contacts=True`, prescribed and deformable bodies share the same Quadrants contact gradients and DAT projector. Quadrants builds the topology filters and the two-tier grid in `garment/grid.py`. The CUDA broad phase in `garment/grid.cu` writes candidate pairs. The Quadrants narrow phase in `garment/grid.py` uses the same closest-point routines as contact gradients and disables fast math to preserve decisions near the distance cutoff. Quadrants checks capacities when publishing each contact snapshot. CUDA conditional nodes control contact refreshes and predictor loops during replay.

## Reproduce on CUDA

The `nedo-warp` extra installs NVIDIA’s CUDA Python bindings and NVRTC. The extra, `--warp-contacts` and `warp_contacts=True` keep their original names for compatibility. Neither solver requires Warp.

Use one visible GPU, the released recorded sequence directories, the two configs and the December 5 checkpoint. The current compatibility layer targets Genesis 1.7.0 and Quadrants 1.6.0 with CUDA 13 and Linux CUDA PyTorch. On Linux the compatibility layer compiles a small driver adapter on first use in each process. Install a C++17 compiler (g++ or clang++), CUDA 13 headers and a compatible NVIDIA driver with libcuda.so.1. The adapter looks for the headers in the NVIDIA runtime wheel, then under CUDA_HOME (default /usr/local/cuda) or /usr/include.

```bash
V=tests/engine/solvers/nedo
uv run --extra nedo-warp pytest -q "$V/test_warp_dat.py" "$V/validation/test_qd_clip.py"
for name in two-layers basketball; do
    args=(--config "data/examples/configs/$name.yaml" --weights data/checkpoints/2026-12-05.pt)
    uv run --extra nedo-warp python -m tests.engine.solvers.nedo.validation.check_warp_scene "${args[@]}"
    uv run --extra nedo-warp python -m examples.recipes.nedo.standalone "${args[@]}" \
        --backend cuda --warp-contacts --predictor-stretch 1.5 --steps 1200 --output "$OUT/$name"
done
```

Use a distinct OUT for each trial. Run the same command at `e390b06` to compare against the CUDA narrow phase. Compare completed rollouts with identical plans and topology. Report throughput from step 120 to the final step, median over three runs per scene per revision. Compare RMS over time and vertices for each garment and the body against both versions’ repeat variation. Check edge stretch against rest length at every saved pose.

For a comparison against original NeDO, run its `infer.py` at `7fdfb8c` with the same config and weights. With `REF` pointing to the corresponding output root and `SEQUENCES` to the recorded assets, run

```bash
for name in two-layers basketball; do
    uv run python -m tests.engine.solvers.nedo.validation.compare_standalone \
        "$OUT/$name/rollout.npz" "$REF/$name/rollout.npz" \
        --garment "$SEQUENCES/$name/garment.npz"
done
```

The first frame is already draped. Use the rest geometry in `garment.npz` as the denominator. The comparison identifies the worst edge by original vertex IDs and counts saved frames with any edge over four times rest length. This is a diagnostic threshold. The solver does not clamp output positions. Compare repeat pairs within each implementation as well as across implementations.

## Ownership and lifetime

- Quadrants handles prediction, velocity finalization, body animation, spring initialization, joint update, cloth and joint acceptance, body rest state, attachment targets, vertex/elasticity/stitch/contact gradients, packed primitive bounds, DAT pair compaction, contact clipping, truncation application, body BVH refit and closest-plane queries, diagnostic energy evaluation, snapshot, bucket scatter, and graph control counters. Both finish paths share one kernel.
- NVRTC specializes the broad phase for vertex–triangle and edge–edge contacts once per device and grid width. It also compiles the kernel that calls `cudaGraphSetConditional`. The graph retains its CUDA module and uses separate capture streams for the predictor loop and its nested refresh. The network uses Triton.
- Clipping updates the int32 view of nonnegative float32 fractions. Their bit patterns preserve order in [0, 1]. The implementation canonicalizes zero. This optimization does not generalize to arbitrary signed floats.
- A graph owns its tensor views and packed device arguments. Tensor contents may change. Moving a buffer or changing a scalar requires a new graph. Captured launches are forward-only. Avoid concurrent graph construction on the same Quadrants runtime.
- Keep the private ABI checks, launch-context retention and temporary compilation in `garment/compat.py` and `garment/compat.cpp`. They address Quadrants [#1271](https://github.com/Genesis-Embodied-AI/quadrants/issues/1271) and [#1272](https://github.com/Genesis-Embodied-AI/quadrants/issues/1272). Replace the adapter when the runtime provides allocation-free conditional capture with graph-owned arguments. Use the default solver on unsupported systems.

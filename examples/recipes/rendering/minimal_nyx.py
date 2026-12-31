"""Minimal Nyx camera sensor example (using primitives, no Eden RL stack).

---
tier: recipe
capabilities: [render.nyx, sensor.camera]
hardware: gpu
optional_deps: [nyx]
run: uv run python examples/recipes/rendering/minimal_nyx.py
---

Counterpart to ``minimal_apollo.py`` from the legacy apollo examples.
Renders a single sphere with the Nyx path tracer and writes ``nyx_output.png``.

Usage:
    uv run python examples/recipes/rendering/minimal_nyx.py
"""

import sys

import matplotlib.pyplot as plt

import eden as en
from eden.utils.nyx_smoke import STAGE_PREFIX, verify_moving_frames


def _mark(stage: str) -> None:
    print(f"{STAGE_PREFIX}{stage}", file=sys.stderr, flush=True)


def main():
    smoke = en.is_smoke()
    res = (320, 240) if smoke else (640, 480)
    spp = 4 if smoke else 16

    _mark("init")
    import genesis as gs

    gs.init(seed=0, precision="32", backend=gs.gpu, logging_level="warning")

    # Nyx auto-registers ``startup``/``shutdown`` with Genesis on import via
    # ``gs.register_external_module(...)`` inside ``nyx_camera_options``, so we
    # only need to import the options class -- no manual startup/shutdown calls.
    from genesis.utils.misc import tensor_to_array
    from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions

    scene = gs.Scene(
        renderer=gs.renderers.Rasterizer(),
        show_viewer=False,
    )

    sphere = scene.add_entity(
        gs.morphs.Sphere(
            pos=(0.0, 0.0, 0.0),
            radius=1.0,
        ),
        surface=gs.surfaces.Rough(
            color=(0.9, 0.3, 0.6),
        ),
    )

    cam = scene.add_sensor(
        NyxCameraOptions(
            res=res,
            pos=(5.0, 5.0, 3.0),
            lookat=(0.0, 0.0, 0.0),
            up=(0.0, 0.0, 1.0),
            fov=60.0,
            spp=spp,
            denoise=True,
            # Nyx requires at least one light or env map to illuminate the scene.
            lights=[
                {
                    "type": "point",
                    "pos": (5.0, 5.0, 5.0),
                    "color": (1.0, 1.0, 1.0),
                    "intensity": 50.0,
                },
            ],
        )
    )

    try:
        _mark("build")
        scene.build(n_envs=1)

        _mark("frame_0")
        scene.step()
        rgb0 = tensor_to_array(cam.read().rgb[0])
        print(f"Frame 0 RGB shape: {rgb0.shape}")

        _mark("displace")
        sphere.set_pos((1.0, 0.0, 0.0))
        scene.step()

        _mark("frame_1")
        rgb1 = tensor_to_array(cam.read().rgb[0])

        _mark("verify")
        metrics = verify_moving_frames(rgb0, rgb1, expected_res=res)
        print(f"Verified moving Nyx frames: {metrics}")

        if not smoke:
            plt.imsave("nyx_output.png", rgb0)
            plt.imsave("nyx_output_moved.png", rgb1)
            print("Saved nyx_output.png and nyx_output_moved.png")
    finally:
        _mark("shutdown")
        scene.destroy()


if __name__ == "__main__":
    main()

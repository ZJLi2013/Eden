"""``eden.envs.draw_debug_mixin``: parity with ``gs.Scene.draw_debug_*`` and real marker creation."""

from __future__ import annotations

import genesis as gs
import numpy as np
import pytest
from genesis.engine.render_context import Arrows, CircularArrows, Lines, Points, StaticMeshBatch
from genesis.options.sensors import RasterizerCameraOptions

from eden.envs.draw_debug_mixin import DrawDebugMixin
from eden.options import BoxOptions, CameraOptions, CamerasOptions, EnvOptions, PlaneOptions, SceneOptions
from eden.utils.configs import EdenConfig
from tests.support.envs import build_env


def test_draw_debug_mixin_exposes_every_genesis_scene_debug_draw_method():
    """Every ``draw_debug_*`` and ``clear_debug_*`` on ``gs.Scene`` must be reachable through ``DrawDebugMixin``."""
    genesis_methods = {
        name for name in dir(gs.Scene) if name.startswith(("draw_debug_", "clear_debug_")) and not name.startswith("_")
    }
    mixin_methods = {name for name in dir(DrawDebugMixin) if name.startswith(("draw_debug_", "clear_debug_"))}
    assert genesis_methods <= mixin_methods, f"Missing on DrawDebugMixin: {sorted(genesis_methods - mixin_methods)}"


def test_draw_debug_mixin_creates_and_clears_markers_including_circular_arrows():
    """Exercise the debug-draw helpers on a built env, including Genesis 1.5.1's ``draw_debug_circular_arrow``."""
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1),
            scene_options=SceneOptions(
                floor=PlaneOptions(),
                box=BoxOptions(size=(0.1, 0.1, 0.1), default_root_pos=(0.0, 0.0, 0.5)),
            ),
            cameras_options=CamerasOptions(
                cam=CameraOptions(cam_resolution=(32, 24), debug=True),
                sensor_cam=CameraOptions(cam_resolution=(32, 24), sensor_options=RasterizerCameraOptions()),
            ),
        )
    )
    try:
        circular = env.draw_debug_circular_arrow(
            pos=(0.0, 0.0, 0.5),
            vec=(0.0, 0.0, 0.15),
            radius=0.01,
            color=(1.0, 0.8, 0.0, 0.8),
        )
        assert isinstance(circular, CircularArrows)
        assert env.draw_debug_circular_arrow(pos=(0.0, 0.0, 0.5), vec=(0.0, 0.0, 0.0)) is None

        arrow = env.draw_debug_arrow(pos=(0.0, 0.0, 0.5), vec=(0.0, 0.0, 0.2))
        assert isinstance(arrow, Arrows)

        line = env.draw_debug_line(start=(0.0, 0.0, 0.0), end=(0.0, 0.0, 1.0))
        assert isinstance(line, Lines)

        frame = env.draw_debug_frame(np.eye(4), color=(0.2, 0.8, 0.2, 1.0))
        frames = env.draw_debug_frames(np.stack([np.eye(4), np.eye(4)]), color=(0.2, 0.2, 0.8, 1.0))
        assert isinstance(frame, StaticMeshBatch) and isinstance(frames, StaticMeshBatch)

        frustum = env.draw_debug_frustum(env.cameras["cam"])
        assert isinstance(frustum, StaticMeshBatch)
        with pytest.raises(ValueError, match="requires a legacy `scene.add_camera\\(\\)` camera"):
            env.draw_debug_frustum(env.cameras["sensor_cam"])

        traj = env.draw_debug_trajectory(np.array([[0.0, 0.0, 0.1], [0.2, 0.0, 0.2], [0.4, 0.1, 0.3]]))
        assert isinstance(traj, StaticMeshBatch)
        assert env.draw_debug_trajectory(np.array([[0.0, 0.0, 0.1]])) is None

        pts = env.draw_debug_points(np.array([[0.0, 0.0, 0.1], [0.1, 0.0, 0.2]]))
        assert isinstance(pts, Points)

        qposs = np.tile(np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (5, 1))
        path = env.draw_debug_path(qposs, env.entities["box"], density=1.0)
        assert isinstance(path, StaticMeshBatch)

        env.clear_debug_object(circular)
        env.clear_debug_objects()
    finally:
        env.destroy()

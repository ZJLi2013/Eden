"""Check that the RoboLab panorama leaves each task's physical floor in place."""

import pytest

from eden.tasks import TASK_REGISTRY
from eden.utils.configs import EdenConfig


@pytest.mark.parametrize(
    ("task", "floor_z"),
    [
        ("robolab_apple_and_yogurt_in_bowl", -0.697),
        ("robolab_bananas_out_of_bin", -0.65),
        ("robolab_block_stacking_order_agnostic", -0.697),
        ("robolab_canned_food_in_bin", -0.697),
    ],
)
def test_panorama_and_collision_plane(task, floor_z):
    scene = TASK_REGISTRY.build(task).scene_options
    sphere = scene.env_sphere
    assert sphere.is_fixed_base and sphere.visualization and not sphere.collision
    assert sphere.dataset == "eden_robolab"
    assert sphere.file == "backgrounds/home_office/sphere_latlong.obj"
    floor = scene.GroundPlane
    assert floor.collision and not floor.visualization
    assert floor.default_root_pos[2] == pytest.approx(floor_z)


@pytest.mark.parametrize(
    ("task", "finish"),
    [
        ("robolab_apple_and_yogurt_in_bowl", "oak"),
        ("robolab_bananas_out_of_bin", "black_matte"),
        ("robolab_block_stacking_order_agnostic", "oak"),
        ("robolab_canned_food_in_bin", "black_matte"),
    ],
)
def test_scene_materials_and_lighting_survive_config_reload(task, finish, tmp_path):
    cfg = TASK_REGISTRY.build(task)
    path = str(tmp_path / "scene.json")
    cfg.save_as_json(path)
    restored = EdenConfig.load_from_file(path)
    scene = restored.scene_options
    assert scene.table.file == f"fixtures/table_{finish}_visual/table.urdf"
    assert not scene.table.is_fixed_base
    if task == "robolab_apple_and_yogurt_in_bowl":
        assert max(scene.plasticpail_a02.color) < 0.1
    assert restored.env_options.ambient_light == pytest.approx(cfg.env_options.ambient_light)
    (light,) = restored.env_options.rasterizer_lights
    assert light.type == "point"
    assert light.pos == pytest.approx((0.0, -0.6, 0.7))

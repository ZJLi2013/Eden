"""Check that the RoboLab panorama leaves each task's physical floor in place."""

import pytest

from eden.tasks import TASK_REGISTRY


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
    assert sphere.file == "backgrounds/home_office/sphere.obj"
    floor = scene.GroundPlane
    assert floor.collision and not floor.visualization
    assert floor.default_root_pos[2] == pytest.approx(floor_z)

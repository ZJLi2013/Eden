import numpy as np
import pytest

from tests.engine.solvers.nedo.validation.compare_standalone import compare


def test_standalone_comparison(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    points = np.vstack((np.eye(3), np.zeros(3)))
    shared = {"saved_steps": [0, 2], "times": [0, 0.01], "body_positions": np.empty((2, 0, 3))}
    np.savez(a, **shared, positions=[points, points])
    np.savez(b, **shared, positions=[points, points + [0.003, 0.004, 0]])
    result = compare(a, b)
    assert "body_positions" not in result
    assert result["positions"]["final_rms_mm"] == pytest.approx(5)
    assert result["positions"]["final_aligned_rms_mm"] < 1e-9
    assert result["positions"]["peak_step"] == 2
    np.savez(b, **shared, positions=[points, -points])
    assert compare(a, b)["positions"]["final_aligned_rms_mm"] > 1
    np.savez(b, **shared, positions=[points, points * np.nan])
    with pytest.raises(ValueError, match="Non-finite"):
        compare(a, b)
    np.savez(b, **(shared | {"times": [0, 0.02]}), positions=[points, points])
    with pytest.raises(ValueError, match="times"):
        compare(a, b)
    shared["saved_steps"] = [0, 3]
    np.savez(b, **shared, positions=[points, points])
    with pytest.raises(ValueError, match="steps"):
        compare(a, b)


def test_small_garment_error_is_reported_separately(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    points = np.zeros((2, 6, 3))
    common = {
        "saved_steps": [0, 10],
        "times": [0.0, 0.1],
        "body_positions": np.empty((2, 0, 3)),
        "component_id": [3, 3, 3, 7, 7, 7],
    }
    np.savez(a, positions=points, **common)
    points[1, 3:, 0] = 0.002
    np.savez(b, positions=points, **common)
    result = compare(a, b)["components"]
    assert result["3"]["peak_rms_mm"] == 0
    assert result["7"]["peak_rms_mm"] == pytest.approx(2)
    assert result["7"]["trajectory_rms_mm"] == pytest.approx(np.sqrt(2))
    np.savez(b, positions=points, **(common | {"component_id": [0] * 6}))
    with pytest.raises(ValueError, match="component_id"):
        compare(a, b)


def test_stretch_uses_rest_mesh_and_all_saved_frames(tmp_path):
    a, b, mesh = (tmp_path / name for name in ("a.npz", "b.npz", "garment.npz"))
    rest = np.eye(3)
    faces = [[2, 0, 1]]
    np.savez(mesh, rest=rest, triangles=faces)
    shared = {"saved_steps": [0, 10, 20], "times": [0, 0.1, 0.2], "body_positions": np.empty((3, 0, 3)), "faces": faces}
    initial = rest * 2
    spike = initial.copy()
    spike[2] = initial[0] + 5 * (rest[2] - rest[0])
    np.savez(a, positions=[initial, spike, initial], **shared)
    np.savez(b, positions=[initial, rest * 4, initial], **shared)
    stretch = compare(a, b, garment=mesh)["stretch"]
    assert stretch["candidate"] == {"peak_ratio": 5, "peak_step": 10, "peak_edge": [0, 2], "frames_over_4x": 1}
    assert stretch["reference"]["frames_over_4x"] == 0
    np.savez(mesh, rest=rest, triangles=[[0, 1, 2]])
    with pytest.raises(ValueError, match="triangles differ"):
        compare(a, b, garment=mesh)

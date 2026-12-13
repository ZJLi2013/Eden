"""Tests of the NeDO planar truncation (``eden.engine.solvers.nedo.collision.truncation``).

Oracles: the formulas of spec 1.6 on a scene built here, where one plane and its placement are known in closed form;
PR 8's recorded truncations (``truncation_ts``, displacements and positions of every truncation of the detail steps of
``recordings/<scene>/cpu-fp32-run0.pt``); the port itself (reruns, one environment against a batch).

The launches run with quadrants' fast_math off (``without_fast_math``) whatever Genesis set, so ``t`` matches the
recordings to an ulp in every mode.
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from eden.engine.solvers.nedo import morphs
from eden.engine.solvers.nedo.collision.self_contact import SelfContact, SelfContactTopology, _array, vec3
from eden.engine.solvers.nedo.collision.truncation import Truncation, max_displacement
from eden.engine.solvers.nedo.model import build_model

PROGRESS = Path(os.environ.get("NEDO_PROGRESS", "<NEDO_PROGRESS unset>"))
RECORDINGS = Path(os.environ.get("NEDO_RUN_RECORDINGS", PROGRESS / "recordings"))
BUILDER = Path(os.environ.get("NEDO_BUILDER_RECORDINGS", PROGRESS / "recordings" / "builder"))
RECORDED = (("two_layer", "step030", 20), ("cloth_sphere", "step077", 10))
GAMMA = 0.85


def _positions(*envs: np.ndarray):
    return _array(vec3, (len(envs[0]), len(envs)), np.stack([np.asarray(e, np.float32) for e in envs], axis=1))


def _set(array, *envs: np.ndarray) -> None:
    array.from_numpy(np.ascontiguousarray(np.stack([np.asarray(e, np.float32) for e in envs], axis=1)))


def _small_above_big(height: float):
    """A triangle at z = 0 and a 2 mm triangle ``height`` above its interior: three vertex-triangle pairs."""
    big = morphs.cloth_mesh(
        vertices=np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]], np.float32),
        faces=np.array([[0, 1, 2]]),
        density=1.0,
        label="big",
    )
    small = morphs.cloth_mesh(
        vertices=np.array([[0.05, 0.05, height], [0.052, 0.05, height], [0.05, 0.052, height]], np.float32),
        faces=np.array([[0, 1, 2]]),
        density=1.0,
        label="small",
    )
    return build_model([big, small])


def _scene(height: float, n_envs: int = 1):
    model = _small_above_big(height)
    contact = SelfContact(SelfContactTopology.from_model(model), n_envs, margin=0.005, gap=0.005)
    return model, contact, Truncation(model.particle_count, n_envs, contact, GAMMA)


def test_max_displacement_is_half_the_relaxed_query_radius():
    assert max_displacement(0.005, 0.005, 0.85, True) == float(np.float32(0.01 * 0.85 * 0.5))
    assert max_displacement(0.005, 0.005, 0.85, False) == math.inf


def test_approaching_vertex_stops_at_the_plane_near_the_static_triangle():
    """A vertex 3 mm above a static triangle moving 4 mm down: the plane takes the minimum 5 % of the gap from the
    triangle (the triangle does not approach), and the vertex keeps ``gamma`` of the share that reaches the plane less
    the half-band ``eps = 1e-6``.
    """
    h, delta = 0.003, 0.004
    model, contact, truncation = _scene(h)
    x = model.particle_q
    contact.detect(_positions(x))
    assert {tuple(p) for p in contact.pair_lists(0)["vt_pairs"].tolist()} == {(3, 0), (4, 0), (5, 0)}
    truncation.reset_reference(_positions(x))
    displacement = np.zeros_like(x)
    displacement[3:, 2] = -delta
    _set(truncation.state.displacement, displacement)
    out = _positions(x)
    truncation.truncate(out)
    ts = truncation.ts()[:, 0]
    s0 = h - 0.05 * h - 1.0e-6
    expected = GAMMA * s0 / delta
    # float32 rounding tilts the normal by about 1e-6, which the 20 cm triangle turns into 2e-7 m of gap
    np.testing.assert_allclose(ts[3:], expected, rtol=2e-4)
    assert np.all(ts[:3] == 1.0)
    np.testing.assert_allclose(out.to_numpy()[3:, 0, 2], h - ts[3:] * delta, rtol=1e-6)
    np.testing.assert_allclose(truncation.state.displacement.to_numpy()[3:, 0, 2], -ts[3:] * delta, rtol=1e-6)


def test_moving_apart_or_short_of_the_plane_keeps_the_whole_displacement():
    h = 0.003
    model, contact, truncation = _scene(h)
    x = model.particle_q
    contact.detect(_positions(x))
    for dz in (0.002, -0.001):  # up, and down by less than the 2.85 mm to the plane
        truncation.reset_reference(_positions(x))
        displacement = np.zeros_like(x)
        displacement[3:, 2] = dz
        _set(truncation.state.displacement, displacement)
        out = _positions(x)
        truncation.truncate(out)
        assert np.all(truncation.ts() == 1.0)
        np.testing.assert_array_equal(out.to_numpy()[:, 0], x + displacement)


def test_a_pair_without_a_strict_separator_is_skipped():
    """A vertex in the triangle's plane, inside it: no axis separates the two, so the pass leaves it free."""
    model, contact, truncation = _scene(0.0)
    x = model.particle_q
    contact.detect(_positions(x))
    assert len(contact.pair_lists(0)["vt_pairs"]) == 3
    truncation.reset_reference(_positions(x))
    displacement = np.zeros_like(x)
    displacement[3:, 2] = -0.001
    _set(truncation.state.displacement, displacement)
    truncation.truncate(_positions(x))
    assert np.all(truncation.ts() == 1.0)


def test_displacement_length_is_capped_with_self_contact_and_free_without():
    model, contact, truncation = _scene(0.003)
    x = model.particle_q
    contact.detect(_positions(x))
    displacement = np.zeros_like(x)
    displacement[1] = [0.03, -0.04, 0.0]  # a corner of the big triangle, 5 cm, moving away from every pair
    cap = max_displacement(0.005, 0.005, GAMMA, True)
    truncation.reset_reference(_positions(x))
    _set(truncation.state.displacement, displacement)
    out = _positions(x)
    truncation.truncate(out)
    np.testing.assert_allclose(truncation.state.displacement.to_numpy()[1, 0], [0.6 * cap, -0.8 * cap, 0.0], rtol=1e-6)
    free = Truncation(model.particle_count, 1, None, GAMMA)
    free.reset_reference(_positions(x))
    _set(free.state.displacement, displacement)
    out = _positions(x)
    free.truncate(out)
    assert np.all(free.ts() == 1.0)
    np.testing.assert_array_equal(out.to_numpy()[:, 0], x + displacement)


def test_reset_reference_takes_the_positions_and_clears_the_displacement():
    model, _, truncation = _scene(0.003)
    _set(truncation.state.displacement, np.ones_like(model.particle_q))
    truncation.reset_reference(_positions(model.particle_q))
    np.testing.assert_array_equal(truncation.state.ref_pos.to_numpy()[:, 0], model.particle_q)
    assert np.all(truncation.state.displacement.to_numpy() == 0.0)


def test_relaxation_outside_the_open_unit_interval_raises():
    with pytest.raises(ValueError, match="relaxation is 1.0"):
        Truncation(3, 1, None, 1.0)


def test_mismatched_self_contact_raises():
    _, contact, _ = _scene(0.003)
    with pytest.raises(ValueError, match="self-contact is of 6 particles in 1 environments; the truncation of 6 in 2"):
        Truncation(6, 2, contact, GAMMA)


# ----------------------------------------------------------------------------------------------------------------
# Recordings
# ----------------------------------------------------------------------------------------------------------------


def _recorded(scene: str):
    paths = [RECORDINGS / scene / "cpu-fp32-run0.pt", BUILDER / f"{scene}.npz"]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"needs the PR 8 recordings {missing} (tools/record_pr8.py, tools/export_builder.py)")
    run = torch.load(paths[0], weights_only=True)
    with np.load(paths[1], allow_pickle=False) as builder:
        topology = SelfContactTopology.build(builder["particle_q"], builder["tri_indices"], builder["edge_indices"])
    return run, topology


def _truncations(run: dict, step: str, iterations: int) -> list[str]:
    keys = [f"{step}/init/trunc/"] + [f"{step}/it{k:02d}/trunc/" for k in range(iterations)]
    return [key for key in keys if key + "truncation_ts" in run]


@pytest.mark.parametrize("scene, step, iterations", RECORDED)
def test_truncation_equals_the_recorded_one(scene, step, iterations):
    run, topology = _recorded(scene)
    contact = SelfContact(topology, 1, margin=0.005, gap=0.005)
    truncation = Truncation(topology.particle_count, 1, contact, GAMMA)
    contact.detect(_positions(run[f"{step}/detect/01_post_init/particle_q"].numpy()))
    keys = _truncations(run, step, iterations)
    assert len(keys) == iterations + 1
    for key in keys:
        _set(truncation.state.ref_pos, run[key + "pos_prev_collision_detection"].numpy())
        _set(truncation.state.displacement, run[key + "displacements_in"].numpy())
        out = _positions(run[key + "particle_q"].numpy() * 0.0)
        truncation.truncate(out)
        ts = truncation.ts()[:, 0]
        recorded = run[key + "truncation_ts"].numpy()
        np.testing.assert_array_equal(ts < 1.0, recorded < 1.0, err_msg=key)
        # ts in [0, 1]: its float bits order like the floats, so their difference counts ulps
        assert np.abs(ts.view(np.int32).astype(np.int64) - recorded.view(np.int32)).max() <= 1, key
        np.testing.assert_array_max_ulp(out.to_numpy()[:, 0], run[key + "particle_q"].numpy(), maxulp=1)
        np.testing.assert_allclose(
            truncation.state.displacement.to_numpy()[:, 0], run[key + "displacements_out"].numpy(), rtol=0.0, atol=1e-9
        )


@pytest.mark.parametrize("scene, step, iterations", RECORDED)
def test_repeatable_and_independent_of_the_batch(scene, step, iterations):
    run, topology = _recorded(scene)
    key = _truncations(run, step, iterations)[0]
    detected = run[f"{step}/detect/01_post_init/particle_q"].numpy()
    ref = run[key + "pos_prev_collision_detection"].numpy()
    displacement = run[key + "displacements_in"].numpy()
    # larger displacements than the run's, so that planes clip rows
    noise = np.random.default_rng(0).normal(scale=2.0e-3, size=displacement.shape).astype(np.float32)
    envs = [(detected, ref, displacement), (detected, ref, displacement * 3.0 + noise), (detected, ref, noise)]

    def evaluate(env_list):
        contact = SelfContact(topology, len(env_list), margin=0.005, gap=0.005)
        truncation = Truncation(topology.particle_count, len(env_list), contact, GAMMA)
        contact.detect(_positions(*[e[0] for e in env_list]))
        _set(truncation.state.ref_pos, *[e[1] for e in env_list])
        _set(truncation.state.displacement, *[e[2] for e in env_list])
        out = _positions(*[e[1] for e in env_list])
        truncation.truncate(out)
        return truncation.ts(), out.to_numpy()

    ts, pos = evaluate(envs)
    assert (ts[:, 1] < 1.0).sum() > 0, "the test needs a clipped row"
    ts_again, pos_again = evaluate(envs)
    assert np.array_equal(ts, ts_again) and np.array_equal(pos, pos_again)
    ts_alone, pos_alone = evaluate([envs[1]])
    assert np.array_equal(ts[:, 1], ts_alone[:, 0]) and np.array_equal(pos[:, 1], pos_alone[:, 0])

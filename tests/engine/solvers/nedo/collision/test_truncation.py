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
from tests.engine.solvers.nedo.reference_contact import (
    p4_prepare_pass,
    pair_lists,
    reset_reference,
    truncate,
    truncate_incremental,
    truncate_p4_pass,
    truncation_fractions,
)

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
    assert {tuple(p) for p in pair_lists(contact, 0)["vt_pairs"].tolist()} == {(3, 0), (4, 0), (5, 0)}
    reset_reference(truncation, _positions(x))
    displacement = np.zeros_like(x)
    displacement[3:, 2] = -delta
    _set(truncation.state.displacement, displacement)
    out = _positions(x)
    truncate(truncation, out)
    ts = truncation_fractions(truncation)[:, 0]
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
        reset_reference(truncation, _positions(x))
        displacement = np.zeros_like(x)
        displacement[3:, 2] = dz
        _set(truncation.state.displacement, displacement)
        out = _positions(x)
        truncate(truncation, out)
        assert np.all(truncation_fractions(truncation) == 1.0)
        np.testing.assert_array_equal(out.to_numpy()[:, 0], x + displacement)


def test_a_pair_without_a_strict_separator_is_skipped():
    """A vertex in the triangle's plane, inside it: no axis separates the two, so the pass leaves it free."""
    model, contact, truncation = _scene(0.0)
    x = model.particle_q
    contact.detect(_positions(x))
    assert len(pair_lists(contact, 0)["vt_pairs"]) == 3
    reset_reference(truncation, _positions(x))
    displacement = np.zeros_like(x)
    displacement[3:, 2] = -0.001
    _set(truncation.state.displacement, displacement)
    truncate(truncation, _positions(x))
    assert np.all(truncation_fractions(truncation) == 1.0)


def test_displacement_length_is_capped_with_self_contact_and_free_without():
    model, contact, truncation = _scene(0.003)
    x = model.particle_q
    contact.detect(_positions(x))
    displacement = np.zeros_like(x)
    displacement[1] = [0.03, -0.04, 0.0]  # a corner of the big triangle, 5 cm, moving away from every pair
    cap = max_displacement(0.005, 0.005, GAMMA, True)
    reset_reference(truncation, _positions(x))
    _set(truncation.state.displacement, displacement)
    out = _positions(x)
    truncate(truncation, out)
    np.testing.assert_allclose(truncation.state.displacement.to_numpy()[1, 0], [0.6 * cap, -0.8 * cap, 0.0], rtol=1e-6)
    free = Truncation(model.particle_count, 1, None, GAMMA)
    reset_reference(free, _positions(x))
    _set(free.state.displacement, displacement)
    out = _positions(x)
    truncate(free, out)
    assert np.all(truncation_fractions(free) == 1.0)
    np.testing.assert_array_equal(out.to_numpy()[:, 0], x + displacement)


def test_reset_reference_takes_the_positions_and_clears_the_displacement():
    model, _, truncation = _scene(0.003)
    _set(truncation.state.displacement, np.ones_like(model.particle_q))
    reset_reference(truncation, _positions(model.particle_q))
    np.testing.assert_array_equal(truncation.state.ref_pos.to_numpy()[:, 0], model.particle_q)
    assert np.all(truncation.state.displacement.to_numpy() == 0.0)


def test_relaxation_outside_the_open_unit_interval_raises():
    with pytest.raises(ValueError, match="relaxation is 1.0"):
        Truncation(3, 1, None, 1.0)


def test_mismatched_self_contact_raises():
    _, contact, _ = _scene(0.003)
    with pytest.raises(ValueError, match="self-contact is of 6 particles in 1 environments; the truncation of 6 in 2"):
        Truncation(6, 2, contact, GAMMA)


def test_incremental_truncation_lets_comoving_layers_advance_past_stale_reference():
    """Issue #1432 regression: two cloth triangles 1 mm apart moving together +1.5 mm/iter in +z. Stale-reference
    ``truncate()`` builds separating planes at the frozen ``ref_pos`` and traps the trailing triangle below 1 mm even
    after the leading triangle moves to 4 mm; ``truncate_incremental()`` builds planes at the current iterate so both
    layers advance together while still blocking any approaching intersection.
    """
    h, step_dz = 0.001, 0.0015
    model, contact, truncation = _scene(h)
    x = model.particle_q
    contact.detect(_positions(x))

    # Stale-reference truncate() traps the trailing triangle behind small's initial z = 1 mm
    reset_reference(truncation, _positions(x))
    pos_stale = _positions(x)
    disp = np.zeros_like(x)
    for _ in range(2):
        disp[:, 2] += step_dz
        _set(truncation.state.displacement, disp)
        truncate(truncation, pos_stale)
        disp = truncation.state.displacement.to_numpy()[:, 0]
    assert pos_stale.to_numpy()[:3, 0, 2].max() < h

    # Incremental truncate_incremental() clips iter 0 against small's initial z = h, then on iter 1 sees small has
    # moved to h + step_dz and lets big take the full step_dz well past h (while staying strictly separated)
    reset_reference(truncation, _positions(x))
    pos_inc = _positions(x)
    delta = np.zeros_like(x)
    delta[:, 2] = step_dz
    delta_arr = _positions(delta)
    for _ in range(2):
        origin = _positions(pos_inc.to_numpy()[:, 0])
        truncate_incremental(truncation, pos_inc, origin, delta_arr)
    after_comove = pos_inc.to_numpy()[:, 0]
    expected_big = GAMMA * (0.95 * h - 1.0e-6) + step_dz
    np.testing.assert_allclose(after_comove[:3, 2], expected_big, rtol=1e-3)
    np.testing.assert_allclose(after_comove[3:, 2], h + 2.0 * step_dz, rtol=1e-5)
    assert after_comove[:3, 2].min() > 2.0 * h

    # An approaching move on the next iteration is still strictly blocked before crossing the leading triangle
    approach = np.zeros_like(x)
    approach[:3, 2] = 0.002
    origin = _positions(after_comove)
    truncate_incremental(truncation, pos_inc, origin, _positions(approach))
    after_approach = pos_inc.to_numpy()[:, 0]
    assert after_approach[:3, 2].max() < after_approach[3:, 2].min()
    assert after_approach[:3, 2].max() > expected_big


def test_incremental_truncation_ray_clamps_to_conservative_ball():
    """When ``origin != ref_pos`` and ``origin + delta`` leaves ``B(ref_pos, max_displacement)``, incremental DAT
    clamps along the ray from ``origin`` so the iterate stays inside the detection ball and on the valid side of
    every separating plane.
    """
    model, contact, truncation = _scene(0.003)
    x = model.particle_q
    cap = truncation.max_displacement
    contact.detect(_positions(x))
    reset_reference(truncation, _positions(x))

    # Move corner 1 (far from the small triangle) off ref_pos, then apply a ray exiting the ball
    origin_np = x.copy()
    origin_np[1] += np.array([0.0, 0.0, 0.003], np.float32)
    delta_np = np.zeros_like(x)
    delta_np[1] = np.array([0.004, 0.0, 0.002], np.float32)
    out = _positions(origin_np)
    truncate_incremental(truncation, out, _positions(origin_np), _positions(delta_np))

    pos_after = out.to_numpy()[1, 0]
    disp_after = truncation.state.displacement.to_numpy()[1, 0]
    np.testing.assert_allclose(disp_after, pos_after - x[1], atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(disp_after), cap, rtol=1e-5)
    # Applied step is a positive fraction of delta (ray clamp, not radial projection from ref_pos)
    step = pos_after - origin_np[1]
    ratio = step / np.where(delta_np[1] != 0.0, delta_np[1], 1.0)
    assert 0.0 < ratio[0] < 1.0
    np.testing.assert_allclose(ratio[0], ratio[2], rtol=1e-5)


def test_p4_refresh_pass_is_masked_per_environment():
    """In a 2-env batch where env 0 exceeds ``max_displacement`` and env 1 does not, pass 0 flags only env 0, and
    masked refresh advances env 0 past the single-pass cap while leaving env 1 bit-for-bit untouched.
    """
    model, contact, truncation = _scene(0.003, n_envs=2)
    x = model.particle_q
    cap = truncation.max_displacement
    pos = _positions(x, x)
    contact.detect(pos)
    reset_reference(truncation, pos)

    d0 = np.zeros_like(x)
    d0[:, 0] = 0.010  # > 2 * cap, needs refresh
    d1 = np.zeros_like(x)
    d1[:, 0] = 0.001  # < cap, done in pass 0
    _set(truncation.state.displacement, d0, d1)
    _set(truncation.state.target, x + d0, x + d1)
    # Seed stale 1s in refresh_b to verify pass 0 clears it before flagging active envs
    truncation.state.refresh_b.fill(1)

    truncate_p4_pass(truncation, pos, truncation.state.refresh_b)
    np.testing.assert_array_equal(truncation.state.refresh_b.to_numpy(), [1, 0])
    env1_after_pass0 = pos.to_numpy()[:, 1].copy()
    np.testing.assert_allclose(pos.to_numpy()[:, 0, 0] - x[:, 0], cap, rtol=1e-5)
    np.testing.assert_allclose(env1_after_pass0[:, 0] - x[:, 0], 0.001, rtol=1e-5)

    # Masked refresh pass 1: only env 0 runs
    contact.detect(pos, active_envs=truncation.state.refresh_b)
    p4_prepare_pass(truncation, pos, truncation.state.refresh_b, truncation.state.refresh_a)
    truncate_p4_pass(truncation, pos, truncation.state.refresh_a, active_envs=truncation.state.refresh_b)
    np.testing.assert_array_equal(truncation.state.refresh_a.to_numpy(), [1, 0])
    np.testing.assert_allclose(pos.to_numpy()[:, 0, 0] - x[:, 0], 2.0 * cap, rtol=1e-5)
    np.testing.assert_array_equal(pos.to_numpy()[:, 1], env1_after_pass0)

    free = Truncation(model.particle_count, 2, None, GAMMA)
    with pytest.raises(ValueError, match="requires self_contact"):
        truncate_p4_pass(free, pos, free.state.refresh_b)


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
        truncate(truncation, out)
        ts = truncation_fractions(truncation)[:, 0]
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
        truncate(truncation, out)
        return truncation_fractions(truncation), out.to_numpy()

    ts, pos = evaluate(envs)
    assert (ts[:, 1] < 1.0).sum() > 0, "the test needs a clipped row"
    ts_again, pos_again = evaluate(envs)
    assert np.array_equal(ts, ts_again) and np.array_equal(pos, pos_again)
    ts_alone, pos_alone = evaluate([envs[1]])
    assert np.array_equal(ts[:, 1], ts_alone[:, 0]) and np.array_equal(pos[:, 1], pos_alone[:, 0])

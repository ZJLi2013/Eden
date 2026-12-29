"""Tests of the bound launch (``launch.NedoBoundLaunch``): a bound call gives the bits of quadrants' own launch on the
same arguments, call after call, after a rebind to a new array, after array contents change and under each fast-math
setting; it goes through quadrants while a tracker records the launches; it refuses what it cannot bind, and names the
quadrants version and the option when the internals are gone. A NeDO step through the stepper's bound launches gives
the bits of quadrants' own calls, through a pin and changes of the step duration, on the three recorded scenes.
"""

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch
from genesis.engine import state_change
from genesis.engine.state_change import untracked_launches
from genesis.utils.data import Config
from quadrants.lang import impl

import eden as en
from eden.engine.solvers.nedo.collision.self_contact import without_fast_math
from eden.engine.solvers.nedo.launch import NedoBoundLaunch, check_bound_launch_support, retain_contexts
from tests.engine.solvers.nedo.recorded_scenes import build_scene, nedo_step_untracked, step_arrays

if not torch.cuda.is_available():
    pytest.skip("bound launches are timed and used on CUDA, and torch sees no CUDA device", allow_module_level=True)

N = 1000


@pytest.fixture(scope="module", autouse=True)
def genesis_on_cuda():
    """Initialize Genesis on CUDA in single precision for this module, then leave it as the suite's session fixture
    (``tests/conftest.py``) left it.
    """
    gs.destroy()
    gs.init(backend=gs.cuda, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


class _Sizes(Config):
    n: int


@qd.kernel(graph=True)
def _two_loops(sizes: qd.template(), scale: qd.Tensor, flags: qd.Tensor, x: qd.Tensor, y: qd.Tensor):
    """Two loops with divisions and a square root, whose bits depend on fast math."""
    for i in range(sizes.n):
        if flags[i] != 0:
            x[i] = x[i] * scale[None] + qd.sqrt(qd.abs(x[i])) / (x[i] + qd.f32(3.0))
    for i in range(sizes.n):
        y[i] = y[i] + x[i] / scale[None]


@qd.kernel
def _returns(x: qd.Tensor) -> qd.f32:
    return x[0]


def _arrays(seed: int):
    """``(scale, flags, x, y)`` with seeded values."""
    rng = np.random.default_rng(seed)
    scale = qd.ndarray(qd.f32, shape=())
    scale.fill(0.75)
    flags = qd.ndarray(qd.i32, shape=(N,))
    flags.from_numpy((rng.random(N) < 0.7).astype(np.int32))
    x, y = qd.ndarray(qd.f32, shape=(N,)), qd.ndarray(qd.f32, shape=(N,))
    x.from_numpy(rng.uniform(-2.0, 2.0, N).astype(np.float32))
    y.from_numpy(rng.uniform(-2.0, 2.0, N).astype(np.float32))
    return scale, flags, x, y


def _same(a, b) -> None:
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u.to_numpy(), v.to_numpy())


def _bound_contexts(launches):
    return {id(ctx): ctx for launch in launches for _, ctx, _ in launch._contexts.values()}


def _replay_count(capture, contexts):
    """Count only driver launches using contexts retained before the step."""
    return sum(id(ctx) in contexts for _, ctx in capture.launched)


def _check_replay(bound):
    with retain_contexts() as capture, untracked_launches():
        bound()
        contexts = _bound_contexts([bound])
        capture.launched.clear()
        bound()
        assert _replay_count(capture, contexts) == 1


def test_calls_give_the_bits_of_quadrants_own_launch():
    sizes, plain, bound_arrays = _Sizes(n=N), _arrays(0), _arrays(0)
    bound = NedoBoundLaunch(_two_loops, sizes, *bound_arrays)
    with retain_contexts() as capture, untracked_launches():
        _two_loops(sizes, *plain)
        bound()
        _same(plain, bound_arrays)
        contexts = _bound_contexts([bound])
        capture.launched.clear()
        for _ in range(19):
            _two_loops(sizes, *plain)
            bound()
            _same(plain, bound_arrays)
    assert _replay_count(capture, contexts) == 19


def test_a_rebind_to_a_new_array_launches_on_it():
    sizes, plain, first = _Sizes(n=N), _arrays(1), _arrays(1)
    bound = NedoBoundLaunch(_two_loops, sizes, *first)
    with untracked_launches():
        for _ in range(3):
            bound()
            _two_loops(sizes, *plain)
        second_bound, second_plain = _arrays(2), _arrays(2)
        x_before = first[2].to_numpy()
        bound.rebind(sizes, first[0], first[1], second_bound[2], second_bound[3])
        for _ in range(3):
            bound()
            _two_loops(sizes, plain[0], plain[1], second_plain[2], second_plain[3])
    np.testing.assert_array_equal(first[2].to_numpy(), x_before)
    _same(second_plain[2:], second_bound[2:])


def test_new_array_contents_are_read():
    sizes, plain, bound_arrays = _Sizes(n=N), _arrays(3), _arrays(3)
    bound = NedoBoundLaunch(_two_loops, sizes, *bound_arrays)
    with untracked_launches():
        bound()
        _two_loops(sizes, *plain)
        for flags in (np.zeros(N, np.int32), np.ones(N, np.int32)):
            plain[1].from_numpy(flags)
            bound_arrays[1].from_numpy(flags)
            plain[0].fill(1.25)
            bound_arrays[0].fill(1.25)
            bound()
            _two_loops(sizes, *plain)
            _same(plain, bound_arrays)


def test_each_fast_math_setting_launches_what_quadrants_launches():
    """Calls under both settings, alternated, give quadrants' bits. (Quadrants 1.4.0 compiles a kernel once, with the
    setting of its first call, so both settings launch one kernel here; see ``launch.py``.)
    """
    sizes, plain, bound_arrays = _Sizes(n=N), _arrays(4), _arrays(4)
    bound = NedoBoundLaunch(_two_loops, sizes, *bound_arrays)
    fast_math = impl.current_cfg().fast_math
    with untracked_launches():
        for _ in range(2):
            bound()
            _two_loops(sizes, *plain)
            with without_fast_math():
                bound()
                _two_loops(sizes, *plain)
            _same(plain, bound_arrays)
    assert set(bound._contexts) == {fast_math, False}


class _Tape:
    """Another tape than Genesis' tracker, as an autograd recorder: it is told of every launch."""

    def __init__(self):
        self.launches = 0
        self.validation = False

    def insert(self, kernel, args):
        self.launches += 1


def test_a_recording_tape_gets_quadrants_own_call(monkeypatch):
    """Genesis' tracker recording, or another tape: the call goes through quadrants, which reports it to the tape."""
    bound = NedoBoundLaunch(_two_loops, _Sizes(n=N), *_arrays(5))
    runtime = impl.get_runtime()
    monkeypatch.setattr(runtime, "target_tape", state_change._LAUNCH_TRACKER)
    bound()
    assert not bound._contexts
    tape = _Tape()
    monkeypatch.setattr(runtime, "target_tape", tape)
    bound()
    assert tape.launches == 1 and not bound._contexts
    # Suspended, as inside a scene step: bound
    monkeypatch.setattr(runtime, "target_tape", state_change._LAUNCH_TRACKER)
    with untracked_launches(refresh=True):
        bound()
        bound()
    assert bound._contexts


def test_refuses_a_kernel_with_a_return_value():
    with pytest.raises(gs.GenesisException, match="returns a value or prints"):
        NedoBoundLaunch(_returns, _arrays(6)[2])


def test_missing_internals_name_the_quadrants_version_and_the_option(monkeypatch):
    check_bound_launch_support()
    monkeypatch.setattr(state_change, "_LAUNCH_TRACKER", object())
    with pytest.raises(gs.GenesisException) as error:
        check_bound_launch_support()
    message = str(error.value)
    assert qd.__version_str__ in message and "NedoOptions(bound_launches=False)" in message
    assert "_LAUNCH_TRACKER.is_suspended" in message


# ----------------------------------------------------------------------------------------------------------------
# The NeDO step through the stepper's launches
# ----------------------------------------------------------------------------------------------------------------


def _bound_launches(stepper) -> list[NedoBoundLaunch]:
    """The distinct bound launches the stepper made at build."""
    found = {}
    for value in vars(stepper).values():
        items = value.values() if isinstance(value, dict) else value if isinstance(value, tuple) else (value,)
        for launch in items:
            if isinstance(launch, NedoBoundLaunch):
                found[id(launch)] = launch
    return list(found.values())


def _launches_per_step(stepper) -> int:
    """The stepper's launches in one NeDO step but the step start, which stays quadrants' own call."""
    if stepper.self_contact is None:
        pre_iter = 1
    else:
        pre_iter = 1 + (1 if stepper._init_passes == 1 else stepper._init_passes + 1)
    return pre_iter + 3 * stepper._iterations + 1


@pytest.mark.parametrize("scene_name", ["cloth_hang", "cloth_sphere", "tet_drop"])
def test_a_step_through_the_bound_launches_gives_the_bits_of_quadrants_own_calls(scene_name):
    """One scene stepped with ``bound_launches`` on and one with it off, each step inside a suspended tracker as a
    scene step runs it (``nedo_step_untracked``), 24 steps: two particles pinned before step 7 (the flags and
    ``notify_flags_changed``), the step duration halved before step 12 and set to 1.5 times the start before step 18,
    written only into ``nedo_info.dt``. Every array a step writes has the same bits after every step, and from the
    second step on every launch but the step start takes the bound path.
    """
    bound = build_scene(scene_name, network_backend="triton", precision="tf32", bound_launches=True)
    plain = build_scene(scene_name, network_backend="triton", precision="tf32", bound_launches=False)
    launches = _bound_launches(bound.nedo_solver.stepper)
    assert launches and not _bound_launches(plain.nedo_solver.stepper)
    with retain_contexts() as capture:
        _compare_steps(bound, plain, launches, scene_name, capture)


def _compare_steps(bound, plain, launches, scene_name, capture):
    per_step = _launches_per_step(bound.nedo_solver.stepper)
    n_particles = bound.nedo_solver.nedo_state.particles.pos.shape[0]
    dt = float(bound.nedo_solver.nedo_info.dt.to_numpy())
    for step in range(24):
        if step == 6:
            for scene in (bound, plain):
                scene.nedo_solver.set_particles_pinned(True, particles_idx=[n_particles // 3, n_particles // 2])
        if step in (11, 17):
            for scene in (bound, plain):
                scene.nedo_solver.nedo_info.dt.fill(float(np.float32((0.5 if step == 11 else 1.5) * dt)))
        contexts = _bound_contexts(launches)
        capture.launched.clear()
        for scene in (bound, plain):
            nedo_step_untracked(scene)
        got, want = step_arrays(bound), step_arrays(plain)
        differ = [name for name in want if not np.array_equal(got[name], want[name], equal_nan=True)]
        assert not differ, f"step {step + 1} of {scene_name}: the bound launches differ in {differ}"
        if step > 0:
            taken = _replay_count(capture, contexts)
            assert taken == per_step, f"step {step + 1}: {taken} of {per_step} launches took the bound path"


def test_bound_launch_recovers_after_runtime_reinit():
    """After ``gs.destroy()`` + ``gs.init()`` (which replaces Quadrants' global runtime), a ``NedoBoundLaunch``
    re-captures against the new runtime instead of crashing on the destroyed runtime's ``_prog = None``.
    """
    sizes = _Sizes(n=N)
    args1 = (sizes, *_arrays(0))
    bound = NedoBoundLaunch(_two_loops, *args1)
    _check_replay(bound)

    gs.destroy()
    gs.init(backend=gs.cuda, precision="32", seed=0, logging_level="warning", theme="raw")
    args2 = (sizes, *_arrays(1))
    ref = (sizes, *_arrays(1))
    bound.rebind(*args2)
    _check_replay(bound)
    _two_loops(*ref)
    _two_loops(*ref)
    _same(args2[1:], ref[1:])

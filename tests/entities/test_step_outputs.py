"""``eden.entities.step_outputs``: a step output reads zero (no contact) in an env written since its last step."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

from eden.entities.step_outputs import StepOutputStaleness, last_step_read, uncached_contact_reads


def _envs(env, *ids: int) -> torch.Tensor:
    return torch.tensor(ids, device=env.device)


def _step_outputs(box) -> dict[str, torch.Tensor]:
    return {
        "net_contact_force": box.get_links_net_contact_force(),
        "dofs_force": box.get_dofs_force(),
        "dofs_control_force": box.get_dofs_control_force(),
        "links_acc": box.get_links_acc(),
        "links_acc_ang": box.get_links_acc_ang(),
    }


def test_a_reset_env_reads_zero_step_outputs_until_its_next_step_and_the_others_keep_theirs(resting_boxes):
    """Not the ended episode's last values: what the last step computed belongs to a configuration env 0 left."""
    env, box = resting_boxes, resting_boxes.entities["box"]
    box.set_pos(torch.tensor([[0.0, 0.0, 1.0]], device=env.device), envs_idx=_envs(env, 1))
    env.scene.step()  # env 1 falls, so its acceleration is gravity's; envs 0 and 2 rest on the plane
    before = _step_outputs(box)
    assert before["net_contact_force"][0].norm() > 0 and before["links_acc"][1, :, 2].item() < -9.0

    env.scene.reset(state=env.reset_state, envs_idx=_envs(env, 0))
    after = _step_outputs(box)
    for name, value in after.items():
        assert torch.count_nonzero(value[0]) == 0, name
        torch.testing.assert_close(value[1:], before[name][1:], msg=name)

    for _ in range(3):  # the reset env settles onto the plane again, as the fixture's steps did
        env.scene.step()
    assert box.get_links_net_contact_force()[0].norm() > 0


def test_the_rows_of_a_subset_of_envs_follow_their_envs(resting_boxes):
    env, box = resting_boxes, resting_boxes.entities["box"]
    env.scene.reset(state=env.reset_state, envs_idx=_envs(env, 1))
    full = box.get_dofs_force()
    torch.testing.assert_close(box.get_dofs_force(envs_idx=_envs(env, 2, 1)), full[[2, 1]])
    mask = torch.tensor([False, True, True], device=env.device)
    torch.testing.assert_close(box.get_dofs_force(envs_idx=mask), full[mask])
    assert torch.count_nonzero(box.get_dofs_force(envs_idx=_envs(env, 1))) == 0


def test_a_velocity_write_leaves_the_step_outputs_readable(resting_boxes):
    """A push keeps the configuration the outputs were computed at."""
    env, box = resting_boxes, resting_boxes.entities["box"]
    before = box.get_links_net_contact_force()
    box.set_dofs_vel(torch.full((1, 6), 0.1, device=env.device), envs_idx=_envs(env, 0))
    torch.testing.assert_close(box.get_links_net_contact_force(), before)


def test_a_pose_read_inside_last_step_read_follows_the_latest_write(resting_boxes):
    """Only the refusal of a step output is lifted: a link pose read in the block is refreshed from the write."""
    env, box = resting_boxes, resting_boxes.entities["box"]
    moved = torch.tensor([[0.3, -0.2, 1.0]], device=env.device)
    box.set_pos(moved, envs_idx=_envs(env, 1))
    with last_step_read():
        torch.testing.assert_close(box.get_pos()[1:2], moved)


def test_another_thread_reads_under_the_guard_while_one_is_inside_last_step_read(resting_boxes):
    """The interactive viewer's thread must not read a step output as it stands because the main thread does."""
    env, box = resting_boxes, resting_boxes.entities["box"]
    env.scene.reset(state=env.reset_state, envs_idx=_envs(env, 0))
    seen = {}

    def read_on_another_thread() -> None:
        seen["force"] = box.entity.get_links_net_contact_force()

    with last_step_read():
        assert box.entity.get_links_net_contact_force() is not None
        thread = threading.Thread(target=read_on_another_thread)
        thread.start()
        thread.join()
    assert "force" in seen and seen["force"] is None


def test_contacts_read_inside_last_step_read_are_not_served_to_guarded_reads(resting_boxes):
    """Genesis keeps the contacts a read computes until they change: not those of a configuration env 1 left."""
    env, box = resting_boxes, resting_boxes.entities["box"]
    box.set_pos(torch.tensor([[0.0, 0.0, 1.0]], device=env.device), envs_idx=_envs(env, 1))
    assert box.entity.get_contacts() is None
    seen = {}

    def read_on_another_thread() -> None:
        seen["contacts"] = box.entity.get_contacts()

    with last_step_read():
        assert box.entity.get_contacts() is not None
        thread = threading.Thread(target=read_on_another_thread)
        thread.start()
        thread.join()
    assert "contacts" in seen and seen["contacts"] is None
    assert box.entity.get_contacts() is None

    env.scene.step()
    assert box.entity.get_contacts() is not None


def test_genesis_cache_of_the_contacts_serves_and_keeps_nothing_inside_uncached_contact_reads(resting_boxes):
    """A CUDA graph capturing a contact read served from the cache would replay the contacts of the capture step."""
    env, box = resting_boxes, resting_boxes.entities["box"]
    caches = [cache for _, cache in env.rigid_solver.collider._contacts_caches]
    assert box.entity.get_contacts() is not None
    kept = [cache.get() for cache in caches]
    assert all(kept), "the read above keeps the contacts it computed"

    with uncached_contact_reads():
        assert [cache.get() for cache in caches] == [{}, {}]
        assert box.entity.get_contacts() is not None
        with last_step_read():  # how Eden's entities read them
            assert [cache.get() for cache in caches] == [{}, {}]
    assert [cache.get() for cache in caches] == kept

    # Pure-PyTorch padded gather and link net contact force inside uncached_contact_reads must match Genesis' kernels
    eager_padded = box.entity.get_contacts(is_padded=True)
    eager_net_force = box.entity.get_links_net_contact_force()
    with uncached_contact_reads():
        capture_padded = box.entity.get_contacts(is_padded=True)
        capture_net_force = box.entity.get_links_net_contact_force()
    assert set(eager_padded) == set(capture_padded)
    for key in eager_padded:
        torch.testing.assert_close(capture_padded[key], eager_padded[key], rtol=0.0, atol=0.0)
    torch.testing.assert_close(capture_net_force, eager_net_force, rtol=1e-6, atol=1e-6)

    box.set_pos(torch.tensor([[0.0, 0.0, 1.0]], device=env.device), envs_idx=_envs(env, 1))
    with uncached_contact_reads():  # the guard stays: stale contacts and net forces still read as None
        assert box.entity.get_contacts() is None
        assert box.entity.get_links_net_contact_force() is None


def test_last_step_read_restores_genesis_readers_even_when_the_block_raises():
    from genesis.engine import state_change
    from genesis.engine.solvers.rigid.collider import collider as rigid_collider

    readers = state_change._ARRAY_READERS
    cache_get = state_change.TrackedCache.get
    get_fields = rigid_collider.Collider._get_contacts_fields
    get_net_force = rigid_collider.Collider.get_links_net_contact_force
    with pytest.raises(ValueError, match="inside"), last_step_read(), uncached_contact_reads(), last_step_read():
        raise ValueError("inside")
    assert state_change._ARRAY_READERS is readers
    assert state_change.TrackedCache.get is cache_get
    assert rigid_collider.Collider._get_contacts_fields is get_fields
    assert rigid_collider.Collider.get_links_net_contact_force is get_net_force


def test_a_change_log_without_its_commit_count_is_refused_naming_it():
    solver = SimpleNamespace(changelog=SimpleNamespace(), n_envs=2)
    with pytest.raises(RuntimeError, match=r"no `_n_commits` count.*update StepOutputStaleness"):
        StepOutputStaleness(solver)


def test_get_contacts_with_envs_idx_selects_and_masks_stale_envs(resting_boxes):
    """Genesis 1.6.0 (#4089) supports per-env `get_contacts(envs_idx=...)`; stale envs in the subset report none."""
    env, box = resting_boxes, resting_boxes.entities["box"]
    env.reset(envs_idx=_envs(env, 1))
    subset = box.get_contacts(envs_idx=_envs(env, 1, 2), is_padded=True)
    assert subset["valid_mask"].shape[0] == 2
    assert not subset["valid_mask"][0].any()
    assert subset["valid_mask"][1].any()

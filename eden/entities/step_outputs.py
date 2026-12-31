"""Reads of what the last step computed (forces, accelerations, contacts) after a write of the state.

genesis-world 1.5 refuses such a read (the getter returns ``None``) after any write to the state or the model, in
every env, until the next step computes it anew: a reset of one env, or a pose an interval event writes, would leave
every env's outputs unreadable for the observations of that step (phase 19) and the actions of the next. Eden reads
them per env instead, under one rule: **an env whose configuration was written since it last stepped reads no output
of that step** (zero forces and accelerations, no contact) until its next step, and every other env reads what the
step left. An env just reset therefore starts its episode from zero, never from the last values of the episode that
ended. A write of the velocities alone (a push) or of the model (a weld, a randomized mass) leaves the outputs
readable: the configuration they were computed at still stands.

- :func:`last_step_read` lifts Genesis' refusal on the reading thread;
- :func:`uncached_contact_reads` keeps Genesis' cache of the contacts out of the reads of the reading thread, for
  the capture of a CUDA graph;
- :class:`StepOutputStaleness` marks the envs a write of a solver's configuration reached since the solver last
  stepped, and applies the rule to what a read returned. :class:`~eden.envs.base.EnvBase` holds one per active solver
  (:meth:`~eden.envs.base.EnvBase.step_output_staleness`), and the step-output getters of
  :class:`~eden.entities.rigid.RigidEntity` and :meth:`~eden.entities.base.Entity._query_contacts` read through
  :meth:`~eden.entities.base.Entity._read_step_output`.

Both read private Genesis state, declared below through :func:`~eden.engine._surface.require_members`, and
``ChangeLog._n_commits``, an attribute of each instance, checked when the env builds. Genesis offers no public
equivalent: retire this module once it refuses a step output per env, or offers a read of the last step's outputs.
"""

from __future__ import annotations

import threading
from collections.abc import Generator, MutableMapping
from contextlib import contextmanager
from typing import Any

import genesis as gs
import torch
from genesis.engine import state_change
from genesis.engine.solvers.rigid.collider import collider as rigid_collider
from genesis.engine.solvers.rigid.collider.data import ColliderState, ContactData
from genesis.engine.state_change import StateChange, Subscriber
from genesis.utils import misc

from eden.engine._surface import require_members

require_members(
    __name__,
    {
        # Rebound inside `last_step_read`: the readers that a copy of a solver array (`qd_to_torch`, through
        # `maybe_refresh`), a TrackedCache (the contact arrays) and the guard of a kernel launch consult
        state_change: ("_ARRAY_READERS", "TrackedCache"),
        # Rebound inside `last_step_read` too, so that the cache keeps nothing computed from a stale array
        state_change.TrackedCache: ("get",),
        # Rebound inside `uncached_contact_reads`: Genesis 1.5.1+ gathers padded contacts and Genesis 1.6.0 (#4089)
        # computes link net contact forces via Quadrants kernels, which launch off torch's CUDA-graph capture stream;
        # during capture we compute both in pure PyTorch over the zero-copy contact views.
        rigid_collider: ("Collider", "_CONTACT_POINT_KEYS"),
        rigid_collider.Collider: ("_get_contacts_fields", "get_links_net_contact_force"),
        ColliderState: ("n_contacts", "contact_sort_idx", "contact_data"),
        ContactData: (
            "link_a_idx",
            "link_b_idx",
            "geom_a_idx",
            "geom_b_idx",
            "penetration",
            "pos",
            "normal",
            "force",
            "torque",
        ),
    },
)


class _PermissiveReaders(MutableMapping):
    """Genesis' registry of array readers (``state_change._ARRAY_READERS``) as :func:`last_step_read` installs it.

    On a thread inside the block, a reader still runs (refreshing an array a refresh computes) and the read then goes
    on, so a step output that no refresh computes reads as it stands; the thread notes that it let a stale array
    through (``_lifted.passed_stale``). On any other thread it is the registry itself. Every write reaches the
    registry, so the arrays tracked or untracked meanwhile stay so after the block.

    Both lookups are served: ``get`` (a ``TrackedCache``, ``maybe_refresh``) and by item (the guard of a kernel launch
    reading a step output, such as the one computing the link accelerations). A reader takes the envs read
    (``envs_idx``, None for all), which it is passed on.
    """

    def __init__(self, readers: MutableMapping) -> None:
        self.readers = readers

    @staticmethod
    def _as_it_stands(read):
        if read is None or getattr(_lifted, "depth", 0) == 0:
            return read

        def read_as_it_stands(*args, **kwargs) -> bool:
            if not read(*args, **kwargs):
                _lifted.passed_stale = True
            return True

        return read_as_it_stands

    def get(self, key, default=None):
        read = self.readers.get(key)
        return default if read is None else self._as_it_stands(read)

    def __getitem__(self, key):
        return self._as_it_stands(self.readers[key])

    def __setitem__(self, key, value) -> None:
        self.readers[key] = value

    def __delitem__(self, key) -> None:
        del self.readers[key]

    def __iter__(self):
        return iter(self.readers)

    def __len__(self) -> int:
        return len(self.readers)


#: How deep the current thread is in :func:`last_step_read` (``depth``) and in :func:`uncached_contact_reads`
#: (``uncached``), the blocks open on every thread, and the lock that installs and restores the wrappers.
_lifted = threading.local()
_lift_lock = threading.Lock()
_lift_count = 0


#: Genesis' own ``TrackedCache.get``, ``Collider._get_contacts_fields`` and ``Collider.get_links_net_contact_force``,
#: while our wrappers stand in for them.
_cache_get = None
_collider_get_contacts_fields = None
_collider_get_links_net_contact_force = None


def _capture_safe_get_contacts_fields(
    collider,
    keys: tuple[str, ...],
    is_partial: bool,
    envs_idx: torch.Tensor,
    n_contacts_sel: torch.Tensor | None,
    width: int,
    as_tensor: bool,
    to_torch: bool,
    keep_batch_dim: bool,
    is_padded: bool,
) -> tuple[dict[str, Any], bool]:
    """``Collider._get_contacts_fields`` as :func:`uncached_contact_reads` installs it.

    Genesis gathers contacts through Quadrants kernels (``kernel_collider_get_contact_{points,forces}``), which launch
    on Quadrants' stream rather than PyTorch's CUDA-graph capture stream: during a ``torch.cuda.CUDAGraph`` capture,
    those launches are not recorded into the graph and every replay reads sentinel zeros. Inside
    :func:`uncached_contact_reads` (the graded phase's capture scope), gather the same live contact prefix in pure
    PyTorch over the zero-copy views so every op is recorded on torch's stream. Outside the block, delegate straight to
    Genesis.
    """
    if getattr(_lifted, "uncached", 0) == 0 or not (is_padded and gs.use_zerocopy and to_torch and as_tensor):
        return _collider_get_contacts_fields(
            collider, keys, is_partial, envs_idx, n_contacts_sel, width, as_tensor, to_torch, keep_batch_dim, is_padded
        )

    n_envs = collider._solver.n_envs
    cd = collider.collider_state.contact_data
    field_map = {
        "link_a": cd.link_a_idx,
        "link_b": cd.link_b_idx,
        "geom_a": cd.geom_a_idx,
        "geom_b": cd.geom_b_idx,
        "penetration": cd.penetration,
        "position": cd.pos,
        "normal": cd.normal,
        "force": cd.force,
        "torque": cd.torque,
    }
    n_contacts_all = misc.qd_to_torch(collider.collider_state.n_contacts, transpose=True, copy=False)
    sort_idx_all = misc.qd_to_torch(collider.collider_state.contact_sort_idx, transpose=True, copy=False)
    n_contacts = n_contacts_all[envs_idx] if is_partial else n_contacts_all
    sort_idx_view = sort_idx_all[envs_idx] if is_partial else sort_idx_all
    _, capacity = sort_idx_view.shape
    pad_mask = torch.arange(capacity, device=sort_idx_view.device)[None, :] >= n_contacts[:, None]
    # Unused sort slots may hold arbitrary indices; clamp them to 0 before gathering, then overwrite with sentinels.
    gather_idx_flat = torch.where(pad_mask, 0, sort_idx_view).to(torch.long)
    gather_idx_vec = gather_idx_flat.unsqueeze(-1).expand(-1, -1, 3)
    if gs.backend == gs.metal:
        gather_idx_vec = gather_idx_vec.contiguous()

    contact_data: dict[str, Any] = {}
    for key in keys:
        data = misc.qd_to_torch(field_map[key], transpose=True, copy=False)
        if is_partial:
            data = data[envs_idx]
        gidx = gather_idx_vec if data.dim() == 3 else gather_idx_flat
        mask = pad_mask if data.dim() == 2 else pad_mask[..., None]
        gathered = data.gather(dim=1, index=gidx).masked_fill_(mask, -1 if data.dtype == gs.tc_int else 0)
        if n_envs == 0 and not keep_batch_dim:
            gathered = gathered[0]
        contact_data[key] = gathered
    if keys is rigid_collider._CONTACT_POINT_KEYS:
        contact_data["n_contacts"] = n_contacts if is_partial else n_contacts.clone()
    return contact_data, False


def _capture_safe_get_links_net_contact_force(collider, envs_idx=None) -> torch.Tensor | None:
    """``Collider.get_links_net_contact_force`` as :func:`uncached_contact_reads` installs it.

    Genesis 1.6.0 (#4089) computes link net contact forces lazily via ``kernel_get_links_net_contact_force`` (a
    Quadrants kernel), which launches off PyTorch's CUDA-graph capture stream. Inside :func:`uncached_contact_reads`,
    sum ``-force`` onto ``link_a_idx`` and ``+force`` onto ``link_b_idx`` in pure PyTorch over zero-copy views so every
    op is recorded on torch's stream. Outside the block, delegate straight to Genesis.
    """
    if getattr(_lifted, "uncached", 0) == 0 or not gs.use_zerocopy:
        return _collider_get_links_net_contact_force(collider, envs_idx)
    if collider._links_net_contact_force_cache.get(envs_idx) is None:
        return None

    cs = collider.collider_state
    cd = cs.contact_data
    n_contacts, sort_idx, link_a, link_b, force = [
        misc.qd_to_torch(array, transpose=True, copy=False)
        for array in (cs.n_contacts, cs.contact_sort_idx, cd.link_a_idx, cd.link_b_idx, cd.force)
    ]
    _, capacity = sort_idx.shape
    out = torch.zeros((collider._solver.n_envs_, collider._solver.n_links_, 3), dtype=gs.tc_float, device=gs.device)
    if capacity == 0:
        return out
    pad_mask = torch.arange(capacity, device=sort_idx.device)[None, :] >= n_contacts[:, None]
    gather_idx = torch.where(pad_mask, 0, sort_idx).to(torch.long)
    gather_vec = gather_idx.unsqueeze(-1).expand(-1, -1, 3)
    if gs.backend == gs.metal:
        gather_vec = gather_vec.contiguous()
    la = torch.where(pad_mask, 0, link_a.gather(1, gather_idx)).to(torch.long).unsqueeze(-1).expand(-1, -1, 3)
    lb = torch.where(pad_mask, 0, link_b.gather(1, gather_idx)).to(torch.long).unsqueeze(-1).expand(-1, -1, 3)
    f = force.gather(1, gather_vec).masked_fill(pad_mask.unsqueeze(-1), 0.0)
    out.scatter_add_(1, la, -f)
    out.scatter_add_(1, lb, f)
    return out


def _tracked_cache_get(cache, *args, **kwargs):
    """``TrackedCache.get`` as :func:`last_step_read` and :func:`uncached_contact_reads` install it.

    The cache keeps the values a read computes (the contacts, by layout) until its arrays next change, and serves
    them to every later read, the guarded ones included. Inside :func:`uncached_contact_reads`, a read of the thread
    gets a dict of its own, so the cache neither serves nor keeps anything. Inside :func:`last_step_read`, a read of
    the thread that passed a stale array gets one too, as Genesis gives a read past its guard, so that a guarded read
    after the block (or on another thread meanwhile) still finds the arrays stale; values the cache kept while fresh
    are served as they are.
    """
    if getattr(_lifted, "uncached", 0) > 0:
        return None if _cache_get(cache, *args, **kwargs) is None else {}
    if getattr(_lifted, "depth", 0) == 0:
        return _cache_get(cache, *args, **kwargs)
    _lifted.passed_stale = False
    values = _cache_get(cache, *args, **kwargs)
    return {} if values is not None and _lifted.passed_stale else values


def _install_permissive_readers() -> None:
    global _cache_get, _collider_get_contacts_fields, _collider_get_links_net_contact_force
    state_change._ARRAY_READERS = _PermissiveReaders(state_change._ARRAY_READERS)
    _cache_get = state_change.TrackedCache.get
    state_change.TrackedCache.get = _tracked_cache_get
    _collider_get_contacts_fields = rigid_collider.Collider._get_contacts_fields
    rigid_collider.Collider._get_contacts_fields = _capture_safe_get_contacts_fields
    _collider_get_links_net_contact_force = rigid_collider.Collider.get_links_net_contact_force
    rigid_collider.Collider.get_links_net_contact_force = _capture_safe_get_links_net_contact_force


def _restore_readers() -> None:
    global _cache_get, _collider_get_contacts_fields, _collider_get_links_net_contact_force
    # Only a registry still the one installed: something else may have rebound it since
    if isinstance(state_change._ARRAY_READERS, _PermissiveReaders):
        state_change._ARRAY_READERS = state_change._ARRAY_READERS.readers
    if state_change.TrackedCache.get is _tracked_cache_get:
        state_change.TrackedCache.get = _cache_get
    _cache_get = None
    if rigid_collider.Collider._get_contacts_fields is _capture_safe_get_contacts_fields:
        rigid_collider.Collider._get_contacts_fields = _collider_get_contacts_fields
    _collider_get_contacts_fields = None
    if rigid_collider.Collider.get_links_net_contact_force is _capture_safe_get_links_net_contact_force:
        rigid_collider.Collider.get_links_net_contact_force = _collider_get_links_net_contact_force
    _collider_get_links_net_contact_force = None


@contextmanager
def last_step_read() -> Generator[None, None, None]:
    """Read what the last step computed as it stands, on this thread, Genesis' refusal lifted.

    Only the refusal is lifted. Every reader of an array still runs first, so an array Genesis derives from the state
    (a link pose, a velocity) read inside the block is refreshed from the latest write, as outside it. And only on the
    thread inside the block: another thread (the interactive viewer's) reads under the guard meanwhile.

    What the block returns for an env written since the last step is that step's output, of a configuration the env
    no longer holds: :meth:`StepOutputStaleness.zero_stale` and :meth:`StepOutputStaleness.drop_stale_contacts` apply
    the module's rule to it. Read through :meth:`~eden.entities.base.Entity._read_step_output`, which does both.

    The readers live in ``genesis.engine.state_change._ARRAY_READERS``, which every guarded read consults: a copy of a
    solver array, the values a ``TrackedCache`` keeps of the contact arrays, and the guard of a kernel launch. The
    first block to open installs a wrapper over it (:class:`_PermissiveReaders`), and over ``TrackedCache.get``
    (:func:`_tracked_cache_get`), which would otherwise keep what a read here computed from a stale array and
    serve it to guarded reads after the block; the last block to close restores both.
    Genesis' own ``no_read_guard`` would not do: within it no reader runs, so a derived array would read stale.
    """
    with _lifted_block("depth"):
        yield


@contextmanager
def uncached_contact_reads() -> Generator[None, None, None]:
    """Read the contacts on this thread without Genesis' cache of them: it serves and keeps nothing in the block.

    The capture of a CUDA graph reads in such a block (:meth:`~eden.envs.base.RLEnvBase.graded_capture_scope`). A
    ``TrackedCache`` serves the contacts an earlier read of the step computed, and a capture served them records
    only a copy of them, so every replay would return the contacts of the capture step. Contacts computed during
    the capture live in the graph's memory, which every replay overwrites, so the cache must not keep them either.
    Each read in the block computes the contacts anew, into a dict of its own, as Genesis gives a read past its
    guard. The guard itself stays: a stale contact array still reads as None.
    """
    with _lifted_block("uncached"):
        yield


@contextmanager
def _lifted_block(counter: str) -> Generator[None, None, None]:
    """Count the current thread into a block (``_lifted.<counter>``), the wrappers installed while any is open."""
    global _lift_count
    with _lift_lock:
        if _lift_count == 0:
            _install_permissive_readers()
        _lift_count += 1
    setattr(_lifted, counter, getattr(_lifted, counter, 0) + 1)
    try:
        yield
    finally:
        setattr(_lifted, counter, getattr(_lifted, counter) - 1)
        with _lift_lock:
            _lift_count -= 1
            if _lift_count == 0:
                _restore_readers()


class StepOutputStaleness:
    """Which envs of a solver had their configuration written since the solver last stepped, and the rule of the
    module applied to what a read of the last step's outputs returned for them.

    An eager subscriber to the solver's change log marks each env a write of the configuration reaches (a reset, a pose
    an event sets). The marks hold until the change log next commits, which every substep of a step does.

    The marks live in one device buffer, which :meth:`stale_envs` always returns, so that a read captured into a CUDA
    graph (the graded phase) reads the marks of each replay's step. Clearing the marks a step outdated is a host
    decision, which :meth:`sync` makes: an eager read makes it first, a captured read cannot (the graph would replay
    the branch the capture took), so the env makes it before each replay, outside the graph
    (:meth:`~eden.envs.base.EnvBase.sync_device_fields`).

    The change log counts its commits in ``_n_commits`` and offers no public count: a step counter of the simulator
    would not do, since a reset sets it back to zero after the reset's own write was marked.

    Parameters
    ----------
    solver : genesis Solver
        The solver whose outputs the reads return: the rigid solver, or the MochiSolver.

    Raises
    ------
    RuntimeError
        If Genesis' change log no longer counts its commits in ``_n_commits``.
    """

    def __init__(self, solver) -> None:
        self._changelog = solver.changelog
        if not isinstance(getattr(self._changelog, "_n_commits", None), int):
            raise RuntimeError(
                "eden.entities.step_outputs.StepOutputStaleness: Genesis' ChangeLog has no `_n_commits` count any "
                "more, so the envs a write reached since the last step cannot be told apart, and their step outputs "
                "would read as those of their old configuration. Genesis renamed or restructured it: update "
                "StepOutputStaleness to how the change log now counts its commits (see ChangeLog.commit)."
            )
        self._is_batched = solver.n_envs > 0
        self._is_written = torch.zeros(max(solver.n_envs, 1), dtype=torch.bool, device=gs.device)
        self._marked_at = self._changelog._n_commits
        self._changelog.subscribe(Subscriber(frozenset({StateChange.GEOMETRY}), self._on_change))

    def sync(self) -> None:
        """Clear the marks once the change log committed since they were made, in place."""
        if self._changelog._n_commits != self._marked_at:  # the marks predate a step
            self._is_written.zero_()
            self._marked_at = self._changelog._n_commits

    def _on_change(self, change: StateChange, envs_idx=None, **indices) -> None:
        self.sync()
        if envs_idx is None:
            self._is_written.fill_(True)
        else:
            self._is_written[list(envs_idx) if isinstance(envs_idx, range) else envs_idx] = True

    def stale_envs(self) -> torch.Tensor:
        """``(n_envs,)`` bool: the envs written since the solver last stepped. Always the same buffer, synced first
        unless a CUDA graph is being captured (see the class).
        """
        if not (self._is_written.is_cuda and torch.cuda.is_current_stream_capturing()):
            self.sync()
        return self._is_written

    def _select_stale(self, envs_idx: Any) -> torch.Tensor:
        stale = self.stale_envs()
        if isinstance(envs_idx, slice) or (isinstance(envs_idx, torch.Tensor) and envs_idx.dtype == torch.bool):
            return stale[envs_idx]
        if envs_idx is not None:
            return stale[misc.sanitize_index(envs_idx, -1, stale.shape[0], 0, "envs_idx")]
        return stale

    def zero_stale(self, value: torch.Tensor | None, envs_idx: Any = None) -> torch.Tensor | None:
        """``value`` (a read of a step output, its rows the envs of ``envs_idx``) with the rows of the stale envs zeroed.

        Parameters
        ----------
        value : torch.Tensor | None
            What the getter returned: env-first in a batched scene, ``(n_envs, ...)`` or ``(len(envs_idx), ...)``, and
            with no env axis otherwise.
        envs_idx : Any
            The envs the getter was given, None for all.
        """
        if value is None:
            return None
        if not self._is_batched:
            return value.masked_fill(self.stale_envs()[0], 0)
        # The rows a getter returns for `envs_idx`, as Genesis selects them (a mask's in order), with no read to the
        # host: the getter checked `envs_idx` already.
        stale = self._select_stale(envs_idx)
        return value.masked_fill(stale.view(*stale.shape, *(1,) * (value.dim() - stale.dim())), 0)

    def drop_stale_contacts(self, contacts: dict[str, Any], envs_idx: Any = None) -> dict[str, Any]:
        """``contacts`` (a contact query of ``envs_idx`` or every env, env-first) with stale envs marked invalid."""
        valid = contacts["valid_mask"]
        if valid.dim() != 2:  # a scene without parallel environments
            return {**contacts, "valid_mask": valid & ~self.stale_envs()[0]}
        stale = self._select_stale(envs_idx)
        return {**contacts, "valid_mask": valid & ~stale[:, None]}


_COLLIDER_TRACKER_ATTRS = (
    "_detected_tracker",
    "_detected_contacts_cache",
    "_is_all_contacts_valid",
    "_is_all_detected",
    "_detected_envs_mask",
)


def validate_collider_detected_tracker(collider: Any) -> None:
    """Verify ``collider`` exposes the private Genesis 1.7 attributes used by :func:`flush_collider_detected_tracker`.

    Called once at env build time (e.g. ``ObservationPhaseGraph.__init__``) so a Genesis refactor
    fails loudly during setup instead of mid-rollout or on every step.
    """
    missing = [name for name in _COLLIDER_TRACKER_ATTRS if not hasattr(collider, name)]
    if missing:
        raise RuntimeError(
            f"eden.entities.step_outputs.validate_collider_detected_tracker: Genesis Collider is missing "
            f"{missing}. Genesis changed Collider's contact-detection invalidation tracker: update "
            "flush_collider_detected_tracker to match Collider.get_contacts."
        )


def flush_collider_detected_tracker(collider: Any) -> None:
    """Pull any pending contact-detection invalidation off ``collider`` outside a CUDA graph.

    In Genesis 1.7+, ``Collider.get_contacts`` lazily pulls ``collider._detected_tracker`` and
    evaluates ``record.envs`` (which merges the ``envs_idx`` masks passed to recent pose writes,
    such as ``env.reset_buf`` during auto-reset). If that pull happens inside a CUDA-graph
    capture (e.g. an observation phase with a contact term like ``GroupedContactFlags``), the
    graph captures the transient ``env.reset_buf`` tensor and hits a recapture storm on later
    steps. Mirror ``Collider.get_contacts``'s tracker-pull step eagerly right before capture.
    """
    if (record := collider._detected_tracker.pull()) is not None:
        collider._detected_contacts_cache.clear()
        collider._is_all_contacts_valid = False
        if record.envs is None:
            collider._is_all_detected = False
            collider._detected_envs_mask = None
        elif collider._is_all_detected:
            collider._is_all_detected = False
            collider._detected_envs_mask = ~record.envs
        elif collider._detected_envs_mask is not None:
            collider._detected_envs_mask = collider._detected_envs_mask & ~record.envs

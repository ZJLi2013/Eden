"""Named-entity stage & contact-pair diagnostic recorder and replay harness.

Connects per-entity states (with ordered DOF names, explicit pose frame, and units), pair-filtered
contacts (distinguishing net force vector from summed contact load), optional camera frames, and
first-failure bounded windows onto one shared simulation clock.

Strictly separates two replay modes:

- :func:`replay_visual`: kinematic pose playback mapped by entity and DOF name; refuses physics
  interventions so pose playback can never impersonate a physics counterfactual test.
- :func:`reexecute_stage`: restores the recorded stage start state by entity and DOF name, applies
  optional physics overrides (e.g. friction changes), and re-runs the real controller and solver.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from eden.envs.base import EnvBase

STAGE_RECORDING_SCHEMA_VERSION = 1

DEFAULT_UNITS: dict[str, str] = {
    "length": "m",
    "angle": "rad",
    "force": "N",
    "torque": "N*m",
    "time": "s",
}

POSE_FRAME_AUTHORED = "authored_urdf_relative"
FORCE_CONVENTION_ON_A = "applied_to_entity_a_world_frame"


@dataclass(frozen=True)
class ContactPairSpec:
    """Named contact pair to record on the shared simulation clock."""

    name: str
    entity_a: str
    entity_b: str
    links_a: tuple[str, ...] = ()
    links_b: tuple[str, ...] = ()


@dataclass
class StageRecording:
    """Self-describing stage recording with named entities, ordered DOFs, contacts, and failure window."""

    stage_name: str
    sim_dt: float
    entities_meta: dict[str, dict[str, Any]]
    contact_pairs_meta: list[dict[str, Any]]
    timestamps_s: list[float] = field(default_factory=list)
    states: dict[str, list[dict[str, list[float]]]] = field(default_factory=dict)
    contacts: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    first_failure: dict[str, Any] | None = None
    failure_window: list[dict[str, Any]] = field(default_factory=list)
    units: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_UNITS))
    pose_frame: str = POSE_FRAME_AUTHORED
    force_convention: str = FORCE_CONVENTION_ON_A
    schema_version: int = STAGE_RECORDING_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)

    def save(self, path: str) -> str:
        """Write this recording to ``path`` as indented JSON."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> StageRecording:
        """Load a :class:`StageRecording` from JSON."""
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(**data)


def summarize_pair_contacts(
    entity_a,
    entity_b,
    *,
    links_a_global: set[int] | None = None,
    links_b_global: set[int] | None = None,
    env_id: int = 0,
) -> dict[str, Any]:
    """Compute net force vector vs summed load applied to ``entity_a`` by ``entity_b`` in world frame.

    Canonicalizes Genesis's ``(a, b)`` contact orientation so the reported force is always the
    force applied to ``entity_a`` regardless of which entity Genesis indexed as ``link_a``.
    """
    raw = entity_a.get_contacts(with_entity=entity_b, is_padded=False)
    a_start, a_end = entity_a.link_start, entity_a.link_start + entity_a.num_links
    b_start, b_end = entity_b.link_start, entity_b.link_start + entity_b.num_links

    is_batched = torch.as_tensor(raw["link_a"]).ndim >= 2

    def _slice_env(arr):
        t = torch.as_tensor(arr)
        return t[env_id] if is_batched else t

    link_a = _slice_env(raw["link_a"]).detach().cpu().numpy().reshape(-1)
    link_b = _slice_env(raw["link_b"]).detach().cpu().numpy().reshape(-1)
    force_a = _slice_env(raw["force_a"]).detach().cpu().numpy().reshape(-1, 3)
    force_b = _slice_env(raw["force_b"]).detach().cpu().numpy().reshape(-1, 3)
    valid = (
        _slice_env(raw["valid_mask"]).detach().cpu().numpy().reshape(-1).astype(bool)
        if "valid_mask" in raw
        else np.ones(len(link_a), dtype=bool)
    )
    normals = _slice_env(raw["normal"]).detach().cpu().numpy().reshape(-1, 3) if "normal" in raw else None

    net_force = np.zeros(3, dtype=np.float64)
    summed_load = 0.0
    summed_normal_load = 0.0
    count = 0

    for idx in range(len(link_a)):
        if not valid[idx]:
            continue
        la = int(link_a[idx])
        lb = int(link_b[idx])
        if a_start <= la < a_end and b_start <= lb < b_end:
            ent_a_link, ent_b_link = la, lb
            f_on_a = force_a[idx]
            n_vec = normals[idx] if normals is not None else None
        elif a_start <= lb < a_end and b_start <= la < b_end:
            ent_a_link, ent_b_link = lb, la
            f_on_a = force_b[idx]
            n_vec = -normals[idx] if normals is not None else None
        else:
            continue

        if links_a_global is not None and ent_a_link not in links_a_global:
            continue
        if links_b_global is not None and ent_b_link not in links_b_global:
            continue

        f64 = np.asarray(f_on_a, dtype=np.float64)
        mag = float(np.linalg.norm(f64))
        net_force += f64
        summed_load += mag
        if n_vec is not None:
            n_norm = float(np.linalg.norm(n_vec))
            if n_norm > 1e-12:
                summed_normal_load += abs(float(np.dot(f64, np.asarray(n_vec, dtype=np.float64) / n_norm)))
            else:
                summed_normal_load += mag
        else:
            summed_normal_load += mag
        count += 1

    return {
        "contact_count": count,
        "net_force_world": [float(v) for v in net_force],
        "net_force_norm_n": float(np.linalg.norm(net_force)),
        "summed_load_n": float(summed_load),
        "summed_normal_load_n": float(summed_normal_load),
        "normal_vectors_available": normals is not None,
        "force_convention": FORCE_CONVENTION_ON_A,
    }


def _resolve_global_links(entity, link_names: tuple[str, ...]) -> set[int] | None:
    if not link_names:
        return None
    by_name = {link.name: entity.link_start + link.idx_local for link in entity.links}
    missing = [name for name in link_names if name not in by_name]
    if missing:
        raise ValueError(f"Entity {entity.name!r} has no link(s) {missing}; available links: {sorted(by_name)}.")
    return {by_name[name] for name in link_names}


class StageDiagnosticRecorder:
    """Record named entity states, contact pairs, optional cameras, and first-failure windows on one clock."""

    def __init__(
        self,
        env: EnvBase,
        *,
        stage_name: str,
        entity_names: list[str] | tuple[str, ...],
        contact_pairs: list[ContactPairSpec] | tuple[ContactPairSpec, ...] = (),
        window_steps: int = 16,
        env_id: int = 0,
        camera_fn: Callable[[], np.ndarray] | None = None,
    ) -> None:
        if not entity_names:
            raise ValueError("StageDiagnosticRecorder requires at least one entity name.")
        self._env = env
        self._env_id = env_id
        self._camera_fn = camera_fn
        self._window: deque[dict[str, Any]] = deque(maxlen=max(1, window_steps))

        entities_meta: dict[str, dict[str, Any]] = {}
        self._dof_selections: dict[str, Any] = {}
        for name in entity_names:
            if name not in env.entities:
                raise KeyError(
                    f"StageDiagnosticRecorder: unknown entity {name!r}; available entities: {sorted(env.entities)}."
                )
            ent = env.entities[name]
            dofs_name = list(getattr(ent, "dofs_name", []) or [])
            if dofs_name:
                self._dof_selections[name] = ent.find_named_dofs(dofs_name)
            entities_meta[name] = {
                "dofs_name": dofs_name,
                "links_name": [link.name for link in ent.links],
                "has_immobile_base": bool(ent.has_immobile_base),
            }

        self._resolved_pairs: list[tuple[ContactPairSpec, set[int] | None, set[int] | None]] = []
        pairs_meta: list[dict[str, Any]] = []
        for pair in contact_pairs:
            for side_name in (pair.entity_a, pair.entity_b):
                if side_name not in env.entities:
                    raise KeyError(
                        f"ContactPairSpec {pair.name!r}: unknown entity {side_name!r}; "
                        f"available entities: {sorted(env.entities)}."
                    )
            la = _resolve_global_links(env.entities[pair.entity_a], pair.links_a)
            lb = _resolve_global_links(env.entities[pair.entity_b], pair.links_b)
            self._resolved_pairs.append((pair, la, lb))
            pairs_meta.append(
                {
                    "name": pair.name,
                    "entity_a": pair.entity_a,
                    "entity_b": pair.entity_b,
                    "links_a": list(pair.links_a),
                    "links_b": list(pair.links_b),
                }
            )

        self.recording = StageRecording(
            stage_name=stage_name,
            sim_dt=float(env.env_options.sim_dt),
            entities_meta=entities_meta,
            contact_pairs_meta=pairs_meta,
            states={name: [] for name in entity_names},
            contacts={pair.name: [] for pair in contact_pairs},
        )

    def record_step(self, step_index: int, sim_time_s: float | None = None) -> None:
        """Sample all named entities, contact pairs, and optional camera onto the shared clock."""
        t_s = float(step_index * self.recording.sim_dt) if sim_time_s is None else float(sim_time_s)
        self.recording.timestamps_s.append(t_s)

        step_states: dict[str, dict[str, list[float]]] = {}
        for name, meta in self.recording.entities_meta.items():
            ent = self._env.entities[name]
            pos = ent.get_pos(relative=True)[self._env_id].detach().cpu().tolist()
            quat = ent.get_quat(relative=True)[self._env_id].detach().cpu().tolist()
            if meta["dofs_name"]:
                sel = self._dof_selections[name]
                dpos = ent.get_dofs_pos(dofs_idx_local=sel.dofs_idx_local)[self._env_id].detach().cpu().tolist()
                dvel = ent.get_dofs_vel(dofs_idx_local=sel.dofs_idx_local)[self._env_id].detach().cpu().tolist()
            else:
                dpos, dvel = [], []
            root_vel: list[float] = []
            if not ent.has_immobile_base and getattr(ent, "n_dofs", 0) >= 6:
                root_vel = [
                    float(v)
                    for v in ent.get_dofs_vel(dofs_idx_local=list(range(6)))[self._env_id].detach().cpu().tolist()
                ]
            sample = {
                "pos": [float(v) for v in pos],
                "quat": [float(v) for v in quat],
                "dofs_pos": [float(v) for v in dpos],
                "dofs_vel": [float(v) for v in dvel],
                "root_vel": root_vel,
            }
            self.recording.states[name].append(sample)
            step_states[name] = sample

        step_contacts: dict[str, dict[str, Any]] = {}
        for pair, la, lb in self._resolved_pairs:
            summary = summarize_pair_contacts(
                self._env.entities[pair.entity_a],
                self._env.entities[pair.entity_b],
                links_a_global=la,
                links_b_global=lb,
                env_id=self._env_id,
            )
            self.recording.contacts[pair.name].append(summary)
            step_contacts[pair.name] = summary

        window_entry: dict[str, Any] = {
            "step": int(step_index),
            "sim_time_s": t_s,
            "states": step_states,
            "contacts": step_contacts,
        }
        if self._camera_fn is not None:
            frame = np.asarray(self._camera_fn())
            window_entry["camera_summary"] = {
                "shape": list(frame.shape),
                "mean_rgb": [float(v) for v in frame.reshape(-1, frame.shape[-1]).mean(axis=0)]
                if frame.ndim == 3
                else [],
            }
        self._window.append(window_entry)

    def check_assertion(self, name: str, passed: bool, message: str = "") -> bool:
        """Record the first failed assertion together with the recent state/contact/camera window."""
        if passed or self.recording.first_failure is not None:
            return passed
        window_list = list(self._window)
        last_step = window_list[-1]["step"] if window_list else 0
        last_time = window_list[-1]["sim_time_s"] if window_list else 0.0
        self.recording.first_failure = {
            "assertion": name,
            "step": last_step,
            "sim_time_s": last_time,
            "message": message,
            "window_length": len(window_list),
        }
        self.recording.failure_window = window_list
        return False


def _resolve_named_mappings(recording: StageRecording, env: EnvBase) -> dict[str, Any]:
    """Validate and resolve every entity name and ordered DOF list in ``recording`` against ``env``."""
    mappings: dict[str, Any] = {}
    for entity_name, meta in recording.entities_meta.items():
        if entity_name not in env.entities:
            raise KeyError(
                f"Stage replay mapping error: recorded entity {entity_name!r} is missing from env "
                f"(available entities: {sorted(env.entities)})."
            )
        ent = env.entities[entity_name]
        saved_dofs = list(meta.get("dofs_name") or [])
        if saved_dofs:
            try:
                selection = ent.find_named_dofs(saved_dofs)
            except (KeyError, ValueError) as err:
                raise ValueError(
                    f"Stage replay mapping error for entity {entity_name!r}: recorded DOFs {saved_dofs} "
                    f"do not match built DOFs {list(getattr(ent, 'dofs_name', []))}: {err}"
                ) from err
        else:
            selection = None
        mappings[entity_name] = (ent, selection)
    return mappings


def _apply_step_state(
    recording: StageRecording,
    mappings: dict[str, Any],
    step_idx: int,
    *,
    restore_velocity: bool = False,
) -> None:
    """Restore every mapped entity to its recorded pose and DOF positions at ``step_idx``."""
    for entity_name, (ent, selection) in mappings.items():
        sample = recording.states[entity_name][step_idx]
        if not ent.has_immobile_base:
            ent.set_pos(sample["pos"], relative=True)
            ent.set_quat(sample["quat"], relative=True)
            if restore_velocity and len(sample.get("root_vel") or []) == 6 and getattr(ent, "n_dofs", 0) >= 6:
                ent.set_dofs_vel(sample["root_vel"], dofs_idx_local=list(range(6)))
        if selection is not None and sample["dofs_pos"]:
            ent.set_dofs_pos(
                sample["dofs_pos"],
                dofs_idx_local=selection.dofs_idx_local,
                zero_velocity=not restore_velocity,
            )
            if restore_velocity and sample.get("dofs_vel"):
                ent.set_dofs_vel(sample["dofs_vel"], dofs_idx_local=selection.dofs_idx_local)


def replay_visual(
    recording: StageRecording,
    env: EnvBase,
    *,
    physics_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Kinematically replay recorded poses by entity and DOF name (visual playback only).

    Refuses ``physics_overrides``: replaying saved poses alone cannot pass a physics intervention
    test — use :func:`reexecute_stage` for counterfactual controller/physics re-execution.
    """
    if physics_overrides:
        raise ValueError(
            "replay_visual() replays saved kinematic poses only and cannot evaluate physics_overrides "
            f"({sorted(physics_overrides)}). Use reexecute_stage() to re-run the controller and solver."
        )
    mappings = _resolve_named_mappings(recording, env)
    n_steps = len(recording.timestamps_s)
    for idx in range(n_steps):
        _apply_step_state(recording, mappings, idx)
    return {
        "mode": "visual_playback",
        "stage_name": recording.stage_name,
        "steps_replayed": n_steps,
        "entities_mapped": sorted(mappings),
    }


def _apply_physics_overrides(env: EnvBase, physics_overrides: dict[str, Any]) -> list[Callable[[], None]]:
    """Apply supported counterfactual physics overrides and return restore callbacks."""
    restorers: list[Callable[[], None]] = []
    for key, spec in physics_overrides.items():
        if key == "friction":
            for entity_name, friction_val in spec.items():
                if entity_name not in env.entities:
                    raise KeyError(
                        f"physics_overrides['friction']: unknown entity {entity_name!r}; "
                        f"available: {sorted(env.entities)}."
                    )
                ent = env.entities[entity_name]
                gs_ent = getattr(ent, "_entity", None)
                solver = getattr(gs_ent, "_solver", None)
                if (
                    solver is not None
                    and hasattr(solver, "get_geoms_friction")
                    and hasattr(solver, "set_geoms_friction")
                ):
                    geom_slice = slice(gs_ent.geom_start, gs_ent.geom_end)
                    prev_friction = solver.get_geoms_friction(geom_slice).clone()
                    restorers.append(lambda s=solver, pf=prev_friction, sl=geom_slice: s.set_geoms_friction(pf, sl))
                ent.set_friction(float(friction_val))
        else:
            raise ValueError(f"Unsupported physics override key {key!r}; supported keys: ['friction'].")
    return restorers


def reexecute_stage(
    recording: StageRecording,
    env: EnvBase,
    step_fn: Callable[[EnvBase, int], None],
    *,
    start_step: int = 0,
    num_steps: int | None = None,
    physics_overrides: dict[str, Any] | None = None,
    metric_fn: Callable[[EnvBase], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reset ``env`` to ``recording``'s state at ``start_step`` by entity/DOF name and re-run physics + controller."""
    mappings = _resolve_named_mappings(recording, env)
    n_recorded = len(recording.timestamps_s)
    if not (0 <= start_step < n_recorded):
        raise IndexError(f"start_step={start_step} out of range for recording with {n_recorded} steps.")

    env.reset()
    _apply_step_state(recording, mappings, start_step, restore_velocity=start_step > 0)
    restorers = _apply_physics_overrides(env, physics_overrides) if physics_overrides else []
    try:
        steps = (n_recorded - start_step) if num_steps is None else int(num_steps)
        for offset in range(steps):
            step_fn(env, start_step + offset)
            env.scene.step()

        metrics = metric_fn(env) if metric_fn is not None else {}
    finally:
        for restore in reversed(restorers):
            restore()
    return {
        "mode": "controller_reexecution",
        "stage_name": recording.stage_name,
        "start_step": start_step,
        "steps_executed": steps,
        "entities_mapped": sorted(mappings),
        "physics_overrides": dict(physics_overrides or {}),
        "metrics": metrics,
    }

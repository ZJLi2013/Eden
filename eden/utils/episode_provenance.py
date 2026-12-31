"""Auditable linked episode provenance record for scripted runs, physics trials, and derived renders.

Separates **measured** runtime instrumentation, **declared** author facts (for external solvers
or custom render pipelines), and **unobserved** boundaries so a viewer or coding agent can verify
what physics solver ran each stage, whether assists/overwrites/attachments were active, and
whether an episode can be certified as unassisted physics.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from eden.envs.base import EnvBase

EPISODE_RECORD_SCHEMA_VERSION = 1
EPISODE_RECORD_FILENAME = "episode_record.json"

StageMode = Literal["simulated", "playback", "hybrid"]
InstrumentationLevel = Literal["measured", "declared", "unobserved"]
FluidCoupling = Literal["none", "one_way", "two_way"]
ConstraintKind = Literal["assembly_weld", "grasp_attachment", "external_constraint"]


def sha256_file(path: str | None) -> str | None:
    """Return hex SHA-256 of ``path`` if it exists on disk, else ``None``."""
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class StageRecord:
    """One pipeline stage (e.g. rigid solve, fluid solve, derived render playback)."""

    name: str
    backend: str
    mode: StageMode
    instrumentation: InstrumentationLevel
    fluid_coupling: FluidCoupling = "none"
    notes: str = ""


@dataclass(frozen=True)
class ConstraintRecord:
    """One constraint/weld, explicitly separating robot assembly welds from grasp attachments."""

    parent: str
    child: str
    kind: ConstraintKind
    notes: str = ""


@dataclass(frozen=True)
class StateWriteEvent:
    """One post-initialization kinematic state write caught by instrumentation."""

    step: int
    entity: str
    method: str
    env_ids: list[int] | None = None


def evaluate_unassisted_claim(record: dict[str, Any]) -> dict[str, Any]:
    """Judge whether ``record`` certifies an unassisted, fully-instrumented physics episode.

    Missing instrumentation, playback stages, post-init pose overwrites, grasp attachments,
    external support forces, prop/door actuators, one-way fluid coupling, or possible unobserved
    direct backend calls all deny certification with explicit machine-readable reasons.
    Assembly welds (``kind == "assembly_weld"``) are structural robot hardware and do NOT deny
    certification.
    """
    reasons: list[str] = []
    stages = record.get("stages") or []
    if not stages:
        reasons.append("no_stages_recorded")

    for stage in stages:
        name = stage.get("name", "unnamed")
        if stage.get("mode") != "simulated":
            reasons.append(f"non_simulated_stage:{name}:{stage.get('mode')}")
        if stage.get("instrumentation") != "measured":
            reasons.append(f"unmeasured_stage:{name}:{stage.get('instrumentation')}")
        if stage.get("fluid_coupling") == "one_way":
            reasons.append(f"one_way_fluid_coupling:{name}")

    unobserved = record.get("unobserved") or {}
    if unobserved.get("direct_backend_calls_possible"):
        reasons.append("unobserved_direct_backend_calls")
    for stage_name in unobserved.get("uninstrumented_stages") or []:
        reasons.append(f"uninstrumented_stage:{stage_name}")

    measured = record.get("measured") or {}
    declared = record.get("declared") or {}

    writes = measured.get("post_init_state_writes") or []
    if writes:
        first = writes[0]
        reasons.append(
            f"post_init_state_overwrite:{first.get('entity')}:step_{first.get('step')}:{first.get('method')}"
        )

    resets = measured.get("resets") or []
    mid_resets = [int(step) for step in resets if int(step) > 0]
    if mid_resets:
        reasons.append(f"mid_episode_reset:step_{mid_resets[0]}")
    if measured.get("initialization_recorded") is False:
        reasons.append("tracker_never_initialized")

    for section_name, section in (("measured", measured), ("declared", declared)):
        for c in section.get("constraints") or []:
            kind = c.get("kind")
            if kind != "assembly_weld":
                reasons.append(f"{section_name}_{kind}:{c.get('parent')}->{c.get('child')}")
        for target, force_info in (section.get("external_forces") or {}).items():
            peak_f = abs(float(force_info.get("peak_force_n", 0.0)))
            peak_t = abs(float(force_info.get("peak_torque_nm", 0.0)))
            if peak_f > 0.0 or peak_t > 0.0:
                reasons.append(f"{section_name}_external_force:{target}")
        for target, act_info in (section.get("prop_actuators") or {}).items():
            peak_t = abs(float(act_info.get("peak_torque_nm", 0.0)))
            peak_f = abs(float(act_info.get("peak_force_n", 0.0)))
            if peak_t > 0.0 or peak_f > 0.0:
                reasons.append(f"{section_name}_prop_actuator:{target}")

    return {
        "unassisted_physics_certified": len(reasons) == 0,
        "reasons": reasons,
    }


def _normalize_env_ids(envs_idx: Any) -> list[int] | None:
    if envs_idx is None:
        return None
    if isinstance(envs_idx, int):
        return [envs_idx]
    if hasattr(envs_idx, "tolist"):
        vals = envs_idx.tolist()
        if isinstance(vals, list) and vals and isinstance(vals[0], bool):
            return [i for i, flag in enumerate(vals) if flag]
        return [int(v) for v in vals] if isinstance(vals, list) else [int(vals)]
    if isinstance(envs_idx, (list, tuple)):
        return [int(v) for v in envs_idx]
    return None


class EpisodeProvenanceTracker:
    """Instrument an Eden :class:`EnvBase` (and optionally declare external stages) into an episode record."""

    def __init__(self, *, run_manifest_path: str | None = None) -> None:
        self.run_manifest_path = run_manifest_path
        self._env: EnvBase | None = None
        self._attached: bool = False
        self._step: int = 0
        self._in_reset: bool = False
        self._initialized: bool = False

        self.parent_recording: dict[str, Any] | None = None
        self.stages: list[StageRecord] = []

        self.measured_resets: list[int] = []
        self.measured_state_writes: list[StateWriteEvent] = []
        self.measured_constraints: list[ConstraintRecord] = []
        self.measured_external_forces: dict[str, dict[str, float]] = {}
        self.measured_prop_actuators: dict[str, dict[str, float]] = {}

        self.declared_constraints: list[ConstraintRecord] = []
        self.declared_external_forces: dict[str, dict[str, float]] = {}
        self.declared_prop_actuators: dict[str, dict[str, float]] = {}
        self.declared_notes: list[str] = []

        self.direct_backend_calls_possible: bool = False
        self.uninstrumented_stages: list[str] = []

    def attach(self, env: EnvBase, *, stage_name: str = "eden_sim", backend: str = "genesis") -> None:
        """Attach write hooks to every rigid entity in ``env`` and classify composite assembly welds."""
        from eden.entities.rigid import RigidEntity
        from eden.options.entities import CompositeEntityOptions

        self._env = env
        self._attached = True
        self.stages.append(StageRecord(name=stage_name, backend=backend, mode="simulated", instrumentation="measured"))

        # Classify composite rig welds as structural assembly welds (distinct from grasp attachments).
        scene_opts = getattr(env, "scene_options", None)
        if scene_opts is not None:
            for value in (scene_opts.model_extra or {}).values():
                if isinstance(value, CompositeEntityOptions):
                    for child, spec in value.attachments().items():
                        self.measured_constraints.append(
                            ConstraintRecord(
                                parent=f"{spec[0]}:{spec[1]}",
                                child=child,
                                kind="assembly_weld",
                            )
                        )
            for child, spec in getattr(scene_opts, "attachments_dict", {}).items():
                parent_str = f"{spec[0]}:{spec[1]}"
                if not any(c.parent == parent_str and c.child == child for c in self.measured_constraints):
                    self.measured_constraints.append(
                        ConstraintRecord(parent=parent_str, child=child, kind="assembly_weld")
                    )

        for entity in env.entities.values():
            if isinstance(entity, RigidEntity):
                entity._state_write_hook = self._on_state_write

    def detach(self) -> None:
        """Remove write hooks from all entities in the attached env."""
        if self._env is None:
            return
        for entity in self._env.entities.values():
            if getattr(entity, "_state_write_hook", None) == self._on_state_write:
                entity._state_write_hook = None
        self._env = None

    @contextmanager
    def reset_scope(self) -> Generator[None, None, None]:
        """Mark state writes performed inside an initial reset as initialization rather than mid-run overwrites."""
        prev = self._in_reset
        self._in_reset = True
        self.measured_resets.append(self._step)
        try:
            yield
        finally:
            self._in_reset = prev
            self._initialized = True

    def mark_initialized(self) -> None:
        """Mark initialization complete so subsequent state writes count as post-init overwrites."""
        self._initialized = True

    def record_step(self, step_index: int | None = None) -> None:
        """Advance the tracked step counter."""
        self._step = self._step + 1 if step_index is None else step_index
        self._initialized = True

    def _on_state_write(self, entity_name: str, method: str, envs_idx: Any) -> None:
        if self._in_reset or not self._initialized:
            return
        self.measured_state_writes.append(
            StateWriteEvent(
                step=self._step,
                entity=entity_name,
                method=method,
                env_ids=_normalize_env_ids(envs_idx),
            )
        )

    def set_parent_recording(self, path: str, *, sha256: str | None = None) -> None:
        """Link this run/render to an upstream recording and its SHA-256 hash."""
        self.parent_recording = {
            "path": os.path.abspath(path),
            "sha256": sha256 if sha256 is not None else sha256_file(path),
        }

    def record_measured_grasp_attachment(self, parent: str, child: str, *, notes: str = "") -> None:
        self.measured_constraints.append(
            ConstraintRecord(parent=parent, child=child, kind="grasp_attachment", notes=notes)
        )

    def record_measured_external_force(self, target: str, *, force_n: float = 0.0, torque_nm: float = 0.0) -> None:
        cur = self.measured_external_forces.setdefault(target, {"peak_force_n": 0.0, "peak_torque_nm": 0.0})
        cur["peak_force_n"] = max(cur["peak_force_n"], abs(float(force_n)))
        cur["peak_torque_nm"] = max(cur["peak_torque_nm"], abs(float(torque_nm)))

    def record_measured_prop_actuator(self, target: str, *, torque_nm: float = 0.0, force_n: float = 0.0) -> None:
        cur = self.measured_prop_actuators.setdefault(target, {"peak_torque_nm": 0.0, "peak_force_n": 0.0})
        cur["peak_torque_nm"] = max(cur["peak_torque_nm"], abs(float(torque_nm)))
        cur["peak_force_n"] = max(cur["peak_force_n"], abs(float(force_n)))

    def declare_stage(
        self,
        *,
        name: str,
        backend: str,
        mode: StageMode,
        instrumentation: InstrumentationLevel = "declared",
        fluid_coupling: FluidCoupling = "none",
        notes: str = "",
    ) -> None:
        self.stages.append(
            StageRecord(
                name=name,
                backend=backend,
                mode=mode,
                instrumentation=instrumentation,
                fluid_coupling=fluid_coupling,
                notes=notes,
            )
        )
        if instrumentation == "unobserved" and name not in self.uninstrumented_stages:
            self.uninstrumented_stages.append(name)

    def declare_constraint(self, parent: str, child: str, kind: ConstraintKind, *, notes: str = "") -> None:
        self.declared_constraints.append(ConstraintRecord(parent=parent, child=child, kind=kind, notes=notes))

    def declare_external_force(self, target: str, *, peak_force_n: float = 0.0, peak_torque_nm: float = 0.0) -> None:
        self.declared_external_forces[target] = {
            "peak_force_n": float(peak_force_n),
            "peak_torque_nm": float(peak_torque_nm),
        }

    def declare_prop_actuator(self, target: str, *, peak_torque_nm: float = 0.0, peak_force_n: float = 0.0) -> None:
        self.declared_prop_actuators[target] = {
            "peak_torque_nm": float(peak_torque_nm),
            "peak_force_n": float(peak_force_n),
        }

    def mark_unobserved_direct_backend_calls(self, stage_name: str | None = None) -> None:
        self.direct_backend_calls_possible = True
        if stage_name and stage_name not in self.uninstrumented_stages:
            self.uninstrumented_stages.append(stage_name)

    def build_record(self) -> dict[str, Any]:
        """Assemble the complete JSON-serializable episode provenance record."""
        measured_payload: dict[str, Any] = {
            "resets": list(self.measured_resets),
            "post_init_state_writes": [asdict(w) for w in self.measured_state_writes],
            "constraints": [asdict(c) for c in self.measured_constraints],
            "external_forces": dict(self.measured_external_forces),
            "prop_actuators": dict(self.measured_prop_actuators),
        }
        if self._attached:
            measured_payload["initialization_recorded"] = self._initialized

        record: dict[str, Any] = {
            "schema_version": EPISODE_RECORD_SCHEMA_VERSION,
            "run_manifest_path": self.run_manifest_path,
            "parent_recording": self.parent_recording,
            "stages": [asdict(s) for s in self.stages],
            "measured": measured_payload,
            "declared": {
                "constraints": [asdict(c) for c in self.declared_constraints],
                "external_forces": dict(self.declared_external_forces),
                "prop_actuators": dict(self.declared_prop_actuators),
                "notes": list(self.declared_notes),
            },
            "unobserved": {
                "direct_backend_calls_possible": self.direct_backend_calls_possible,
                "uninstrumented_stages": list(self.uninstrumented_stages),
            },
        }
        record["certification"] = evaluate_unassisted_claim(record)
        return record


def write_episode_record(
    log_dir: str,
    record: dict[str, Any],
    *,
    filename: str = EPISODE_RECORD_FILENAME,
    link_run_manifest: bool = True,
) -> str:
    """Write ``record`` to ``<log_dir>/<filename>`` and optionally link it from ``run.json``."""
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, filename)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    if link_run_manifest:
        from eden.utils.run_manifest import link_episode_record

        parent = record.get("parent_recording") or {}
        cert = record.get("certification") or {}
        link_episode_record(
            log_dir,
            path,
            parent_recording_sha256=parent.get("sha256"),
            unassisted_physics_certified=cert.get("unassisted_physics_certified"),
        )
    return path

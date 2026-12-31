"""Sensor entity wrapper over Genesis sensors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import genesis as gs
import torch
from genesis.utils.geom import euler_to_quat, transform_by_quat
from genesis.utils.misc import qd_to_torch

from eden.options.sensors import SensorOptions
from eden.utils.common import ConfigurableMixin, mirror_options_onto

from eden.utils.geom import quat_mul
from eden.utils.misc import resolve_named_entity

if TYPE_CHECKING:
    from eden.envs.base import EnvBase


def _literal(name: str) -> str:
    """``name`` as a ``gs.indices`` name pattern matching itself alone: ``*``, ``?`` and ``[`` bracketed."""
    return "".join(f"[{c}]" if c in "*?[" else c for c in name)


def _without_written_attachment(options: gs.sensors.SensorOptions) -> gs.sensors.SensorOptions:
    """``options`` without the ``entity_idx`` / ``link_idx_local`` that Eden used to write into it.

    Eden attached a sensor by writing those two fields until genesis-world took the attachment as an argument of
    ``add_sensor`` (which refuses the fields alongside it), so a config saved before then holds them. The
    ``attach_*_name`` options say the same, so the copy drops them.
    """
    written = options.model_fields_set & {"entity_idx", "link_idx_local"}
    if not written:
        return options
    options = options.model_copy()
    for name in written:
        setattr(options, name, type(options).model_fields[name].default)
        options.model_fields_set.discard(name)
    return options


class Sensor(ConfigurableMixin[SensorOptions]):
    """Wrapper around a Genesis sensor, configured from :class:`SensorOptions`.

    Parameters
    ----------
    sensor: gs.sensors.SensorOptions
        The Genesis sensor options.
    attach_entity_name : str
        Name of the entity to attach the sensor to. Empty for static sensors.
    attach_link_name : str
        Name of the link to attach the sensor to.
    track_link_names : list[str]
        Resolved into the nested sensor's ``track_link_idx`` (``gs.indices.Link`` selectors) if applicable to the
        sensor.
        Each entry is either:
        - ``entity_name`` - every link on that scene entity (Genesis link order) is tracked.
        - ``entity_name/link_name`` - a single link on that entity. ``link_name`` is the Genesis link
          name (with morph-prefix fallback if a short suffix is used, e.g. ``baselink`` → ``sphere_baselink``).
    filter_link_names : list[str]
        Resolved into the nested sensor's ``filter_link_idx`` (``gs.indices.Link`` selectors) for contact sensors
        (``Contact`` / ``ContactForce``): contacts whose counterpart link is one of these are ignored, as
        if that link were not touching. Same token grammar as ``track_link_names``.
    """

    attach_entity_name: str = ""
    attach_link_name: str = ""
    track_link_names: list[str] = []
    filter_link_names: list[str] = []

    def __init__(self, env: EnvBase, options: SensorOptions):
        self._uid = gs.UID()
        self._options = options
        self._env = env
        self._sensor = None  # Will be set in pre_build()

        # SensorOptions declares every Sensor parameter, so today this only ever takes the
        # options branch -- the class-default fallback is unreachable here. It is still routed
        # through the shared helper so a parameter added to Sensor but not to SensorOptions
        # cannot reintroduce the aliasing (see mirror_options_onto).
        mirror_options_onto(self, self._options)

    def pre_build(self):
        # Copy the Genesis sensor options before resolving attachment / link selectors so building never mutates
        # the caller's SensorOptions (which may also be locked, e.g. after save_as_json).
        sensor_opts = self._options.sensor.model_copy() if self._options.sensor is not None else None

        # The anchor is what the sensor attaches to: the entity, or one of its links. None for a static sensor.
        anchor = None
        if self.attach_entity_name:
            entity = resolve_named_entity(
                self._env.entities,
                self.attach_entity_name,
                hint="SensorOptions.attach_entity_name names it; set it to one of those.",
            )
            anchor = entity.get_link(self.attach_link_name) if self.attach_link_name else entity._entity
            if sensor_opts is not None:
                sensor_opts = _without_written_attachment(sensor_opts)
        elif self.attach_link_name:
            raise ValueError("Should provide attach_entity_name if attach_link_name is provided.")

        self._apply_track_link_indices_from_names(sensor_opts)
        self._apply_filter_link_indices_from_names(sensor_opts)

        self._sensor = self._env.scene.add_sensor(anchor, sensor_opts)

    def _apply_track_link_indices_from_names(self, sensor_opts: gs.sensors.SensorOptions | None) -> None:
        """Set ``sensor.track_link_idx`` from link names when the Genesis sensor model defines that field."""
        names = list(self.track_link_names)
        if not names:
            return

        if sensor_opts is None or "track_link_idx" not in getattr(type(sensor_opts), "model_fields", {}):
            raise ValueError(
                f"track_link_names set but sensor {type(sensor_opts).__name__ if sensor_opts is not None else None} has no "
                "track_link_idx field."
            )

        if not self.attach_entity_name:
            raise ValueError("track_link_names requires attach_entity_name to resolve link names.")

        attach_entity = self._env.entities[self.attach_entity_name]
        if not hasattr(attach_entity, "get_link"):
            raise TypeError(
                f"Entity '{self.attach_entity_name}' does not support link name lookup; cannot resolve track_link names."
            )

        sensor_opts.track_link_idx = self._resolve_link_names_to_idx(names, source="track_link_names")

    def _apply_filter_link_indices_from_names(self, sensor_opts: gs.sensors.SensorOptions | None) -> None:
        """Set ``sensor.filter_link_idx`` from link names when the sensor model defines that field.

        Contact sensors (``Contact`` / ``ContactForce``) ignore contacts whose counterpart link is one
        of the resolved indices. Unlike ``track_link_names`` the tokens name *counterpart* links, so any
        scene entity is allowed — no ``attach_entity_name`` is required.
        """
        names = list(self.filter_link_names)
        if not names:
            return
        if sensor_opts is None or "filter_link_idx" not in getattr(type(sensor_opts), "model_fields", {}):
            raise ValueError(
                f"filter_link_names set but sensor {type(sensor_opts).__name__ if sensor_opts is not None else None} has no "
                "filter_link_idx field (only contact sensors such as Contact / ContactForce support link filtering)."
            )
        sensor_opts.filter_link_idx = self._resolve_link_names_to_idx(names, source="filter_link_names")

    def _resolve_link_names_to_idx(self, names: list[str], source: str) -> tuple[gs.indices.Link, ...]:
        """Resolve link-name tokens to ``gs.indices.Link`` selectors, one per token.

        ``source`` names the option the tokens came from (``track_link_names`` / ``filter_link_names``)
        so an error points back to the field the caller set.
        """
        return tuple(self._expand_link_token(token, source) for token in names)

    def _expand_link_token(self, token: str, source: str) -> gs.indices.Link:
        """Map one link-name token to a ``gs.indices.Link`` selector.

        A token is either a scene ``entity_name`` (every link on that entity) or
        ``entity_name/link_name`` (one link). Shared by ``track_link_names`` and ``filter_link_names``;
        ``source`` is the option name used in error messages. The names are checked here, so a typo raises
        at env construction; the selector names the resolved Genesis link, matched literally.
        """
        entities = self._env.entities
        if "/" in token:
            entity_name, _, link_part = token.partition("/")
            ent = resolve_named_entity(entities, entity_name, hint=f"{source} entry {token!r} names it before the '/'.")
            link = self._get_rigid_link(ent, link_part)
            return gs.indices.Entity.named(_literal(ent._entity.name)).select(
                gs.indices.Link.named(_literal(link.name))
            )

        if token in entities:
            ent = entities[token]
            links = getattr(ent._entity, "links", None) or []
            if not links:
                raise ValueError(f"{source} entry {token!r}: entity has no links.")
            return gs.indices.Entity.named(_literal(ent._entity.name)).select(gs.indices.Link.all())

        raise ValueError(
            f"{source} entry {token!r}: expected a scene entity name or entity_name/link_name. "
            f"Entities: {list(entities.keys())}"
        )

    def _get_rigid_link(self, entity, link_name: str):
        """Resolve ``link_name`` on ``entity``, with morph-prefix fallback for primitive root links."""
        if not hasattr(entity, "get_link"):
            raise TypeError(f"Entity {entity.name!r} does not support get_link.")
        try:
            return entity.get_link(link_name)
        except gs.GenesisException:
            links = getattr(entity._entity, "links", None) or []
            if not links:
                raise
            suffix = f"_{link_name}"
            matches = [link for link in links if link.name.endswith(suffix)]
            if len(matches) == 1:
                return matches[0]
            raise

    @property
    def is_attached(self) -> bool:
        """Whether this sensor is attached to an entity link."""
        return bool(self.attach_entity_name)

    def get_pos(self, envs_idx=None) -> torch.Tensor:
        """Get the world position of the sensor.

        For attached sensors, this computes `link_pos + transform_by_quat(offset_pos, link_quat)`.
        For static sensors, returns the initial position from sensor options.

        Returns
        -------
        pos : torch.Tensor
            World position of shape (num_envs, 3).
        """
        if not self.is_attached:
            pos = torch.tensor(self._options.sensor.pos_offset, dtype=gs.tc_float, device=self._env.device)
            pos = pos.unsqueeze(0).expand(self._env.num_envs, -1)
            return pos if envs_idx is None else pos[envs_idx]

        link = self._sensor.link
        # relative=False: world-frame link pose (pre-1.1.1 default) so the sensor pose is
        # composed in world frame. Genesis >=1.1.1 defaults link getters to the user frame.
        link_pos = link.get_pos(envs_idx, relative=False)  # (num_envs, 3)
        link_quat = link.get_quat(envs_idx, relative=False)  # (num_envs, 4) wxyz

        offset_pos = qd_to_torch(self._sensor._array.attachment_info.offsets_pos, transpose=True)[
            :, self._sensor.idx_local
        ]  # (B, 3)
        if envs_idx is not None:
            offset_pos = offset_pos[envs_idx]

        return link_pos + transform_by_quat(offset_pos, link_quat)

    def get_quat(self, envs_idx=None) -> torch.Tensor:
        """Get the world orientation of the sensor as a quaternion (wxyz).

        For attached sensors, this computes `quat_mul(link_quat, offset_quat)`.
        For static sensors, returns the initial orientation from sensor options.

        Returns
        -------
        quat : torch.Tensor
            World orientation quaternion (wxyz) of shape (num_envs, 4).
        """
        if not self.is_attached:
            quat_np = euler_to_quat([self._options.sensor.euler_offset])  # (1, 4)
            quat = torch.tensor(quat_np, dtype=gs.tc_float, device=self._env.device).reshape(4)
            quat = quat.unsqueeze(0).expand(self._env.num_envs, -1)
            return quat if envs_idx is None else quat[envs_idx]

        link = self._sensor.link
        # relative=False: world-frame link orientation (pre-1.1.1 default).
        link_quat = link.get_quat(envs_idx, relative=False)  # (num_envs, 4) wxyz

        offset_quat = qd_to_torch(self._sensor._array.attachment_info.offsets_quat, transpose=True)[
            :, self._sensor.idx_local
        ]  # (B, 4)
        if envs_idx is not None:
            offset_quat = offset_quat[envs_idx]

        return quat_mul(link_quat, offset_quat)

    def set_pos_offset(self, pos_offset, envs_idx=None):
        """Set the positional offset of the sensor relative to the attached link.

        Parameters
        ----------
        pos_offset : array-like
            Position offset (x, y, z) in link-local frame.
        envs_idx : array-like, optional
            Environment indices. If None, applies to all environments.
        """
        if not self.is_attached:
            raise RuntimeError("Cannot set position offset on a static (unattached) sensor.")
        self._sensor.set_pos_offset(pos_offset, envs_idx=envs_idx)

    def set_quat_offset(self, quat_offset, envs_idx=None):
        """Set the rotational offset of the sensor relative to the attached link.

        Parameters
        ----------
        quat_offset : array-like
            Quaternion offset (wxyz) in link-local frame.
        envs_idx : array-like, optional
            Environment indices. If None, applies to all environments.
        """
        if not self.is_attached:
            raise RuntimeError("Cannot set quaternion offset on a static (unattached) sensor.")
        self._sensor.set_quat_offset(quat_offset, envs_idx=envs_idx)

    def read(self, envs_idx=None) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Read current sensor data (with noise, delay, and other effects if configured).

        Parameters
        ----------
        envs_idx : array-like, optional
            Environment indices to read from. If None, reads from all environments.

        Returns
        -------
        sensor_data: torch.Tensor | tuple[torch.Tensor, ...]
            The sensor data with noise if configured. The return format depends on the sensor type.
        """
        return self._sensor.read(envs_idx=envs_idx)

    def read_ground_truth(self, envs_idx=None) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Read ground truth sensor data (without noise, delay, or other effects).

        Parameters
        ----------
        envs_idx : array-like, optional
            Environment indices to read from. If None, reads from all environments.

        Returns
        -------
        sensor_data: torch.Tensor | tuple[torch.Tensor, ...]
            Ground truth sensor data. The return format depends on the sensor type.
        """
        return self._sensor.read_ground_truth(envs_idx=envs_idx)

    @property
    def sensor(self):
        """Access the underlying Genesis sensor object."""
        return self._sensor

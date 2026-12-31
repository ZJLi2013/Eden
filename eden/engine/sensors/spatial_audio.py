# Portions Copyright 2026 the Tactile Genesis authors. Derived from Tactile Genesis
# (https://github.com/neuroagents-lab/tactile-genesis, commit 3023bcd), licensed under the Apache License,
# Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified by the Eden authors.
"""Airborne point microphone: the rendering stage of the audio pipeline.

Provenance
----------
Ported from ``neuroagents-lab/tactile-genesis`` @ ``3023bcd``
(``Genesis/genesis/engine/sensors/spatial_audio.py``), where it is a Genesis in-tree sensor reading a scene-level
``AudioManager``. Here it renders :class:`~eden.engine.sensors.audio.AudioContext` instead, which needs no
Genesis change; see :mod:`eden.engine.sensors.audio`.

Deviations from upstream: ``enable_occlusion`` is dropped (upstream declares it and never reads it);
``attenuation`` is a ``Literal`` rather than a free ``str`` whose typos fell back to ``inverse``; the sample
history lives on the context, not the microphone; and the link attachment goes through Genesis'
``LinkPoseSensorMixin`` / ``KinematicSensorArrayMixin``, so ``pos_offset`` is link-local and ``set_pos_offset`` works as on any other sensor.

Limitation: free-field propagation only — no occlusion, no reflections, no room response. A microphone behind a
wall hears the source as if the wall were not there.
"""

from typing import Literal

import genesis as gs
import torch
from genesis.engine.render_context import Points, Shape
from genesis.engine.sensors.base_sensor import (
    FieldSpec,
    KinematicSensorArrayMixin,
    LinkPoseSensorMixin,
    SimpleSensor,
    SimpleSensorArray,
)
from genesis.engine.state_change import StateChange
from genesis.options.sensors.options import KinematicSensorOptionsMixin, SimpleSensorOptions
from genesis.typing import PositiveFloat, PositiveInt
from genesis.utils.geom import transform_by_quat
from genesis.utils.misc import indices_to_mask, qd_to_torch
from pydantic import StrictBool

from eden.engine._surface import require_members
from eden.engine.sensors.audio import AudioContext

require_members(
    __name__,
    {
        SimpleSensorArray: (
            "_update_raw_data",
            "_get_field_specs",
            "reset",
            "build",
            "_update_markers",
        ),
        LinkPoseSensorMixin: ("set_pos_offset",),
        KinematicSensorArrayMixin: ("build",),
    },
)


class SpatialAudio(KinematicSensorOptionsMixin["SpatialAudioSensor"], SimpleSensorOptions["SpatialAudioSensor"]):
    """A mono point microphone that hears every audio source registered with the scene.

    ``read()`` returns ``(B, audio_substeps)``: this step's block of samples, one microphone signal per
    environment. Sources are summed with ``ref_distance``-referenced distance attenuation and delayed
    by ``distance / speed_of_sound`` through a fractional delay line.

    The microphone rides the link it is attached to (``attach_entity_name`` / ``attach_link_name`` on the enclosing
    eden ``SensorOptions``, or ``link.add_sensor(SpatialAudio(...))`` in Genesis), and stays fixed in the world at
    ``pos_offset`` when added as a static sensor.

    Parameters
    ----------
    pos_offset : array-like[float, float, float]
        Microphone position: in the link's frame when attached, world when static.
    euler_offset : array-like[float, float, float]
        Accepted for parity with other link-attached sensors; a mono point microphone has no direction, so it
        does not change what is heard.
    audio_substeps : int
        Samples rendered per physics step. Must match every source in the scene; the effective sample
        rate is ``audio_substeps / sim_dt``.
    speed_of_sound : float
        Propagation speed in m/s, setting the delay per meter. Default ``343.0`` (air, ~20 °C).
    ref_distance : float
        Distance in meters at which a source is heard at unit gain. Attenuation is clamped closer than
        this, so a source passing through the microphone stays finite. Default ``0.1``.
    attenuation : {'inverse', 'inverse_square'}
        Falloff with distance. ``'inverse'`` is ``ref/r`` (sound *pressure*, the physical free-field
        law and the usual choice); ``'inverse_square'`` is ``(ref/r)**2``, falling off faster.
    enable_doppler : bool
        Ramp delay and attenuation across each block from last step's value to this step's, which
        pitch-shifts a source in relative motion. Costs nothing extra; disable for a static rig.
    max_delay : float
        Longest propagation delay to keep history for, in seconds. Sources farther than
        ``max_delay * speed_of_sound`` are heard at that clamped delay rather than their true one.
        Sizes the delay line, so raise it only as far as the scene needs. Default ``0.03`` (~10 m).

    Examples
    --------
    A microphone on a robot's head, hearing its own motors:

    >>> from eden.options import SensorOptions
    >>> from eden.engine.sensors.spatial_audio import SpatialAudio
    >>> mic = SensorOptions(
    ...     sensor=SpatialAudio(audio_substeps=20, ref_distance=0.2),
    ...     attach_entity_name="robot",
    ...     attach_link_name="head_link",
    ... )
    """

    audio_substeps: PositiveInt = 20
    speed_of_sound: PositiveFloat = 343.0
    ref_distance: PositiveFloat = 0.1
    attenuation: Literal["inverse", "inverse_square"] = "inverse"
    enable_doppler: StrictBool = True
    max_delay: PositiveFloat = 0.03


class SpatialAudioSensorArray(KinematicSensorArrayMixin, SimpleSensorArray[SpatialAudio, torch.Tensor]):
    """Array of all :class:`SpatialAudioSensor` instances, batched so one pass renders them all."""

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self._context: AudioContext = self._manager.get_context(AudioContext)
        # A microphone alone in the scene is valid (it renders silence), so activate rather than register.
        self._context.activate()

        K = self._sensors[0].options.audio_substeps
        for sensor in self._sensors:
            self._context.require_audio_substeps(sensor.options.audio_substeps, type(sensor.options).__name__)
            dt_sub = self._sim.dt / sensor.options.audio_substeps
            delay_samples = int(sensor.options.max_delay / dt_sub) + 2
            self._context.require_history(sensor.options.audio_substeps + delay_samples)

        self._speed_of_sound = torch.tensor(
            [s.options.speed_of_sound for s in self._sensors], dtype=gs.tc_float, device=gs.device
        )
        self._ref_distance = torch.tensor(
            [s.options.ref_distance for s in self._sensors], dtype=gs.tc_float, device=gs.device
        )
        self._inverse_square = torch.tensor(
            [s.options.attenuation == "inverse_square" for s in self._sensors], dtype=torch.bool, device=gs.device
        )
        self._doppler = torch.tensor(
            [s.options.enable_doppler for s in self._sensors], dtype=torch.bool, device=gs.device
        )
        self._ramp = (torch.arange(1, K + 1, device=gs.device, dtype=gs.tc_float) / K).view(1, 1, 1, K)
        self._age = torch.arange(K - 1, -1, -1, device=gs.device, dtype=gs.tc_float).view(1, 1, 1, K)
        self._prev_dist = torch.zeros((0, 0, 0), dtype=gs.tc_float, device=gs.device)
        self._last_render: int = 0

    def _get_field_specs(self, sensor: "SpatialAudioSensor") -> FieldSpec:
        return FieldSpec((sensor.options.audio_substeps,), dtype=gs.tc_float)

    def reset(self, envs_idx=None) -> None:
        """Clear the Doppler history so a reset environment renders no spurious pitch sweep."""
        super().reset(envs_idx)
        if self._prev_dist.numel() > 0:
            self._prev_dist[indices_to_mask(envs_idx)] = 0.0

    def _listener_positions(self) -> torch.Tensor:
        """``(B, n_listeners, 3)`` world position of every microphone."""
        pos = qd_to_torch(self.attachment_info.offsets_pos, transpose=True).clone()
        for group in self.solver_groups:
            links_pos = group.solver.get_links_pos(links_idx=group.links_idx)
            links_quat = group.solver.get_links_quat(links_idx=group.links_idx)
            if group.solver.n_envs == 0:
                links_pos, links_quat = links_pos[None], links_quat[None]
            cols = group.sensor_cols.long()
            pos[:, cols] = links_pos + transform_by_quat(pos[:, cols], links_quat)
        return pos

    def _update_raw_data(self, raw_data: torch.Tensor) -> None:
        """Render every registered source into every listener's block for this step."""
        n_blocks = self._context.blocks_since(self._last_render, SpatialAudio.__name__)
        self._last_render = self._context.n_updates

        src_hist = self._context.src_hist
        # Nothing radiating (no sources registered, or none with emission points): the mic is silent.
        if src_hist.numel() == 0:
            raw_data.zero_()
            return
        K = self._context.audio_substeps
        B, n_src, H = src_hist.shape
        n_listeners = self.n_sensors

        # The source count is only final once every source has registered, so the Doppler history is
        # sized on first use rather than at build.
        if self._prev_dist.shape != (B, n_listeners, n_src):
            self._prev_dist = torch.zeros((B, n_listeners, n_src), dtype=gs.tc_float, device=gs.device)

        listener_pos = self._listener_positions()  # (B, nL, 3)
        src_pos = self._context.source_positions()  # (B, n_src, 3)
        r = (listener_pos[:, :, None, :] - src_pos[:, None, :, :]).norm(dim=-1)  # (B, nL, n_src)

        hold = (self._prev_dist <= 0) | ~self._doppler.view(1, -1, 1)
        r_start = torch.where(hold, r, r - (r - self._prev_dist) / max(n_blocks, 1))
        self._prev_dist.copy_(r)

        ref = self._ref_distance.view(1, -1, 1)
        inverse_square = self._inverse_square.view(1, -1, 1)
        samples_per_meter = 1.0 / (self._speed_of_sound.view(1, -1, 1) * (self._sim.dt / K))
        # The oldest sample a block may read is its own oldest plus the delay, which must stay inside the ring.
        max_delay = float(H - K - 1)

        def gain_and_delay(dist):
            gain = ref / dist.clamp(min=ref)
            return torch.where(inverse_square, gain * gain, gain), (dist * samples_per_meter).clamp(max=max_delay)

        gain_start, delay_start = gain_and_delay(r_start)
        gain_end, delay_end = gain_and_delay(r)
        delay_k = torch.lerp(delay_start[..., None], delay_end[..., None], self._ramp)  # (B, nL, n_src, K)
        gain_k = torch.lerp(gain_start[..., None], gain_end[..., None], self._ramp)

        # Fractional age of what block sample k hears, mapped onto the ring with linear interpolation.
        age_k = self._age + delay_k
        age_floor = age_k.floor()
        frac = age_k - age_floor
        newer = (self._context.hist_newest - age_floor.long()) % H
        hist = src_hist[:, None, :, :].expand(B, n_listeners, n_src, H)  # broadcast over listeners
        sample = torch.lerp(hist.gather(3, newer), hist.gather(3, (newer - 1) % H), frac)

        out = (gain_k * sample).sum(dim=2)  # (B, nL, K)
        raw_data.copy_(out)

    def _update_markers(self, markers: tuple[Shape, ...], envs_idx: torch.Tensor | None) -> tuple[Points, ...]:
        """A sphere at each debug microphone whose radius grows with the loudness of the last block."""
        debug_idx = self._debug_sensors_idx
        rows = 0 if envs_idx is None else envs_idx
        env_sel = slice(None) if envs_idx is None else envs_idx
        listener_pos = self._listener_positions()
        invalidated_by = {group.solver: (StateChange.GEOMETRY,) for group in self.solver_groups}
        out: list[Points] = []
        for k, i_s in enumerate(debug_idx):
            sensor = self._sensors[i_s]
            amp = float(sensor.read(envs_idx).abs().max())
            pos = (
                markers[k].pos
                if k < len(markers)
                else torch.zeros((self.n_envs_, 1, 3), dtype=gs.tc_float, device=gs.device)
            )
            pos[env_sel] = listener_pos[rows, i_s][..., None, :]
            out.append(
                Points(
                    pos,
                    0.02 + min(amp, 1.0) * 0.05,
                    (0.2, 0.6, 1.0, 0.6),
                    is_active=torch.ones(pos.shape[:-1], dtype=gs.tc_bool, device=gs.device),
                    invalidated_by={**invalidated_by, self: (StateChange.MODEL,)},
                )
            )
        return tuple(out)


class SpatialAudioSensor(LinkPoseSensorMixin, SimpleSensor[SpatialAudio, SpatialAudioSensorArray]):
    """Renders :class:`~eden.engine.sensors.audio.AudioContext` into one microphone signal per listener.

    For each (listener, source) pair the current distance gives an attenuation and a delay in samples;
    the delay indexes the per-source sample history with linear interpolation between the two
    straddling samples, and the results are summed over sources. Interpolating the delay across the
    block from its value one simulation step ago to its current one is what produces Doppler: a shrinking
    delay reads the history faster than real time, raising the pitch.
    """

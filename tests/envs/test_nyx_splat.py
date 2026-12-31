"""``eden.envs.nyx_splat``: Nyx cameras get a camera profile carrying the tone mapper, the field of view and the exposure.

gs-nyx-plugin >= 0.1.7 reads optics and colour management from a profile file instead of ``NyxCameraOptions``. These
tests read back the profiles Eden writes with the Nyx SDK itself. Rendering needs CUDA and Vulkan, which the suite does
not have, so what the renderer does with a profile is outside them.
"""

from __future__ import annotations

import math
import os
import tempfile

import numpy as np
import pytest
import torch

pytest.importorskip("gs_nyx_plugin")

from gs_nyx import nyx_py_sdk as nps
from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions

from eden.envs.base import env_class_for_config
from eden.envs.nyx_splat import NyxSplatEnvBase, write_nyx_camera_profile
from eden.options import BoxOptions, EntityOptions, EnvOptions, SceneOptions
from eden.options.camera import CameraOptions, CamerasOptions
from eden.options.materials import RigidMaterialOptions
from eden.options.splat import NyxSplatOptions, PCDOptions
from eden.utils.configs import EdenConfig, EdenNyxSplatConfig


@pytest.fixture(autouse=True)
def _private_temp_dir(tmp_path, monkeypatch):
    """Profiles are cached across processes in the temp dir; a test must never read one an earlier run wrote."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _read(path: str) -> nps.CameraProfileAsset:
    profile = nps.CameraProfileAsset()
    assert nps.import_camera_profile_file(path, profile), path
    return profile


def _exposure(profile: nps.CameraProfileAsset) -> float:
    """The radiance-to-pixel scale of a saturation-based camera: 2^EC / (1.2 * 2^EV100)."""
    exposure = profile.sensor.exposure
    f_stops = profile.lens.aperture.apertureFStops
    ev100 = math.log2(f_stops * f_stops / exposure.shutterSpeed * 100.0 / exposure.iso)
    return 2.0**exposure.exposureCompensation / (1.2 * 2.0**ev100)


def test_a_profile_carries_the_tone_mapper_and_field_of_view():
    profile = _read(write_nyx_camera_profile(47.5, "Neutral"))
    assert profile.colorManagement.toneMapper == nps.EToneMapper.Neutral
    assert math.degrees(profile.fov_y()) == pytest.approx(47.5, abs=1e-4)


def test_a_profile_renders_at_unit_exposure_by_default():
    """The plugin's own default camera (ISO 32000, 1/24 s, f/4) shows radiance at 1/1.44; the profile undoes that."""
    assert _exposure(_read(write_nyx_camera_profile(60.0, "Off"))) == pytest.approx(1.0, rel=1e-5)


def test_exposure_compensation_is_in_ev_on_top_of_unit_exposure():
    assert _exposure(_read(write_nyx_camera_profile(60.0, "Off", exposure_compensation=1.0))) == pytest.approx(
        2.0, rel=1e-5
    )


def test_equal_settings_share_one_profile_file():
    assert write_nyx_camera_profile(60.0, "Reinhard") == write_nyx_camera_profile(60.0, "Reinhard")
    assert write_nyx_camera_profile(60.0, "Reinhard") != write_nyx_camera_profile(60.0, "Neutral")


def test_profiles_are_cached_per_user():
    """A shared node's temp dir is shared by users, and a folder one of them created is not writable by the next."""
    assert os.path.basename(os.path.dirname(write_nyx_camera_profile(60.0, "Off"))).endswith(f"_{os.getuid()}")


def test_a_gs_nyx_upgrade_does_not_reuse_an_older_sdks_profile(monkeypatch):
    """The cache is keyed by the inputs, not the bytes; the SDK's defaults and file format change with its version."""
    import importlib.metadata

    before = write_nyx_camera_profile(60.0, "Off")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "999.0.0")
    assert write_nyx_camera_profile(60.0, "Off") != before


def test_a_profile_the_sdk_fails_to_write_raises(tmp_path):
    """The SDK's export returns None and raises nothing on failure; a missing profile must not surface later."""
    (tmp_path / f"eden_nyx_camera_profiles_{os.getuid()}").mkdir(mode=0o500)
    if os.access(tmp_path / f"eden_nyx_camera_profiles_{os.getuid()}", os.W_OK):
        pytest.skip("running with permissions that ignore the read-only bit")
    with pytest.raises(RuntimeError, match="wrote no camera profile"):
        write_nyx_camera_profile(60.0, "Off")


def _construct(splat_options: NyxSplatOptions, **cameras: CameraOptions):
    config = EdenNyxSplatConfig(
        env_options=EnvOptions(num_envs=1),
        scene_options=SceneOptions(box=BoxOptions(size=(0.2, 0.2, 0.2))),
        splat_options=splat_options,
        cameras_options=CamerasOptions(**cameras),
    )
    return env_class_for_config(config).from_config(config, show_viewer=False)  # construction only; no build


def _offset_root_config(tmp_path, num_envs: int, **cameras: CameraOptions) -> EdenNyxSplatConfig:
    """A floating body whose root sits 0.8 m up in its file, as the G1 pelvis does, held still by gravity
    compensation, so the pose scene.build() leaves differs from its default root pose.
    """
    body = tmp_path / "offset_root.xml"
    body.write_text(
        '<mujoco model="offset_root"><worldbody><body name="root" pos="0 0 0.8"><freejoint/>'
        '<geom type="box" size="0.1 0.1 0.1"/></body></worldbody></mujoco>'
    )
    return EdenNyxSplatConfig(
        env_options=EnvOptions(num_envs=num_envs),
        scene_options=SceneOptions(
            body=EntityOptions(
                file=str(body),
                default_root_pos=(0.0, 0.0, 0.5),
                material=RigidMaterialOptions(gravity_compensation=1.0),
            )
        ),
        splat_options=NyxSplatOptions(),
        cameras_options=CamerasOptions(**cameras),
    )


FOLLOW = CameraOptions(
    cam_pos=(1.5, 0.0, 1.0), cam_lookat=(0.0, 0.0, 0.4), cam_resolution=(64, 48), follow_entity_name="body"
)


def test_a_following_camera_keeps_cam_pos_from_the_default_root_pose_and_moves_with_its_entity(tmp_path):
    """Eden moves the Nyx sensor through update_camera_pose(); the pose it writes is the one the renderer reads."""
    config = _offset_root_config(tmp_path, 1, rec=FOLLOW)
    env = env_class_for_config(config).from_config(config, show_viewer=False)
    try:
        env.build()
        camera, body = env.cameras["rec"], env.entities["body"]
        camera.render_rgb()
        np.testing.assert_allclose(camera.sensor._options.pos, FOLLOW.cam_pos, atol=1e-4)
        np.testing.assert_allclose(camera.sensor._options.lookat, FOLLOW.cam_lookat, atol=1e-4)

        moved = body.get_pos(relative=False) + torch.tensor([[1.0, -0.5, 0.25]], device=env.device)
        body.set_pos(moved)
        env.step()
        camera.render_rgb()
        torch.testing.assert_close(body.get_pos(relative=False), moved, atol=1e-4, rtol=0)  # it stays where it is put
        np.testing.assert_allclose(camera.sensor._options.pos, (2.5, -0.5, 1.25), atol=1e-4)
        np.testing.assert_allclose(camera.sensor._options.lookat, (1.0, -0.5, 0.65), atol=1e-4)
    finally:
        env.destroy()


def test_a_following_camera_over_several_envs_is_refused_at_build(tmp_path):
    """update_camera_pose() gives every env one pose, so env 1 would be framed from env 0's position."""
    config = _offset_root_config(tmp_path, 2, rec=FOLLOW)
    env = env_class_for_config(config).from_config(config, show_viewer=False)
    try:
        with pytest.raises(
            ValueError, match=r"(?s)Camera 'rec' follows 'body'.*num_envs=2.*Fix: follow with num_envs=1"
        ):
            env.build()
    finally:
        env.destroy()


def test_the_recording_camera_follows_like_every_configs():
    assert EdenNyxSplatConfig().recording_camera() == EdenConfig().recording_camera()


def test_env_cameras_get_a_profile_with_the_fov_their_intrinsics_resolve_to():
    """The profile owns the optics, so it must carry the camera's own field of view.

    Here that is the one ``cam_intrinsic`` implies: the camera ignores ``cam_fov``, and so must the profile.
    """
    intrinsic = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    env = _construct(
        NyxSplatOptions(tone_mapper="Neutral", exposure_compensation=0.5),
        main=CameraOptions(cam_pos=(1.0, 0.0, 0.5), cam_lookat=(0.0, 0.0, 0.0), cam_fov=90.0, cam_intrinsic=intrinsic),
    )
    try:
        camera = env.cameras["main"]
        profile = _read(camera.options.sensor_options.camera_profile)
        assert math.degrees(profile.fov_y()) == pytest.approx(camera.cam_fov, abs=1e-4)
        assert camera.cam_fov == pytest.approx(math.degrees(2 * math.atan(120.0 / 300.0)))
        assert profile.colorManagement.toneMapper == nps.EToneMapper.Neutral
        assert _exposure(profile) == pytest.approx(2.0**0.5, rel=1e-5)
    finally:
        env.destroy()


def test_a_camera_with_its_own_nyx_options_gets_the_env_profile():
    """Without one the plugin falls back to Reinhard 0.53 EV darker, unlike every other camera in the env."""
    camera = CameraOptions(cam_pos=(1.0, 0.0, 0.5), cam_lookat=(0.0, 0.0, 0.0), cam_fov=40.0)
    env = _construct(
        NyxSplatOptions(tone_mapper="Neutral", exposure_compensation=0.5),
        default_fov=camera.model_copy(update={"sensor_options": NyxCameraOptions(spp=4)}),
        own_fov=camera.model_copy(update={"sensor_options": NyxCameraOptions(spp=4, fov=70.0)}),
    )
    try:
        for name, fov in (("default_fov", 40.0), ("own_fov", 70.0)):
            sensor = env.cameras[name].options.sensor_options
            profile = _read(sensor.camera_profile)
            assert profile.colorManagement.toneMapper == nps.EToneMapper.Neutral, name
            assert _exposure(profile) == pytest.approx(2.0**0.5, rel=1e-5), name
            assert math.degrees(profile.fov_y()) == pytest.approx(fov, abs=1e-4), name
            assert sensor.spp == 4, name
    finally:
        env.destroy()


def test_a_camera_that_brings_its_own_profile_keeps_it():
    own = write_nyx_camera_profile(30.0, "Reinhard")
    camera = CameraOptions(
        cam_pos=(1.0, 0.0, 0.5), cam_lookat=(0.0, 0.0, 0.0), sensor_options=NyxCameraOptions(camera_profile=own)
    )
    env = _construct(NyxSplatOptions(tone_mapper="Neutral"), main=camera)
    try:
        assert env.cameras["main"].options.sensor_options.camera_profile == own
    finally:
        env.destroy()


def test_a_splat_light_field_carries_its_multiplier_in_the_tint(tmp_path):
    """No gs-nyx release has `LightFieldAsset.multiplier`, so setting it raised and no splat scene could build."""
    splat = tmp_path / "splat.spz"  # not a .ply, so no SH-3 conversion reads the empty file
    splat.touch()
    pcd = PCDOptions(path=str(splat), multiplier=2.5, tint=(1.0, 0.8, 0.4))

    (light_field,) = NyxSplatEnvBase._build_light_fields({"splat": pcd})

    tint = light_field.tint
    assert (tint.x, tint.y, tint.z) == pytest.approx((2.5, 2.0, 1.0))


def test_user_nyx_camera_options_are_not_mutated_by_env_construction(tmp_path):
    splat = tmp_path / "splat.spz"
    splat.touch()
    env_map = NyxSplatEnvBase._default_constant_env_map_uri(0.5)
    sensor_opts = NyxCameraOptions(spp=4)
    camera = CameraOptions(cam_pos=(1.0, 0.0, 0.5), cam_lookat=(0.0, 0.0, 0.0), sensor_options=sensor_opts)
    env = _construct(
        NyxSplatOptions(tone_mapper="Neutral", env_map_paths=[env_map], bg=PCDOptions(path=str(splat))),
        main=camera,
    )
    try:
        assert sensor_opts.env_maps == ()
        assert sensor_opts.light_fields == ()
        assert len(env.cameras["main"].options.sensor_options.env_maps) == 1
        assert len(env.cameras["main"].options.sensor_options.light_fields) == 1
    finally:
        env.destroy()


def test_default_constant_env_map_is_cached_per_user():
    path = NyxSplatEnvBase._default_constant_env_map_uri(0.5)
    assert os.path.isfile(path)
    if hasattr(os, "getuid"):
        assert os.path.basename(os.path.dirname(path)).endswith(f"_{os.getuid()}")

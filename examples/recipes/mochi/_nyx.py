"""Teach the Nyx plugin about the Mochi solver (not a runnable example).

``gs_nyx_plugin`` draws Genesis' own solvers: it reads the visual geoms of ``scene.rigid_solver`` and the deformable
meshes of the FEM / PBD / MPM / SPH solvers, each through the solver's render context
(``solver.render_context.get_shapes()``). A Mochi scene is all-Mochi: every body, rigid or soft, belongs to the
MochiSolver Eden hosts (``find_mochi_solver(scene)``), and the rigid solver holds nothing. Without this module the
plugin exports the scene at its *morph* poses and never updates it, so the render comes out as a still frame of the
initial configuration, with no error anywhere.

The MochiSolver's render context (``MochiScopedRenderContext``) already returns shapes of the kinds the plugin reads:

* First, a ``StaticMeshBatch`` of its visual geoms, posed by their link as the rigid solver's are. The MochiSolver
  derives from ``KinematicSolver``, so it also carries the ``n_vgeoms`` / ``vgeoms`` the plugin reads off the rigid
  solver, and it only has to be handed that solver instead.
* Then a ``DynamicMesh`` per visual geom of each deformable body. Each one views the render vertices of the whole
  solver through ``verts_idx``, as an FEM mesh views the simulated vertices of the FEM solver, so the deformable
  bodies fit the plugin's FEM section behind a view that lists the soft entities and returns their surfaces.

Mochi rigid bodies are ``RigidEntity`` subclasses, so they already sort into the exporter's rigid group and export the
way any rigid entity does, except that the bridge sends a Mochi URDF down the per-vgeom path instead of the sub-scene
one. The sub-scene hands Nyx the source URDF to load for itself, which means the entity's material override never
reaches the meshes inside it and every link Genesis merged is one Nyx cannot place. Per vgeom, each visual geom is its
own instance carrying its own material, placed from the pose the solver reports, which is the path the plugin already
uses for an MJCF.

This is a shim over plugin internals, written against ``gs-nyx-plugin`` 0.2.1. It belongs upstream in
``nyx-for-genesis`` once the plugin learns about the Mochi solver. Call :func:`install` once, after ``eden.init()``
and before the scene is built.
"""

import os

import genesis as gs
import numpy as np
from genesis.engine.render_context import DynamicMesh

from eden.engine.solvers.mochi.hosting import find_mochi_solver
from eden.engine.solvers.mochi.mochi_soft_entity import MochiSoftEntity
from eden.engine.solvers.mochi.mochi_solver import MochiSolver
from eden.engine.solvers.mochi.morphs import Rod
from eden.utils.misc import get_cache_dir


class _MochiSoftRenderContext:
    """The surfaces of some of the Mochi solver's deformable bodies, read from its render context.

    The solver's render context returns the ``StaticMeshBatch`` of its visual geoms alongside the deformable surfaces,
    and a surface for every soft body. The FEM view needs the surfaces of the entities it lists alone, in their order,
    so the shapes are picked by the entity their segmentation keys name.
    """

    def __init__(self, render_context, entities):
        self._context = render_context
        self._entities_idx = {entity.idx for entity in entities}

    def get_shapes(self, envs_idx=None, **kwargs):
        return tuple(
            shape
            for shape in self._context.get_shapes(envs_idx, **kwargs)
            if isinstance(shape, DynamicMesh)
            and shape.seg_keys is not None
            and shape.seg_keys.entity in self._entities_idx
        )


class _MochiSoftSolver:
    """``FEMSolver``-shaped view of the Mochi solver's drawn deformable bodies.

    Exposes only what ``NyxPyRenderer`` reads off ``scene.fem_solver``: whether it is active, the entity list (their
    render-vertex and render-face counts size the FEM section of the shared deformable buffer, and their order lays
    out the reference table), and a render context returning their surfaces in that order.

    The list leaves out a soft body with ``morph.visualization=False``. The exporter writes no instance for one, so
    if the renderer counted it, its vertices would sit in the shared buffer with no instance to draw them and its
    reference would carry no UUID.
    """

    def __init__(self, mochi_solver):
        self._entities = [entity for entity in mochi_solver.soft_entities if entity.morph.visualization]
        self.render_context = _MochiSoftRenderContext(mochi_solver.render_context, self._entities)
        self._check_surfaces()

    @property
    def is_active(self):
        return bool(self._entities)

    @property
    def entities(self):
        return self._entities

    def _check_surfaces(self):
        """Raise unless the surfaces add up to the counts the plugin sizes the FEM section from.

        The plugin lays out the section by the entities' ``n_vverts`` / ``n_vfaces`` and fills it from the surfaces,
        one per visual geom in entity order. A surface missing from the selection, or one too many, would not raise
        anywhere in the plugin: every body after it would just render scrambled.
        """
        meshes = self.render_context.get_shapes(reconstruct_surfaces=False)
        got = (
            [mesh.seg_keys.entity for mesh in meshes],
            sum(len(mesh.verts_idx) for mesh in meshes),
            sum(len(mesh.faces) for mesh in meshes),
        )
        expected = (
            [entity.idx for entity in self._entities for _ in entity.vgeoms],
            sum(entity.n_vverts for entity in self._entities),
            sum(entity.n_vfaces for entity in self._entities),
        )
        if got != expected:
            names = [entity.name for entity in self._entities]
            raise RuntimeError(
                f"The Mochi Nyx bridge (examples/recipes/mochi/_nyx.py) expected one surface per visual geom of the "
                f"drawn soft entities {names}: entity indices {expected[0]}, {expected[1]} vertices and {expected[2]} "
                f"triangles. The MochiSolver's render context gave entity indices {got[0]}, {got[1]} vertices and "
                f"{got[2]} triangles, which Nyx would draw scrambled. Bring `_MochiSoftRenderContext.get_shapes` in "
                "line with the shapes `MochiScopedRenderContext.build` makes (eden/engine/solvers/mochi/"
                "mochi_solver.py) rather than removing this check."
            )


class _MochiScene:
    """``scene`` proxy handing the plugin the Mochi solver wherever it asks for a rigid / FEM one.

    Both the exporter and the renderer take the scene as their first constructor argument and reach
    the solvers through it, so substituting one object covers every read.
    """

    def __init__(self, scene):
        object.__setattr__(self, "_scene", scene)
        object.__setattr__(self, "mochi_solver", find_mochi_solver(scene))
        object.__setattr__(self, "_soft", _MochiSoftSolver(self.mochi_solver))

    def __getattr__(self, name):
        if name == "rigid_solver":
            return self.mochi_solver
        if name == "fem_solver":
            return self._soft
        return getattr(self._scene, name)


def constant_env_map(brightness: float, multiplier: float = 1.0):
    """A uniform-colour Nyx environment map: the scene's ambient term, and its background.

    Nyx's env-map slot wants a Radiance ``.hdr`` — hand it Genesis' own ``indoor_bright.png`` and it
    takes the asset without a word, then renders its built-in sky instead. Eden already caches a
    constant-colour ``.hdr`` for its Nyx splat renderer, which is exactly this; reuse the encoder
    rather than keeping a second copy of it here.

    Parameters
    ----------
    brightness : float
        Radiance of every texel, in [0, 1]. Around 0.25 reads as a soft studio fill; 0.0 is a black
        background lit by the explicit lights alone.
    multiplier : float, optional
        Scale Nyx applies to the map on top of ``brightness``.
    """
    from gs_nyx import nyx_py_sdk as nps

    from eden.envs.nyx_splat import NyxSplatEnvBase

    env_map = nps.EnvironmentMapAsset()
    env_map.texture = NyxSplatEnvBase._default_constant_env_map_uri(brightness)
    env_map.multiplier = multiplier
    return env_map


def studio_env_map(path: str | None = None, width: int = 1024, height: int = 512):
    """Write a studio panorama as a Radiance ``.hdr``, and return it as a Nyx environment map.

    The panorama is longitude-latitude, top row up. It has a dark floor, a charcoal backdrop rising to a
    lighter band at the horizon, and two softboxes high overhead, a bright key and a dimmer fill. Only the
    backdrop shows behind the scene. The softboxes show up as reflections in glossy surfaces instead.
    The map sits at infinity, so the same one suits a millimetre-scale scene and a metre-scale one.

    Parameters
    ----------
    path : str, optional
        Where the ``.hdr`` is written: by default ``studio_<width>x<height>.hdr`` in Eden's cache, rewritten on every
        call (a few megabytes, and it follows this code).
    width : int
        Panorama width in texels (twice the height).
    height : int
        Panorama height in texels.

    Returns
    -------
    gs_nyx.nyx_py_sdk.EnvironmentMapAsset
        The map, at a unit multiplier.
    """
    from gs_nyx import nyx_py_sdk as nps

    # Imported for its side effect: without it, assigning `EnvironmentMapAsset.texture` segfaults in the SDK
    # (gs-nyx 0.1.6, deterministically). `constant_env_map` survives only because it imports this too.
    import eden.envs.nyx_splat  # noqa: F401

    if path is None:
        path = os.path.join(get_cache_dir("nyx"), f"studio_{width}x{height}.hdr")

    lon = (np.arange(width) + 0.5) / width * 2.0 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(height) + 0.5) / height * np.pi
    lon, lat = np.meshgrid(lon, lat)

    backdrop = 0.012 + 0.05 * np.exp(-((lat / 0.22) ** 2))  # a soft glow at the horizon
    radiance = np.where(lat < 0.0, 0.010, backdrop)[..., None] * np.array([1.0, 1.0, 1.05])

    def softbox(lon0, lat0, half_lon, half_lat, value, tint):
        # A rounded rectangle on the sphere, its edge feathered over a few texels.
        d = np.maximum(np.abs(np.angle(np.exp(1j * (lon - lon0)))) / half_lon, np.abs(lat - lat0) / half_lat)
        return np.clip((1.0 - d) * 12.0, 0.0, 1.0)[..., None] * value * np.array(tint)

    radiance = radiance + softbox(-0.6, 0.85, 0.55, 0.22, 10.0, (1.0, 0.97, 0.92))
    radiance = radiance + softbox(2.3, 0.70, 0.35, 0.18, 4.0, (0.85, 0.92, 1.0))
    _write_hdr(path, radiance.astype(np.float32))

    env_map = nps.EnvironmentMapAsset()
    env_map.texture = path
    env_map.multiplier = 1.0
    return env_map


def _write_hdr(path: str, rgb: np.ndarray) -> None:
    """Encode ``(H, W, 3)`` linear radiance as an uncompressed (flat) Radiance RGBE file."""
    peak = rgb.max(axis=-1)
    mantissa, exponent = np.frexp(peak)
    scale = np.where(peak > 1e-32, mantissa * 256.0 / np.maximum(peak, 1e-32), 0.0)
    rgbe = np.zeros((*rgb.shape[:2], 4), dtype=np.uint8)
    rgbe[..., :3] = np.clip(rgb * scale[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(peak > 1e-32, exponent + 128, 0).astype(np.uint8)
    # A flat scanline must not open with (2, 2): a reader takes that as the start of a run-length one.
    rgbe[:, 0, 0] = np.where((rgbe[:, 0, 0] == 2) & (rgbe[:, 0, 1] == 2), 3, rgbe[:, 0, 0])
    height, width = rgb.shape[:2]
    # Written beside the target and renamed over it, so a concurrent run never reads half a file.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n".encode())
        f.write(rgbe.tobytes())
    os.replace(tmp, path)


def install():
    """Patch ``gs_nyx_plugin`` in place so a Mochi scene renders, and animates, under Nyx."""
    from gs_nyx_plugin import nyx_entity_utils, nyx_renderer, nyx_scene_exporter, nyx_scene_utils

    if getattr(nyx_renderer, "_eden_mochi_bridge", False):
        return

    # The exporter and the renderer call these helpers through their module (`entity_utils.is_fem(...)`), and so do
    # the helpers that build on them (`is_dynamic_mesh`), so patching the module attribute reaches every caller.

    # A Mochi deformable body is a dynamic mesh, exported, counted and indexed exactly where an FEM body is.
    is_fem = nyx_entity_utils.is_fem
    nyx_entity_utils.is_fem = lambda entity: is_fem(entity) or isinstance(entity, MochiSoftEntity)

    # Export a Mochi deformable on its own account, not on its morph's. The stock test admits a deformable only when
    # its morph is a file mesh or a primitive, which covers a solid or a shell but not a rod: `Rod` is a polyline and
    # inherits `Morph` alone. An unexported entity is dropped silently and then surfaces as a `TypeError` on a None
    # UUID, deep in the renderer's reference table, naming nothing.
    is_exportable = nyx_entity_utils.is_exportable
    nyx_entity_utils.is_exportable = lambda entity: (
        (entity.morph.visualization and isinstance(entity, MochiSoftEntity)) or is_exportable(entity)
    )

    # Send a Mochi URDF down the per-vgeom path, and address its visual geoms by the names its instances get there.
    should_export_at_geom_level = nyx_entity_utils.should_export_at_geom_level
    nyx_entity_utils.should_export_at_geom_level = lambda entity: (
        _is_mochi_urdf(entity) or should_export_at_geom_level(entity)
    )
    node_name = nyx_scene_utils.node_name
    nyx_scene_utils.node_name = lambda vgeom: (
        _vgeom_node_name(vgeom) if _is_mochi_urdf(vgeom.entity) else node_name(vgeom)
    )
    nyx_scene_exporter.NyxSceneExporter._build_vgeom_instances = _name_urdf_vgeom_instances(
        nyx_scene_exporter.NyxSceneExporter._build_vgeom_instances
    )

    nyx_scene_exporter.NyxSceneExporter._build_entity_instance = _smooth_rods(
        nyx_scene_exporter.NyxSceneExporter._build_entity_instance
    )
    nyx_scene_exporter.NyxSceneExporter.__init__ = _hand_over_mochi_scene(nyx_scene_exporter.NyxSceneExporter.__init__)
    nyx_renderer.NyxPyRenderer.__init__ = _hand_over_mochi_scene(nyx_renderer.NyxPyRenderer.__init__)
    nyx_renderer.NyxPyRenderer._upload_static_deformable_data = _zero_soft_uvs(
        nyx_renderer.NyxPyRenderer._upload_static_deformable_data
    )
    nyx_renderer._eden_mochi_bridge = True


def _is_mochi_urdf(entity) -> bool:
    return isinstance(entity.morph, gs.morphs.URDF) and isinstance(entity.solver, MochiSolver)


def _hand_over_mochi_scene(init):
    """Construct the exporter or the renderer of a Mochi scene on the scene proxy, and of any other on the scene."""

    def wrapper(self, scene, *args, **kwargs):
        if find_mochi_solver(scene) is not None:
            scene = _MochiScene(scene)
        return init(self, scene, *args, **kwargs)

    return wrapper


def _zero_soft_uvs(upload_static_deformable_data):
    """Zero the UVs of the soft bodies' section before the plugin uploads the UVs of the surfaces that carry some.

    The plugin writes UVs only for a surface that has them, and leaves the rest of the section as Nyx allocated it,
    which the plugin does not document as zeroed. A textured material on a soft surface without UVs then samples
    the texture at zero rather than at whatever the buffer held.
    """

    def wrapper(self):
        if isinstance(self._scene, _MochiScene) and self._num_fem_verts > 0:
            self._deformable_uvs_backend[: self._num_fem_verts].zero_()
        return upload_static_deformable_data(self)

    return wrapper


def _smooth_rods(build_entity_instance):
    """Shade a rod's tube with interpolated normals, not one flat normal per facet.

    The plugin smooths only the meshes it reconstructs from MPM / SPH particles; every other dynamic mesh
    renders faceted. A rod's tube is a smooth surface tessellated coarsely around its circumference
    (``n_cross_section_segments``), so faceted it reads as a twisted prism.
    """

    def wrapper(self, entity, instance_idx):
        end = build_entity_instance(self, entity, instance_idx)
        if isinstance(entity.morph, Rod):
            instance = self._scene_asset.get_instance(instance_idx)
            instance.smooth = True
            self._scene_asset.set_instance(instance_idx, instance)
        return end

    return wrapper


def _vgeom_node_name(vgeom) -> str:
    """The plugin's own per-vgeom node name: the owning link, then the vgeom's place within it."""
    return f"{vgeom.link.name}_{vgeom.link.vgeoms.index(vgeom)}"


def _name_urdf_vgeom_instances(build_vgeom_instances):
    """Name a Mochi URDF's vgeom instances, and re-export their meshes bare. Both are MJCF-only upstream.

    Nyx loads a mesh asset's own embedded materials in preference to the instance's override, so a
    visual geom pointing at its source ``.gltf`` renders with whatever that file says, which for a
    texture Nyx cannot decode is black, whatever the entity's surface asked for. Re-exported the way
    the plugin already re-exports an MJCF's geoms, the mesh carries no material of its own and the
    override is what shades it.
    """

    def wrapper(self, entity, instance_idx):
        end = build_vgeom_instances(self, entity, instance_idx)
        if _is_mochi_urdf(entity):
            for idx, vgeom in zip(range(instance_idx, end), entity.vgeoms, strict=True):
                instance = self._scene_asset.get_instance(idx)
                instance.name = _vgeom_node_name(vgeom)
                instance.mesh_uri = self._export_vgeom_to_obj(vgeom)
                self._scene_asset.set_instance(idx, instance)
        return end

    return wrapper

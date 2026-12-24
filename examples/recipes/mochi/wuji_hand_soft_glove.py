"""Mochi nested soft pads + blended outer glove: realistic Wuji Hand 2.2 soft-glove cylinder power grasp.

---
tier: recipe
capabilities: [solver.mochi]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/mochi/wuji_hand_soft_glove.py -v
---

Reproduces Project SuperDex v1.2.0's ``cylinder_power_glove`` benchmark on the Wuji Hand 2.2 dexterous hand: the hand
approaches a standing 50 mm x 130 mm vertical cylinder sideways (thumb up), wraps all five fingers around it through
compliant nested silicone pads and blended outer skins, lifts it 10 cm off the ground, and holds it stably.

Two asset modes are supported:

1. **Built-in Eden anatomical cover mode (default, zero extra downloads):** builds 10 contoured tetrahedral silicone
   pads directly from Eden's built-in ``WujiHand2_2_R`` CAD cover STLs (palm + thumb middle + four fingers' proximal
   and middle covers) and wraps each in a smooth blended outer skin (``attach_nested_soft_actor`` +
   ``attach_skinned_mesh``).
2. **Full SuperDex continuous soft-glove mode (``--superdex-dir <path>`` or ``$SUPERDEX_ASSETS``):** loads Project
   SuperDex's exact MIT-licensed ``wuji_hand2_2_soft_glove_right`` assets — all 10 high-resolution tetrahedral silicone
   pads (2,516 vertices / 9,126 tetrahedra, with multi-link LBS nesting on ``palm_pad`` and ``thumb_middle_pad``)
   wrapped inside the continuous 1,873-vertex / 3,742-triangle sculpted anatomical outer glove mesh.

    uv run python examples/recipes/mochi/wuji_hand_soft_glove.py -v
    uv run python examples/recipes/mochi/wuji_hand_soft_glove.py --superdex-dir /path/to/project_superdex -v
"""

import argparse
import json
import os
import pathlib
import tempfile
import xml.etree.ElementTree as ET

import genesis as gs
import numpy as np
import torch
import trimesh
from _mochi_common import MOCHI_GRAVITY, VideoRecorder, init, newton_iterations, recording_cameras
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

import eden as en
from eden.engine.solvers.mochi.options import MochiOptions
from eden.envs.base import EnvBase
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import CylinderOptions, EntityOptions, PlaneOptions, RobotOptions
from eden.options.materials import MochiElasticMaterialOptions, MochiRigidMaterialOptions

# Camera framing the standing 50 mm cylinder, approaching hand, and +10 cm lifted hold.
CAM_POS, CAM_LOOKAT = (0.34, -0.30, 0.28), (-0.02, 0.02, 0.11)

# SuperDex cylinder_power_glove initial hand pose: sideways, thumb up (+Z), palm facing +X toward cylinder.
HAND_START_POS = np.array([-0.085, 0.08, 0.065], dtype=np.float64)
HAND_QUAT_WXYZ = np.array([0.5, -0.5, -0.5, -0.5], dtype=np.float64)
HAND_ROT = Rotation.from_quat([-0.5, -0.5, -0.5, 0.5]).as_matrix()

# SuperDex 50 mm x 130 mm vertical cylinder standing on the ground plane in front of the palm.
CYL_RADIUS = 0.025
CYL_HEIGHT = 0.130
CYL_START_POS = (0.0, 0.015, 0.5 * CYL_HEIGHT)

# 20 finger DOFs (SDK finger-major order) plus 3 world-aligned prismatic wrist DOFs.
WUJI_FINGER_DOFS = (
    "r_thumb_cmc_flex",
    "r_thumb_cmc_abd",
    "r_thumb_mcp",
    "r_thumb_ip",
    "r_index_finger_mcp_flex",
    "r_index_finger_mcp_abd",
    "r_index_finger_pip",
    "r_index_finger_dip",
    "r_middle_finger_mcp_flex",
    "r_middle_finger_mcp_abd",
    "r_middle_finger_pip",
    "r_middle_finger_dip",
    "r_ring_finger_mcp_flex",
    "r_ring_finger_mcp_abd",
    "r_ring_finger_pip",
    "r_ring_finger_dip",
    "r_pinky_mcp_flex",
    "r_pinky_mcp_abd",
    "r_pinky_pip",
    "r_pinky_dip",
)
HAND_DOFS = ("wrist_x", "wrist_y", "wrist_z", *WUJI_FINGER_DOFS)

# Exact SuperDex cylinder_power_glove finger targets (open -> wrapped power grasp).
OPEN_FINGERS = np.zeros(20, dtype=np.float64)
OPEN_FINGERS[1] = -1.2  # thumb_cmc_abd pre-opposed
GRASP_FINGERS = np.array(
    [
        0.6,
        -1.2,
        1.4,
        0.8,
        1.5,
        0.0,
        1.6,
        1.2,
        1.5,
        0.0,
        1.6,
        1.2,
        1.5,
        0.0,
        1.6,
        1.2,
        1.5,
        0.0,
        1.6,
        1.2,
    ],
    dtype=np.float64,
)

# Built-in Eden CAD cover bodies replaced by contoured deformable nested soft pads:
# (cover_body_name, parent_link_name, youngs_modulus_pa, target_num_vertices)
BUILTIN_SOFT_COVERS = (
    ("r_midpalm_cover", "r_wrist", 5.0e4, 56),
    ("r_thumb_middle_cover", "r_thumb_middle", 7.5e4, 34),
    ("r_index_finger_proximal_abd_cover", "r_index_finger_proximal_abd", 5.0e4, 34),
    ("r_middle_finger_proximal_abd_cover", "r_middle_finger_proximal_abd", 5.0e4, 34),
    ("r_ring_finger_proximal_abd_cover", "r_ring_finger_proximal_abd", 5.0e4, 34),
    ("r_pinky_proximal_abd_cover", "r_pinky_proximal_abd", 5.0e4, 32),
    ("r_index_finger_middle_cover", "r_index_finger_middle", 7.5e4, 30),
    ("r_middle_finger_middle_cover", "r_middle_finger_middle", 7.5e4, 30),
    ("r_ring_finger_middle_cover", "r_ring_finger_middle", 7.5e4, 30),
    ("r_pinky_middle_cover", "r_pinky_middle", 7.5e4, 28),
)

# SuperDex link index (0..37 in wuji_hand2_2_right.superdex_bot) -> Eden wuji_hand2_2_right.xml link name.
SUPERDEX_LINK_IDX_TO_EDEN = {
    0: "r_mount",
    1: "r_wrist",
    2: "r_thumb_proximal",
    3: "r_thumb_proximal_abd",
    4: "r_thumb_middle",
    5: "r_thumb_distal",
    6: "r_thumb_distal",
    7: "r_thumb_distal",
    8: "r_thumb_distal",
    9: "r_index_finger_proximal",
    10: "r_index_finger_proximal_abd",
    11: "r_index_finger_middle",
    12: "r_index_finger_distal",
    13: "r_index_finger_distal",
    14: "r_index_finger_distal",
    15: "r_index_finger_distal",
    16: "r_middle_finger_proximal",
    17: "r_middle_finger_proximal_abd",
    18: "r_middle_finger_middle",
    19: "r_middle_finger_distal",
    20: "r_middle_finger_distal",
    21: "r_middle_finger_distal",
    22: "r_middle_finger_distal",
    23: "r_ring_finger_proximal",
    24: "r_ring_finger_proximal_abd",
    25: "r_ring_finger_middle",
    26: "r_ring_finger_distal",
    27: "r_ring_finger_distal",
    28: "r_ring_finger_distal",
    29: "r_ring_finger_distal",
    30: "r_pinky_proximal",
    31: "r_pinky_proximal_abd",
    32: "r_pinky_middle",
    33: "r_pinky_distal",
    34: "r_pinky_distal",
    35: "r_pinky_distal",
    36: "r_pinky_distal",
    37: "r_wrist_imu_frame",
}

SUPERDEX_LINK_NAME_TO_EDEN = {
    "link_12_index_finger_proximal_abd": "r_index_finger_proximal_abd",
    "link_22_middle_finger_proximal_abd": "r_middle_finger_proximal_abd",
    "link_32_ring_finger_proximal_abd": "r_ring_finger_proximal_abd",
    "link_42_pinky_proximal_abd": "r_pinky_proximal_abd",
    "link_13_index_finger_middle": "r_index_finger_middle",
    "link_23_middle_finger_middle": "r_middle_finger_middle",
    "link_33_ring_finger_middle": "r_ring_finger_middle",
    "link_43_pinky_middle": "r_pinky_middle",
}


def _ease(x: float) -> float:
    """Smooth cosine ease matching SuperDex PosePath/ControllerInput 'Ease' interpolation."""
    x = max(0.0, min(1.0, x))
    return 0.5 - 0.5 * float(np.cos(np.pi * x))


def _grasp_and_lift_target(t: float, device: torch.device) -> torch.Tensor:
    """SuperDex cylinder_power_glove trajectory: approach (0-0.5s), wrap (0.5-1.2s), lift +10cm (1.4-2.2s), hold."""
    dx = 0.040 * _ease(t / 0.5)
    dz = 0.100 * _ease((t - 1.4) / 0.8)
    wrap = _ease((t - 0.5) / 0.7)
    fingers = (1.0 - wrap) * OPEN_FINGERS + wrap * GRASP_FINGERS
    arr = np.concatenate(([dx, 0.0, dz], fingers))
    return torch.tensor(arr, dtype=gs.tc_float, device=device).unsqueeze(0)


def _write_vtk_tet(path: pathlib.Path, verts: np.ndarray, tets: np.ndarray) -> None:
    """Write an ASCII legacy VTK UNSTRUCTURED_GRID tetrahedral mesh (preserving exact vertex indices)."""
    n_v, n_t = len(verts), len(tets)
    lines = [
        "# vtk DataFile Version 3.0",
        "mochi tetrahedral pad mesh",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {n_v} double",
    ]
    lines.extend(f"{x:.9f} {y:.9f} {z:.9f}" for x, y, z in verts)
    lines.append(f"CELLS {n_t} {n_t * 5}")
    lines.extend(f"4 {a} {b} {c} {d}" for a, b, c, d in tets)
    lines.append(f"CELL_TYPES {n_t}")
    lines.extend(["10"] * n_t)
    path.write_text("\n".join(lines) + "\n")


def _farthest_point_sample(pts: np.ndarray, k: int) -> np.ndarray:
    """Deterministic farthest-point sampling of surface vertices for clean convex tetrahedralization."""
    if len(pts) <= k:
        return pts.copy()
    chosen = np.empty(k, dtype=np.int64)
    # Start at the point farthest from the centroid for deterministic symmetry.
    center = pts.mean(axis=0)
    chosen[0] = int(np.argmax(np.sum((pts - center) ** 2, axis=-1)))
    min_dist2 = np.sum((pts - pts[chosen[0]]) ** 2, axis=-1)
    for i in range(1, k):
        idx = int(np.argmax(min_dist2))
        chosen[i] = idx
        d2 = np.sum((pts - pts[idx]) ** 2, axis=-1)
        min_dist2 = np.minimum(min_dist2, d2)
    return pts[chosen]


def _tetrahedralize_hull(pts_world: np.ndarray, n_verts: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a positively-oriented, sliver-free tetrahedral mesh from a CAD cover's convex hull."""
    hull = trimesh.Trimesh(vertices=pts_world, process=False).convex_hull
    sampled = _farthest_point_sample(np.asarray(hull.vertices, dtype=np.float64), n_verts)
    tri = Delaunay(sampled)
    simplices = tri.simplices.copy()
    # Orient every tetrahedron to positive signed volume and drop degenerate boundary slivers.
    v0 = sampled[simplices[:, 0]]
    v1 = sampled[simplices[:, 1]]
    v2 = sampled[simplices[:, 2]]
    v3 = sampled[simplices[:, 3]]
    vol6 = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)
    flip = vol6 < 0.0
    simplices[flip, 2], simplices[flip, 3] = simplices[flip, 3].copy(), simplices[flip, 2].copy()
    keep = np.abs(vol6) > 1e-11
    simplices = simplices[keep]
    # Compact vertices so every vertex belongs to at least one tetrahedron.
    used = np.unique(simplices)
    remap = np.full(len(sampled), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return sampled[used], remap[simplices].astype(np.int32)


def _resolve_superdex_right_dir(raw_path: str | None) -> pathlib.Path | None:
    """Resolve ``--superdex-dir`` (or ``$SUPERDEX_ASSETS``) to ``assets/bots/hands/wuji_hand2_2/right``."""
    candidate = raw_path or os.environ.get("SUPERDEX_ASSETS")
    if not candidate:
        return None
    base = pathlib.Path(candidate).expanduser().resolve()
    sub = base / "assets" / "bots" / "hands" / "wuji_hand2_2" / "right"
    target = sub if sub.is_dir() else base
    if not (target / "wuji_hand2_2_glove_pads_right.superdex_bot").is_file():
        raise FileNotFoundError(
            f"Could not find 'wuji_hand2_2_glove_pads_right.superdex_bot' under '{base}'. "
            "Pass either the Project SuperDex repo root or its 'assets/bots/hands/wuji_hand2_2/right' directory."
        )
    return target


def _build_wrist_carrier_mjcf(
    xml_source: pathlib.Path,
    out_xml: pathlib.Path,
    *,
    hide_all_except_mount: bool,
    strip_bodies: set[str] = frozenset(),
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, pathlib.Path]]:
    """Wrap Wuji Hand 2.2's MJCF in a 3-DOF prismatic wrist carrier in the SuperDex sideways pose.

    Returns ``(body_world_frames, body_cover_stl_paths)`` computed at zero joint angles so contoured CAD pads align
    exactly to their parent links.
    """
    tree = ET.parse(xml_source)
    root = tree.getroot()
    comp = root.find("compiler")
    mesh_dir = (xml_source.parent / comp.attrib.get("meshdir", "meshes")).resolve()
    comp.set("meshdir", str(mesh_dir))

    mesh_files = {m.attrib["name"]: mesh_dir / m.attrib["file"] for m in root.findall(".//asset/mesh")}
    worldbody = root.find("worldbody")
    rmount = worldbody.find("body[@name='r_mount']")

    # Walk body frames BEFORE stripping cover bodies so we know every cover STL's exact world pose.
    body_frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    body_meshes: dict[str, pathlib.Path] = {}

    def _collect_frames(body: ET.Element, r_parent: np.ndarray, t_parent: np.ndarray) -> None:
        bname = body.attrib.get("name", "")
        pos = np.fromstring(body.attrib.get("pos", "0 0 0"), sep=" ")
        if "quat" in body.attrib:
            qw, qx, qy, qz = np.fromstring(body.attrib["quat"], sep=" ")
            r_loc = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        else:
            r_loc = np.eye(3)
        t_w = t_parent + r_parent @ pos
        r_w = r_parent @ r_loc
        body_frames[bname] = (r_w, t_w)
        for g in body.findall("geom"):
            mname = g.attrib.get("mesh")
            if mname and mname in mesh_files and bname not in body_meshes:
                body_meshes[bname] = mesh_files[mname]
        for child in body.findall("body"):
            _collect_frames(child, r_w, t_w)

    _collect_frames(rmount, HAND_ROT, HAND_START_POS)

    # Remove bodies replaced by soft pads and adjust visual/collision groups.
    def _prune_and_style(body: ET.Element) -> None:
        bname = body.attrib.get("name", "")
        for child in list(body.findall("body")):
            if child.attrib.get("name", "") in strip_bodies:
                body.remove(child)
            else:
                _prune_and_style(child)
        for g in list(body.findall("geom")):
            grp = g.attrib.get("group", "0")
            if hide_all_except_mount and bname != "r_mount":
                if grp == "1":
                    body.remove(g)
                else:
                    g.set("group", "3")
            else:
                # Keep visual geoms (group 1) and move collision geoms (group 2) to group 3 so Genesis draws once.
                if grp != "1":
                    g.set("group", "3")
                elif bname != "r_mount":
                    # Dark matte charcoal silicone finish on structural cover shells & skeleton.
                    g.set("rgba", "0.20 0.21 0.24 1.0")

    _prune_and_style(rmount)

    # Drop <contact><exclude> pairs referencing stripped cover bodies so MuJoCo's MJCF parser stays valid.
    if strip_bodies:
        contact = root.find("contact")
        if contact is not None:
            for ex in list(contact.findall("exclude")):
                if ex.attrib.get("body1") in strip_bodies or ex.attrib.get("body2") in strip_bodies:
                    contact.remove(ex)

    # Wrap r_mount inside 3 world-aligned prismatic slide joints (wrist_x, wrist_y, wrist_z).
    worldbody.remove(rmount)
    cx = ET.SubElement(
        worldbody,
        "body",
        {"name": "wrist_carrier_x", "pos": f"{HAND_START_POS[0]} {HAND_START_POS[1]} {HAND_START_POS[2]}"},
    )
    ET.SubElement(cx, "inertial", {"pos": "0 0 0", "mass": "0.1", "diaginertia": "1e-4 1e-4 1e-4"})
    ET.SubElement(
        cx, "joint", {"name": "wrist_x", "type": "slide", "axis": "1 0 0", "range": "-0.3 0.3", "armature": "0.05"}
    )
    cy = ET.SubElement(cx, "body", {"name": "wrist_carrier_y", "pos": "0 0 0"})
    ET.SubElement(cy, "inertial", {"pos": "0 0 0", "mass": "0.1", "diaginertia": "1e-4 1e-4 1e-4"})
    ET.SubElement(
        cy, "joint", {"name": "wrist_y", "type": "slide", "axis": "0 1 0", "range": "-0.3 0.3", "armature": "0.05"}
    )
    cz = ET.SubElement(cy, "body", {"name": "wrist_carrier_z", "pos": "0 0 0"})
    ET.SubElement(cz, "inertial", {"pos": "0 0 0", "mass": "0.1", "diaginertia": "1e-4 1e-4 1e-4"})
    ET.SubElement(
        cz, "joint", {"name": "wrist_z", "type": "slide", "axis": "0 0 1", "range": "-0.3 0.3", "armature": "0.05"}
    )
    rmount.set("quat", " ".join(f"{q:.8f}" for q in HAND_QUAT_WXYZ))
    cz.append(rmount)

    tree.write(out_xml)
    return body_frames, body_meshes


def _prepare_superdex_scene(superdex_right: pathlib.Path, workdir: pathlib.Path):
    """Prepare the full SuperDex 10-pad + continuous 3,742-tri soft-glove scene configuration."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Loading Project SuperDex '.mochi.h5' soft-glove assets requires 'h5py'. "
            "Install it with 'uv pip install h5py' or run without '--superdex-dir' for the built-in Eden mode."
        ) from exc

    wuji_opt = en.robots.WujiHand2_2Skeleton_R()
    xml_source = pathlib.Path(wuji_opt.fetch_asset(wuji_opt.file))
    xml_runtime = workdir / "wuji_hand_superdex.xml"
    _build_wrist_carrier_mjcf(xml_source, xml_runtime, hide_all_except_mount=True)

    pads_bot = json.loads((superdex_right / "wuji_hand2_2_glove_pads_right.superdex_bot").read_text())
    pad_meta = []
    pad_opts = {}
    for mod in pads_bot["modifications"]:
        actor = mod["AttachNestedSoftActor"]["nestedSoftActor"]
        name = actor["name"]
        with h5py.File(superdex_right / actor["shape"], "r") as fp:
            pv = fp["mesh/coordinates"][:].astype(np.float64)
            pt = fp["mesh/connectivity"][:].astype(np.int32)
            cn = fp["mesh/constrained_nodes"][:].astype(np.int32)
            has_skin = "mesh/skinning/indices" in fp
            s_idx = fp["mesh/skinning/indices"][:].astype(np.int32) if has_skin else None
            s_w = fp["mesh/skinning/weights"][:].astype(np.float64) if has_skin else None
        rot = Rotation.from_quat(actor["shapeRotation"]).as_matrix()
        trans = np.asarray(actor["shapeTranslation"], dtype=np.float64)
        pv_world = (pv @ rot.T + trans) @ HAND_ROT.T + HAND_START_POS
        vtk_path = workdir / f"{name}.vtk"
        _write_vtk_tet(vtk_path, pv_world, pt)
        pad_opts[name] = EntityOptions(
            file=str(vtk_path),
            material=MochiElasticMaterialOptions(
                E=float(actor["material"]["neoHookean"]["youngsModulus"]),
                nu=0.45,
                rho=1040.0,
                penalty_coefficient=5.0e7,
                penalty_smoothing_half_distance=5.0e-4,
                penalty_threshold=2.0e-4,
                friction=1.0,
                prefer_elasto_plastic_friction=True,
                reorder_for_locality=False,
                collider_type="none",
            ),
        )
        pad_meta.append((name, actor.get("link"), cn, s_idx, s_w))

    def bind(env: EnvBase) -> None:
        hand = env.entities["hand"]
        lk_map = {lk.name: lk.idx_local for lk in hand._entity.links}
        pad_entities = []
        for name, sd_link, cn, s_idx, s_w in pad_meta:
            pad = env.entities[name]
            # Hide inner tetrahedral pads so only the seamless outer sculpted glove renders.
            pad._entity._vgeoms.clear()
            pad_entities.append(pad)
            if sd_link is not None:
                hand.attach_nested_soft_actor(
                    pad,
                    cn,
                    link=SUPERDEX_LINK_NAME_TO_EDEN[sd_link],
                    stress_mode="auto",
                    inertia_mode="unposed",
                    has_gravity=False,
                )
            else:
                bone_links = np.vectorize(lambda idx: lk_map[SUPERDEX_LINK_IDX_TO_EDEN[int(idx)]])(s_idx).astype(
                    np.int32
                )
                hand.attach_nested_soft_actor(
                    pad,
                    cn,
                    bone_links=bone_links,
                    bone_weights=s_w,
                    stress_mode="auto",
                    inertia_mode="unposed",
                    has_gravity=False,
                )

        with h5py.File(superdex_right / "collision/soft_glove_collision.mochi.h5", "r") as fg:
            gv = fg["mesh/coordinates"][:].astype(np.float64) @ HAND_ROT.T + HAND_START_POS
            gf = fg["mesh/connectivity"][:].astype(np.int32)
            g_bl = np.vectorize(lambda idx: lk_map[SUPERDEX_LINK_IDX_TO_EDEN[int(idx)]])(
                fg["mesh/skinning/indices"][:].astype(np.int32)
            ).astype(np.int32)
            g_sw = fg["mesh/skinning/weights"][:].astype(np.float64)
            n_v = len(gv)
            b_ent = np.full(n_v, -1, dtype=np.int32)
            b_vert = np.full(n_v, -1, dtype=np.int32)
            b_w = np.zeros(n_v, dtype=np.float64)
            for pad_idx, (name, *_) in enumerate(pad_meta):
                w = fg[f"mesh/blending/{name}/weights"][:].astype(np.float64)
                idx = fg[f"mesh/blending/{name}/indices"][:].astype(np.int32)
                mask = w > 0.0
                b_ent[mask] = pad_idx
                b_vert[mask] = idx[mask]
                b_w[mask] = w[mask]

        render_glb = superdex_right / "render" / "soft_glove_render.glb"
        render_meshes = []
        if render_glb.is_file():
            sc_ren = trimesh.load(str(render_glb))
            raw_meshes = sc_ren.dump(concatenate=False) if isinstance(sc_ren, trimesh.Scene) else [sc_ren]
            render_meshes = [
                m for m in raw_meshes if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0 and len(m.faces) > 0
            ]
        has_knit_render = bool(render_meshes)
        hand.attach_skinned_mesh(
            gv,
            gf,
            bone_links=g_bl,
            bone_weights=g_sw,
            blend_soft_entities=pad_entities,
            blend_soft_entity_idx=b_ent,
            blend_soft_verts=b_vert,
            blend_weights=b_w,
            penalty_coefficient=5.0e7,
            penalty_smoothing_half_distance=5.0e-4,
            penalty_threshold=2.0e-4,
            friction=1.0,
            prefer_elasto_plastic_friction=True,
            visible=not has_knit_render,
            surface=gs.surfaces.Default(color=(0.24, 0.26, 0.30), smooth=True, roughness=0.48),
        )
        if has_knit_render:
            from scipy.spatial import cKDTree

            r_yup_to_zup = Rotation.from_euler("x", 90.0, degrees=True).as_matrix()
            tree = cKDTree(gv)
            for g_ren in render_meshes:
                vr_world = (np.asarray(g_ren.vertices, dtype=np.float64) @ r_yup_to_zup.T) @ HAND_ROT.T + HAND_START_POS
                fr_faces = np.asarray(g_ren.faces, dtype=np.int32)
                uv_raw = getattr(g_ren.visual, "uv", None)
                uv_gl = None
                if uv_raw is not None:
                    uv_arr = np.asarray(uv_raw, dtype=np.float32)
                    if uv_arr.shape == (len(vr_world), 2):
                        uv_gl = np.column_stack([uv_arr[:, 0], 1.0 - uv_arr[:, 1]]).astype(np.float32)
                _, nn = tree.query(vr_world)

                mat = getattr(g_ren.visual, "material", None)
                tex_kwargs: dict[str, object] = {"smooth": True}
                if uv_gl is not None and getattr(mat, "baseColorTexture", None) is not None:
                    diff_arr = np.ascontiguousarray(np.asarray(mat.baseColorTexture.convert("RGB"), dtype=np.uint8))
                    tex_kwargs["diffuse_texture"] = gs.textures.ImageTexture(image_array=diff_arr, encoding="srgb")
                else:
                    tex_kwargs["color"] = (0.24, 0.26, 0.30)
                    tex_kwargs["roughness"] = 0.48
                if uv_gl is not None and getattr(mat, "normalTexture", None) is not None:
                    norm_arr = np.ascontiguousarray(np.asarray(mat.normalTexture.convert("RGB"), dtype=np.uint8))
                    tex_kwargs["normal_texture"] = gs.textures.ImageTexture(image_array=norm_arr, encoding="linear")
                if uv_gl is not None and getattr(mat, "metallicRoughnessTexture", None) is not None:
                    mr = np.asarray(mat.metallicRoughnessTexture.convert("RGB"), dtype=np.uint8)
                    rough_arr = np.ascontiguousarray(mr[..., 1])
                    tex_kwargs["roughness_texture"] = gs.textures.ImageTexture(image_array=rough_arr, encoding="linear")
                hand.attach_skinned_mesh(
                    vr_world,
                    fr_faces,
                    bone_links=g_bl[nn],
                    bone_weights=g_sw[nn],
                    blend_soft_entities=pad_entities,
                    blend_soft_entity_idx=b_ent[nn],
                    blend_soft_verts=b_vert[nn],
                    blend_weights=b_w[nn],
                    enable_collision=False,
                    visible=True,
                    uvs=uv_gl,
                    surface=gs.surfaces.Default(**tex_kwargs),
                )

    pad_names = tuple(name for name, *_ in pad_meta)
    return xml_runtime, pad_opts, pad_names, bind


def _prepare_builtin_eden_scene(workdir: pathlib.Path):
    """Prepare the built-in Eden contoured anatomical silicone cover mode (zero extra assets)."""
    wuji_opt = en.robots.WujiHand2_2_R()
    xml_source = pathlib.Path(wuji_opt.fetch_asset(wuji_opt.file))
    xml_runtime = workdir / "wuji_hand_builtin.xml"
    strip_bodies = {cover_name for cover_name, *_ in BUILTIN_SOFT_COVERS}
    body_frames, body_meshes = _build_wrist_carrier_mjcf(
        xml_source, xml_runtime, hide_all_except_mount=False, strip_bodies=strip_bodies
    )

    pad_opts = {}
    pad_meta = []
    for cover_name, parent_link, youngs_modulus, target_verts in BUILTIN_SOFT_COVERS:
        r_w, t_w = body_frames[cover_name]
        stl_mesh = trimesh.load(body_meshes[cover_name])
        pts_world = np.asarray(stl_mesh.vertices, dtype=np.float64) @ r_w.T + t_w
        verts, tets = _tetrahedralize_hull(pts_world, target_verts)
        vtk_path = workdir / f"{cover_name}.vtk"
        _write_vtk_tet(vtk_path, verts, tets)
        pad_opts[cover_name] = EntityOptions(
            file=str(vtk_path),
            material=MochiElasticMaterialOptions(
                E=youngs_modulus,
                nu=0.45,
                rho=1040.0,
                penalty_coefficient=5.0e7,
                penalty_smoothing_half_distance=5.0e-4,
                penalty_threshold=2.0e-4,
                friction=1.0,
                prefer_elasto_plastic_friction=True,
                reorder_for_locality=False,
                collider_type="none",
            ),
        )
        pad_meta.append((cover_name, parent_link))

    def bind(env: EnvBase) -> None:
        hand = env.entities["hand"]
        for cover_name, parent_link in pad_meta:
            pad = env.entities[cover_name]
            pad._entity._vgeoms.clear()
            verts = pad._entity.init_positions
            # World +X points from the hand's dorsal/bone side toward the cylinder: constrain the dorsal 30%
            # of each contoured pad to its parent link and ramp skin blending alpha 0 -> 1 toward the palmar face.
            lo, hi = float(verts[:, 0].min()), float(verts[:, 0].max())
            span = max(hi - lo, 1e-6)
            constrained = np.where(verts[:, 0] <= lo + 0.30 * span)[0].astype(np.int32)
            if len(constrained) < 4:
                constrained = np.argsort(verts[:, 0])[:4].astype(np.int32)
            alpha = np.clip((verts[:, 0] - (lo + 0.25 * span)) / (0.75 * span), 0.0, 1.0)
            hand.attach_nested_soft_actor(
                pad,
                constrained,
                link=parent_link,
                stress_mode="auto",
                inertia_mode="unposed",
                has_gravity=False,
            )
            hand.attach_skinned_mesh(
                verts,
                pad._entity.surface_triangles,
                link=parent_link,
                blend_soft_entities=pad,
                blend_soft_verts=np.arange(len(verts), dtype=np.int32),
                blend_weights=alpha,
                penalty_coefficient=5.0e7,
                penalty_smoothing_half_distance=5.0e-4,
                penalty_threshold=2.0e-4,
                friction=1.0,
                prefer_elasto_plastic_friction=True,
                surface=gs.surfaces.Default(color=(0.28, 0.31, 0.36), smooth=True, roughness=0.45),
            )

    pad_names = tuple(cover_name for cover_name, _ in pad_meta)
    return xml_runtime, pad_opts, pad_names, bind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--vis", action="store_true", help="Open the interactive viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on the CPU backend instead of the GPU")
    parser.add_argument("-s", "--steps", type=int, default=180, help="Number of simulation steps")
    parser.add_argument("-r", "--record", action="store_true", help="Record a video of the run")
    parser.add_argument(
        "-o", "--output-dir", type=str, default="renders/mochi", help="Directory the recorded video is written to"
    )
    parser.add_argument(
        "--superdex-dir",
        type=str,
        default=None,
        help="Optional path to Project SuperDex repo (or wuji_hand2_2/right) for the continuous 3,742-tri soft glove",
    )
    args = parser.parse_args()
    init(args)
    steps = 5 if en.is_smoke() else args.steps
    dt = 1.0 / 60.0

    superdex_right = _resolve_superdex_right_dir(args.superdex_dir)
    with tempfile.TemporaryDirectory(prefix="eden_wuji_soft_glove_") as tmp:
        workdir = pathlib.Path(tmp)
        if superdex_right is not None:
            mode_label = "SuperDex full continuous soft glove (10 pads + 3,742-tri skin)"
            xml_runtime, pad_opts, pad_names, bind_fn = _prepare_superdex_scene(superdex_right, workdir)
        else:
            mode_label = "Eden built-in contoured anatomical silicone cover pads (10 CAD pads)"
            xml_runtime, pad_opts, pad_names, bind_fn = _prepare_builtin_eden_scene(workdir)
        print(f"Wuji Hand 2.2 soft glove mode: {mode_label}")

        env = EnvBase(
            env_options=EnvOptions(
                num_envs=1,
                sim_dt=dt,
                mochi_options=MochiOptions(
                    gravity=MOCHI_GRAVITY,
                    n_newton_iterations=2,
                    n_pcg_iterations=40,
                    pcg_rel_tol=1e-3,
                    pcg_stopping_norm="residual_per_actor_weighted",
                    integrator="bdf2",
                    step_kernel="pipeline",
                ),
            ),
            scene_options=SceneOptions(
                plane=PlaneOptions(
                    material=MochiRigidMaterialOptions(
                        penalty_coefficient=5.0e7,
                        penalty_smoothing_half_distance=5.0e-4,
                        penalty_threshold=2.0e-4,
                        friction=1.0,
                    ),
                ),
                hand=RobotOptions(
                    file=str(xml_runtime),
                    is_fixed_base=True,
                    dofs_name=HAND_DOFS,
                    default_dofs_pos={name: (-1.2 if name == "r_thumb_cmc_abd" else 0.0) for name in HAND_DOFS},
                    default_dofs_kp={"wrist_.*": 800.0, "r_.*": 2.0},
                    default_dofs_kd={"wrist_.*": 40.0, "r_.*": 0.05},
                    default_dofs_armature={"wrist_.*": 0.05, "r_.*": 1e-4},
                    default_dofs_force_limits={},
                    material=MochiRigidMaterialOptions(
                        has_gravity=False,
                        penalty_coefficient=5.0e7,
                        penalty_smoothing_half_distance=5.0e-4,
                        penalty_threshold=2.0e-4,
                        friction=1.0,
                        prefer_elasto_plastic_friction=True,
                    ),
                ),
                cylinder=CylinderOptions(
                    radius=CYL_RADIUS,
                    height=CYL_HEIGHT,
                    default_root_pos=CYL_START_POS,
                    material=MochiRigidMaterialOptions(
                        rho=500.0,
                        penalty_coefficient=5.0e7,
                        penalty_smoothing_half_distance=5.0e-4,
                        penalty_threshold=2.0e-4,
                        friction=1.0,
                        prefer_elasto_plastic_friction=True,
                    ),
                    surface=gs.surfaces.Default(color=(0.24, 0.62, 0.88), smooth=True),
                ),
                **pad_opts,
            ),
            cameras_options=recording_cameras(args, pos=CAM_POS, lookat=CAM_LOOKAT),
            show_viewer=args.vis,
        )

        env.register_pre_build_hook(lambda: bind_fn(env))
        env.build()
        env.reset()

    hand = env.entities["hand"]
    cylinder = env.entities["cylinder"]
    plane = env.entities["plane"]
    # Route cylinder/plane contact strictly through the blended outer glove skins (pads deform via blending).
    for name in pad_names:
        pad = env.entities[name]
        pad.set_contact_enabled(cylinder, False)
        pad.set_contact_enabled(plane, False)

    rec = VideoRecorder(env, args, "wuji_hand_soft_glove")
    for step in range(steps):
        t = step * dt
        hand.control_dofs_pos(_grasp_and_lift_target(t, env.device))
        env.step()
        rec.frame()
        if step in (0, 30, 75, 130, steps - 1):
            cyl_pos = cylinder.get_pos()[0].cpu().numpy()
            lift_cm = (cyl_pos[2] - CYL_START_POS[2]) * 100.0
            print(
                f"step {step:3d} (t={t:.2f}s): cyl=({cyl_pos[0]:+.4f}, {cyl_pos[1]:+.4f}, {cyl_pos[2]:+.4f}) "
                f"lift={lift_cm:+.2f} cm  newton={newton_iterations(env)}"
            )
    rec.close()


if __name__ == "__main__":
    main()

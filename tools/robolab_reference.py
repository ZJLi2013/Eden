"""Reference success predicates for the replayed RoboLab tasks, transliterated from RoboLab @364f1b8.

Used by ``robolab_replay.py --reference`` to tell replay problems from porting problems: it reads the
same replayed Eden state as the ported task, but its logic follows the RoboLab function bodies line by
line (``robolab/core/task/conditionals.py``, ``predicate_logic.py``, ``hull_check.py``):

- ``object_in_container`` / ``object_outside_of``: the mean of the object's convex-hull vertices, moved
  into the container's local frame, inside the container's hull with faces whose outward normal has
  z >= 0.7 dropped (``_obj_centroid_in_container``, ``open_top_planes``); ``tolerance`` is unused.
- ``require_gripper_detached``: no contact between the object and DROID's ``contact_gripper``, the
  ``left_inner_finger`` link only (``robolab/robots/droid.py``); contact here is a geometric pair with
  the left pad.
- ``stacked(order=None)``: objects sorted by root z, every adjacent pair in contact and the upper one
  ``above_top`` (tol 0.01) or ``above_bottom`` (tol 0) of the lower one, bbox mode (``check_stacked``).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import ConvexHull

TASKS = {
    "robolab_apple_and_yogurt_in_bowl": ("in", ["apple_01", "yogurt_cup"], "wooden_bowl"),
    "robolab_canned_food_in_bin": ("in", ["canned_tuna"], "grey_bin"),
    "robolab_bananas_out_of_bin": ("out", ["banana_02", "banana_04"], "grey_bin"),
    "robolab_block_stacking_order_agnostic": ("stack", ["red_block", "blue_block", "green_block", "yellow_block"], None),
}
OPEN_TOP_THRESHOLD = 0.7
_CACHE: dict = {}


def _rotate(q, v):
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _inv(q):
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q.device)


def _local_points(ent):
    """Mesh vertices in the entity's own frame (env 0, at build-time pose)."""
    verts = ent._entity.get_verts()
    verts = (verts[0] if verts.ndim == 3 else verts).detach().double()
    pos = ent.get_pos(relative=True)[0].double()
    quat = ent.get_quat(relative=True)[0].double()
    return _rotate(_inv(quat).expand(len(verts), 4), verts - pos).cpu().numpy()


def _geometry(env, name):
    key = (id(env), name)
    if key not in _CACHE:
        pts = _local_points(env.entities[name])
        hull = ConvexHull(pts)
        planes = torch.tensor(hull.equations, dtype=torch.float32, device=env.device)
        lo, hi = pts.min(0), pts.max(0)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        _CACHE[key] = {
            "hull_centroid": torch.tensor(pts[hull.vertices].mean(0), dtype=torch.float32, device=env.device),
            "planes_open_top": planes[planes[:, 2] < OPEN_TOP_THRESHOLD],
            "corners": torch.tensor(corners, dtype=torch.float32, device=env.device),
            "aabb_centre": torch.tensor((lo + hi) / 2, dtype=torch.float32, device=env.device),
        }
    return _CACHE[key]


def _pose(env, name):
    ent = env.entities[name]
    return ent.get_pos(relative=True).float(), ent.get_quat(relative=True).float()


def _centroid_in_container(env, obj, container):
    g_obj, g_cav = _geometry(env, obj), _geometry(env, container)
    p_o, q_o = _pose(env, obj)
    p_c, q_c = _pose(env, container)
    pt_world = _rotate(q_o, g_obj["hull_centroid"].expand_as(p_o)) + p_o
    pt_cav = _rotate(_inv(q_c), pt_world - p_c)
    planes = g_cav["planes_open_top"]
    return (pt_cav @ planes[:, :3].T + planes[:, 3]).amax(dim=-1) <= 0


def _contact(env, a, b, link_b=None):
    ent_a, ent_b = env.entities[a], env.entities[b]
    c = ent_b.get_contacts(with_entity=ent_a, is_padded=True)
    if c is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    valid = c["valid_mask"]
    if link_b is not None:
        _, (local,) = ent_b.find_named_links_idx_local([link_b])
        g = ent_b.link_start + local
        valid = valid & ((c["link_a"] == g) | (c["link_b"] == g))
    return valid.any(dim=-1)


def _gripper_detached(env, obj):
    return ~_contact(env, obj, "gripper", link_b="left_pad")


def _world_corners(env, name):
    p, q = _pose(env, name)
    c = _geometry(env, name)["corners"]
    return _rotate(q[:, None, :].expand(-1, 8, 4), c.expand(len(p), 8, 3)) + p[:, None, :]


def _world_bbox_centroid(env, name):
    p, q = _pose(env, name)
    return _rotate(q, _geometry(env, name)["aabb_centre"].expand_as(p)) + p


def _above(upper_c, upper_corners, lower_corners, tol, use_max_z):
    lo, hi = lower_corners.amin(dim=1), lower_corners.amax(dim=1)
    xy_ok = ((upper_c[:, :2] >= lo[:, :2] - tol) & (upper_c[:, :2] <= hi[:, :2] + tol)).all(dim=-1)
    ref_z = hi[:, 2] if use_max_z else lo[:, 2]
    z_ok = (upper_corners[:, :, 2] >= ref_z[:, None]).all(dim=1)
    return xy_ok & z_ok


def _stacked(env, objects, tolerance=0.01):
    n, k = env.num_envs, len(objects)
    z = torch.stack([_pose(env, o)[0][:, 2] for o in objects], dim=1)
    order = torch.argsort(z, dim=1, descending=True)
    corners = torch.stack([_world_corners(env, o) for o in objects], dim=1)  # (n, k, 8, 3)
    cents = torch.stack([_world_bbox_centroid(env, o) for o in objects], dim=1)  # (n, k, 3)
    contact = torch.zeros(n, k, k, dtype=torch.bool, device=env.device)
    for i in range(k):
        for j in range(i + 1, k):
            c = _contact(env, objects[i], objects[j])
            contact[:, i, j] = c
            contact[:, j, i] = c
    rows = torch.arange(n, device=env.device)
    result = torch.ones(n, dtype=torch.bool, device=env.device)
    for j in range(k - 1):
        up, low = order[:, j], order[:, j + 1]
        on_top = _above(cents[rows, up], corners[rows, up], corners[rows, low], tolerance, use_max_z=True)
        on_bottom = _above(cents[rows, up], corners[rows, up], corners[rows, low], 0.0, use_max_z=False)
        result &= contact[rows, up, low] & (on_top | on_bottom)
    return result


def success(env, task):
    kind, objects, container = TASKS[task]
    if kind == "stack":
        return _stacked(env, objects)
    result = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for obj in objects:
        inside = _centroid_in_container(env, obj, container)
        result &= (inside if kind == "in" else ~inside) & _gripper_detached(env, obj)
    return result

"""RoboLab success predicates as Eden termination terms.

Each term is a pure function of the current world state: entity poses in their authored (user) frames, and the
contact pairs Genesis reports at the current poses. Geometry is cached once in ``build()`` in each entity's
authored frame, the frame RoboLab's ``WorldState.get_pose`` reports for the same USD prim.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from genesis.utils import geom as gu
from scipy.spatial import ConvexHull

from eden.managers.termination_manager import TERMINATION_TERM_REGISTRY, TerminationTerm

if TYPE_CHECKING:
    from eden.entities.rigid import RigidEntity


def _visual_points_in_user_frame(entity: RigidEntity) -> np.ndarray:
    """All visual-mesh vertices of ``entity`` in its authored root frame, at world scale, ``(P, 3)``.

    RoboLab reads every render mesh of the prim (``_read_local_mesh_points``); the visual geoms are the
    undecimated copy of that mesh. Vertices are placed by each link's solver pose, then expressed in the
    user frame, which strips Genesis' inertial alignment of a free body.
    """
    links_pos = entity.get_links_pos()[0].cpu().numpy()
    links_quat = entity.get_links_quat()[0].cpu().numpy()
    user_pos = entity.get_pos(relative=True)[0].cpu().numpy()
    user_quat = entity.get_quat(relative=True)[0].cpu().numpy()
    points = []
    for i_l, link in enumerate(entity.links):
        for vgeom in link.vgeoms:
            in_link = vgeom.init_vverts @ gu.quat_to_R(vgeom.init_quat).T + vgeom.init_pos
            points.append(in_link @ gu.quat_to_R(links_quat[i_l]).T + links_pos[i_l])
    if not points:
        raise ValueError(f"Entity '{entity.name}' has no visual geometry to build a convex hull from.")
    return (np.concatenate(points) - user_pos) @ gu.quat_to_R(user_quat)


@TERMINATION_TERM_REGISTRY.register()
class ObjectInContainer(TerminationTerm):
    """RoboLab ``object_in_container``: each object's hull centroid lies inside the container's open-top hull.

    ``objects`` are combined by ``logical``: ``"all"``, ``"any"``, or ``"choose"`` (exactly ``k`` of them).
    With ``require_gripper_detached`` an object also must not touch any of ``gripper_links`` of
    ``gripper_name`` (RoboLab's ``contact_gripper``), read as a geometric contact pair.
    """

    objects: list[str] = []
    container: str = ""
    logical: Literal["all", "any", "choose"] = "all"
    k: int = 1
    require_gripper_detached: bool = False
    gripper_name: str = "gripper"
    # RoboLab's DROID ``contact_gripper`` is the one ``left_inner_finger`` link; its contact surface is Eden's left pad.
    gripper_links: list[str] = ["left_pad"]

    def build(self) -> None:
        if not self.objects or not self.container:
            raise ValueError(
                f"{type(self).__name__} needs objects and a container, got {self.objects!r} and {self.container!r}."
            )
        # predicate_logic._obj_centroid_in_container: the object point is the mean of its convex-hull vertices
        # (LocalHull.centroid), not the mesh centroid or the AABB centre.
        centroids = []
        for name in self.objects:
            points = _visual_points_in_user_frame(self.resolve_entity(name))
            centroids.append(points[ConvexHull(points).vertices].mean(axis=0))
        self._centroids = torch.tensor(np.stack(centroids), dtype=torch.float32, device=self.device)
        # hull_check.open_top_planes: drop the faces whose outward normal has a container-local z component >= 0.7
        # (the rim cap), in the container's own frame, so a tipped container fails.
        planes = ConvexHull(_visual_points_in_user_frame(self.resolve_entity(self.container))).equations
        self._planes = torch.tensor(planes[planes[:, 2] < 0.7], dtype=torch.float32, device=self.device)
        if self.require_gripper_detached:
            gripper = self.resolve_entity(self.gripper_name)
            self._gripper_links = torch.tensor(
                [gripper.get_link(name).idx for name in self.gripper_links], dtype=torch.long, device=self.device
            )

    def compute(self) -> torch.Tensor:
        container = self.resolve_entity(self.container)
        container_pos = container.get_pos(relative=True)
        container_quat = container.get_quat(relative=True)
        results = []
        for i, name in enumerate(self.objects):
            obj = self.resolve_entity(name)
            pos, quat = obj.get_pos(relative=True), obj.get_quat(relative=True)
            point_w = pos + gu.transform_by_quat(self._centroids[i].expand_as(pos), quat)
            point_c = gu.inv_transform_by_quat(point_w - container_pos, container_quat)
            # hull_check.point_in_hull: inside iff n·x + d <= 0 for every kept face; object_in_container's
            # `tolerance` never reaches this test (in_opentop_container ignores it).
            placed = self._placed((point_c @ self._planes[:, :3].T + self._planes[:, 3]).amax(dim=-1) <= 0)
            if self.require_gripper_detached:
                # predicate_logic.gripper_detached: no contact between the object and the gripper body.
                contacts = self.resolve_entity(self.gripper_name).get_contacts(with_entity=obj, is_padded=True)
                on_gripper = torch.isin(contacts["link_a"], self._gripper_links) | torch.isin(
                    contacts["link_b"], self._gripper_links
                )
                placed = placed & ~(contacts["valid_mask"] & on_gripper).any(dim=-1)
            results.append(placed)
        # predicate_logic.evaluate_logicals_vectorized: all / any / exactly-K.
        stacked = torch.stack(results)
        if self.logical == "all":
            return stacked.all(dim=0)
        if self.logical == "any":
            return stacked.any(dim=0)
        return stacked.sum(dim=0) == self.k

    def _placed(self, in_hull: torch.Tensor) -> torch.Tensor:
        return in_hull


@TERMINATION_TERM_REGISTRY.register()
class ObjectOutsideOf(ObjectInContainer):
    """RoboLab ``object_outside_of``: each object's hull centroid lies outside the container's open-top hull.

    Same geometry, gripper check and ``logical`` as :class:`ObjectInContainer`, with the hull test negated.
    """

    def _placed(self, in_hull: torch.Tensor) -> torch.Tensor:
        # conditionals.object_outside_of: _not(in_opentop_container(...)), the centroid test of
        # _obj_centroid_in_container; its docstring's "frac_inside < 0.5" vertex fraction is not what the body runs.
        return ~in_hull


@TERMINATION_TERM_REGISTRY.register()
class Stacked(TerminationTerm):
    """RoboLab ``stacked`` with ``order=None``: the objects, sorted by height, form one tower.

    Each object rests on the next lower one: the two touch (a geometric contact pair), and the upper one is
    ``above_top`` or ``above_bottom`` of the lower one, both read on the objects' local bounding boxes.
    """

    objects: list[str] = []
    tolerance: float = 0.01

    def build(self) -> None:
        if len(self.objects) < 2:
            raise ValueError(f"{type(self).__name__} needs at least two objects, got {self.objects!r}.")
        # WorldState.get_bbox: the box is the prim's local AABB at world scale, its centroid the box centre.
        corners, centres = [], []
        for name in self.objects:
            points = _visual_points_in_user_frame(self.resolve_entity(name))
            lo, hi = points.min(axis=0), points.max(axis=0)
            corners.append(np.array(list(itertools.product(*zip(lo, hi)))))
            centres.append((lo + hi) / 2)
        self._corners = torch.tensor(np.stack(corners), dtype=torch.float32, device=self.device)  # (K, 8, 3)
        self._centres = torch.tensor(np.stack(centres), dtype=torch.float32, device=self.device)  # (K, 3)

    def compute(self) -> torch.Tensor:
        entities = [self.resolve_entity(name) for name in self.objects]
        pos = torch.stack([e.get_pos(relative=True) for e in entities], dim=1)  # (N, K, 3)
        quat = torch.stack([e.get_quat(relative=True) for e in entities], dim=1)  # (N, K, 4)
        n, k = pos.shape[:2]
        corners = pos.unsqueeze(2) + gu.transform_by_quat(
            self._corners.expand(n, k, 8, 3).reshape(-1, 3), quat.unsqueeze(2).expand(n, k, 8, 4).reshape(-1, 4)
        ).reshape(n, k, 8, 3)
        centres = pos + gu.transform_by_quat(self._centres.expand(n, k, 3).reshape(-1, 3), quat.reshape(-1, 4)).reshape(
            n, k, 3
        )
        # predicate_logic._bbox_min_max: the reference object's world AABB of its oriented box corners.
        box_min, box_max = corners.amin(dim=2), corners.amax(dim=2)
        # Contacts are symmetric; the matrix is filled for i < j and mirrored.
        touching = torch.zeros(n, k, k, dtype=torch.bool, device=self.device)
        for i in range(k):
            for j in range(i + 1, k):
                contacts = entities[i].get_contacts(with_entity=entities[j], is_padded=True)
                touching[:, i, j] = touching[:, j, i] = contacts["valid_mask"].any(dim=-1)
        # check_stacked (order None): sort by root z, highest first; Python's stable sort keeps ties in list order.
        order = torch.sort(pos[..., 2], dim=1, descending=True, stable=True).indices  # (N, K)
        env = torch.arange(n, device=self.device)
        result = torch.ones(n, dtype=torch.bool, device=self.device)
        for j in range(k - 1):
            upper, lower = order[:, j], order[:, j + 1]
            xy = centres[env, upper, :2]
            lo, hi = box_min[env, lower], box_max[env, lower]
            bottom_z = corners[env, upper, :, 2].amin(dim=-1)
            # _vertical_check bbox mode: centroid xy within the lower box's xy (± tolerance), every corner of the
            # upper box at or above the reference z. above_top uses `tolerance` and the top; check_stacked calls
            # above_bottom with tolerance=0 against the bottom.
            on_top = ((xy >= lo[:, :2] - self.tolerance) & (xy <= hi[:, :2] + self.tolerance)).all(dim=-1) & (
                bottom_z >= hi[:, 2]
            )
            on_bottom = ((xy >= lo[:, :2]) & (xy <= hi[:, :2])).all(dim=-1) & (bottom_z >= lo[:, 2])
            # world.in_contact(upper, lower): contact between the two bodies, here a contact pair, not a force.
            result &= touching[env, upper, lower] & (on_top | on_bottom)
        return result

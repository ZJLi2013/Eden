"""Assemble NeDO garment archives in one cloth mesh sharing a single moving body."""

from pathlib import Path

import numpy as np

_ATTACH = ("cloth_vertex_ids", "body_vertex_ids", "barycentric", "local_offset")
_SEAMS = ("stitch_indices", "stitch_ratio")
_VERTEX = ("rest", "cloth_positions", "cloth_velocities", "component_id")


def _indices(data, key, count):
    ids = data[key]
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= count):
        raise ValueError(f"{key} must use local cloth indices in [0, {count}).")
    return ids.astype(np.int64, copy=False)


def _read(path):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    for key in ("rest", "triangles", "component_id"):
        if key not in data:
            raise ValueError(f"{path} is missing {key}. Use a NeDO garment archive.")
    rest = data["rest"]
    n = len(rest)
    labels = data["component_id"]
    if not n or labels.shape != (n,) or labels.dtype.kind not in "iu":
        raise ValueError(f"{path} needs an integer component_id per cloth vertex.")
    data.setdefault("cloth_positions", rest)
    data.setdefault("cloth_velocities", np.zeros_like(rest))
    for key in _VERTEX[:-1]:
        if data[key].shape != (n, 3) or not np.isfinite(data[key]).all():
            raise ValueError(f"{path} needs finite {key} of shape ({n}, 3).")
    for keys in (_ATTACH, _SEAMS):
        if any(k in data for k in keys) and (
            any(k not in data or not data[k].ndim for k in keys) or len({len(data[k]) for k in keys}) != 1
        ):
            raise ValueError(f"{path} needs equally many rows for {keys}.")
    if "stitch_ratio" in data:
        # Normalize each archive before joining flat and column-shaped seam arrays.
        ratios = data["stitch_ratio"]
        if ratios.shape not in ((len(ratios),), (len(ratios), 1)):
            raise ValueError(f"{path} needs one stitch_ratio per stitch_indices row.")
        data["stitch_ratio"] = ratios.reshape(-1)
    for key in ("triangles", "stitch_indices", "cloth_vertex_ids"):
        if key in data:
            ids = _indices(data, key, n)
            if key == "cloth_vertex_ids":
                ids = ids.reshape(-1)
            elif ids.ndim != 2 or ids.shape[1] != 3:
                raise ValueError(f"{path} needs {key} with three indices per row.")
            data[key] = ids
    if np.any(np.ptp(labels[data["triangles"]], axis=1)):
        raise ValueError(f"{path} has triangles spanning multiple components. Join panels with stitches instead.")
    return data


def load_garments(directory: Path, files: list[str], component_ids=None):
    """Preserve IDs for one archive. For a list, number panels consecutively in file order.

    Cloth indices are local to a file. Body indices always address the shared body.npz.
    Keep all garments in one collision domain so layers can exert forces on each other.
    """
    if not isinstance(files, list) or not files or not all(isinstance(f, str) and f for f in files):
        raise ValueError(f"Expected garment_files to be a nonempty list of NPZ paths, got {files!r}.")
    if len(set(files)) != len(files):
        raise ValueError("Duplicate garment_files would place two layers on the same surface.")
    parts = []
    offset = first = 0
    for file in files:
        part = _read(directory / file)
        if len(files) > 1:
            labels, inverse = np.unique(part["component_id"], return_inverse=True)
            part["component_id"] = first + inverse
            first += len(labels)
            for key in ("triangles", "stitch_indices", "cloth_vertex_ids"):
                if key in part:
                    part[key] = part[key] + offset
            offset += len(part["rest"])
        parts.append(part)

    data = parts[0]
    if len(parts) > 1:
        data = {
            key: np.concatenate([p[key] for p in parts if key in p])
            for key in (*_VERTEX, "triangles", *_ATTACH, *_SEAMS)
            if any(key in p for p in parts)
        }
    if component_ids is None:
        return data
    ids = np.asarray(component_ids)
    labels = data["component_id"]
    available = np.unique(labels)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size or not np.isin(ids, available).all():
        raise ValueError(f"Invalid component_ids {component_ids!r}. Select one or more of {available.tolist()}.")
    keep = np.isin(labels, ids)
    index = np.cumsum(keep) - 1
    for key in _VERTEX:
        data[key] = data[key][keep]
    faces = data["triangles"]
    data["triangles"] = index[faces[keep[faces[:, 0]]]]
    if "stitch_indices" in data:
        mask = keep[data["stitch_indices"]]
        if np.any(mask.any(1) != mask.all(1)):
            raise ValueError("Selection cuts a seam. Include all stitched panels in component_ids.")
        data["stitch_indices"] = index[data["stitch_indices"][mask.all(1)]]
        data["stitch_ratio"] = data["stitch_ratio"][mask.all(1)]
    if "cloth_vertex_ids" in data:
        mask = keep[data["cloth_vertex_ids"]]
        for key in _ATTACH:
            data[key] = data[key][mask]
        data["cloth_vertex_ids"] = index[data["cloth_vertex_ids"]]
    return data

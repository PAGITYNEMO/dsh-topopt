#!/usr/bin/env python3
"""Voxel-extruded STL export and independent watertightness checks.

For a 2-D filtered density field the thresholded solid is extruded through
``thickness``.  This is deliberately a closed, oriented, voxel-resolution
triangle mesh (a "staircase" STL), not a smooth B-rep: it can be viewed,
printed or used as a seed for later remeshing, but it is not a manufacturing
certificate.  Validation is done from the bytes read back from disk (float32
coordinates, re-indexed by exact vertex position), not only on the in-memory
float64 mesh.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

STL_HEADER = b"dsh-topopt 0.1.0 voxel-extruded SIMP design; units follow input length"


def _add_quads(
    vertices: np.ndarray,
    quads: list[np.ndarray],
    expected: np.ndarray,
    triangles: list[np.ndarray],
) -> None:
    """Orient quads to agree with ``expected``, then triangulate."""
    for q in quads:
        if q.size == 0:
            continue
        coords = vertices[q]
        n = np.cross(coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0])
        flip = n @ expected < 0.0
        if np.any(flip):
            q = q.copy()
            q[flip] = q[flip, ::-1]
        triangles.append(q[:, [0, 1, 2]])
        triangles.append(q[:, [0, 2, 3]])


def extrude_mask_to_triangles(
    mask: np.ndarray, hx: float, hy: float, thickness: float, z0: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return (vertices float64 [V,3], triangles int64 [T,3]) for a closed voxel solid."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be 2-D with shape (ny,nx)")
    ny, nx = mask.shape
    if not mask.any():
        raise ValueError("cannot build an STL from an empty mask")
    if not (hx > 0 and hy > 0 and thickness > 0):
        raise ValueError("hx, hy, thickness must be positive")
    xs = np.arange(nx + 1, dtype=float) * hx
    ys = np.arange(ny + 1, dtype=float) * hy
    zs = z0 + np.array([0.0, thickness], dtype=float)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="xy")
    # meshgrid returns shape (ny+1, nx+1, 2); transpose to (k,j,i) order so the
    # ravel index equals _grid_vertex_id = (k*(ny+1)+j)*(nx+1)+i.
    vertices = np.column_stack(
        [
            X.transpose(2, 0, 1).ravel(),
            Y.transpose(2, 0, 1).ravel(),
            Z.transpose(2, 0, 1).ravel(),
        ]
    )

    cells = np.argwhere(mask)  # [j, i]
    jj, ii = cells[:, 0], cells[:, 1]
    v = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i  # noqa: E731

    triangles: list[np.ndarray] = []
    top = np.column_stack(
        [v(ii, jj, 1), v(ii + 1, jj, 1), v(ii + 1, jj + 1, 1), v(ii, jj + 1, 1)]
    )
    bottom = np.column_stack(
        [v(ii, jj, 0), v(ii + 1, jj, 0), v(ii + 1, jj + 1, 0), v(ii, jj + 1, 0)]
    )
    _add_quads(vertices, [bottom], np.array([0.0, 0.0, -1.0]), triangles)
    _add_quads(vertices, [top], np.array([0.0, 0.0, 1.0]), triangles)

    # Boundary side quads: every solid cell face whose 4-neighbour is void/outside.
    pad = np.pad(mask, 1, mode="constant", constant_values=False)
    has_xm = ~pad[1:-1, :-2][mask]
    has_xp = ~pad[1:-1, 2:][mask]
    has_ym = ~pad[:-2, 1:-1][mask]
    has_yp = ~pad[2:, 1:-1][mask]

    def side_quads(i: np.ndarray, j: np.ndarray, plane: str) -> np.ndarray:
        if plane in ("xm", "xp"):
            xx = i + (1 if plane == "xp" else 0)
            return np.column_stack(
                [v(xx, j, 0), v(xx, j + 1, 0), v(xx, j + 1, 1), v(xx, j, 1)]
            )
        yy = j + (1 if plane == "yp" else 0)
        return np.column_stack(
            [v(i, yy, 0), v(i + 1, yy, 0), v(i + 1, yy, 1), v(i, yy, 1)]
        )

    _add_quads(vertices, [side_quads(ii[has_xm], jj[has_xm], "xm")], np.array([-1.0, 0.0, 0.0]), triangles)
    _add_quads(vertices, [side_quads(ii[has_xp], jj[has_xp], "xp")], np.array([1.0, 0.0, 0.0]), triangles)
    _add_quads(vertices, [side_quads(ii[has_ym], jj[has_ym], "ym")], np.array([0.0, -1.0, 0.0]), triangles)
    _add_quads(vertices, [side_quads(ii[has_yp], jj[has_yp], "yp")], np.array([0.0, 1.0, 0.0]), triangles)

    tris = np.vstack(triangles).astype(np.int64)
    if tris.size == 0:
        raise ValueError("meshing produced no triangles")
    return vertices, tris


def validate_triangle_mesh(vertices: np.ndarray, triangles: np.ndarray) -> dict[str, Any]:
    """Check closure, orientation, vertex-manifoldness, and signed volume."""
    V = np.asarray(vertices, dtype=float)
    T = np.asarray(triangles, dtype=np.int64)
    if T.ndim != 2 or T.shape[1] != 3 or T.size == 0:
        raise ValueError("triangles must be a non-empty [T,3] array")
    nv = V.shape[0]
    if T.min() < 0 or T.max() >= nv:
        raise ValueError("triangle references an out-of-range vertex")
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    if np.any((a == b) | (b == c) | (c == a)):
        raise ValueError("degenerate triangle with repeated vertex")

    p0, p1, p2 = V[a], V[b], V[c]
    tri_area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    if np.any(tri_area <= 1e-18):
        raise ValueError("degenerate zero-area triangle")

    # Directed half-edges.
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).astype(np.int64)
    u = np.sort(e, axis=1)
    key = u[:, 0] * nv + u[:, 1]
    # A closed oriented manifold has each undirected edge exactly twice, in
    # opposite directions.
    uniq, counts = np.unique(key, return_counts=True)
    boundary_edges = int(np.sum(counts == 1))
    nonmanifold_edges = int(np.sum(counts > 2))
    order = np.argsort(key, kind="stable")
    ks = key[order]
    dirs = e[order, 0] < e[order, 1]
    same = ks[1:] == ks[:-1]
    pair_count = int(np.sum(counts == 2))
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    ends = np.r_[starts[1:], ks.size]
    two_groups = (ends - starts) == 2
    paired_opposite = int(np.sum(dirs[starts[two_groups]] != dirs[starts[two_groups] + 1]))
    bad_orientation_pairs = int(pair_count - paired_opposite) if pair_count else 0
    oriented = boundary_edges == 0 and nonmanifold_edges == 0 and bad_orientation_pairs == 0

    # Vertex-manifoldness: the link of each used vertex must be connected.
    used_vertices = np.unique(T.ravel())
    links: list[list[tuple[int, int]]] = [[] for _ in range(nv)]
    for tri in T:
        x, y, z = int(tri[0]), int(tri[1]), int(tri[2])
        links[x].append((y, z))
        links[y].append((z, x))
        links[z].append((x, y))
    nonmanifold_vertices = 0
    for x in used_vertices:
        edges = links[int(x)]
        if not edges:
            nonmanifold_vertices += 1
            continue
        adj: dict[int, set[int]] = {}
        for p, q in edges:
            adj.setdefault(p, set()).add(q)
            adj.setdefault(q, set()).add(p)
        start = next(iter(adj))
        seen = {start}
        stack = [start]
        while stack:
            z0 = stack.pop()
            for nb in adj[z0]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(seen) != len(adj):
            nonmanifold_vertices += 1

    signed_volume = float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)
    surface_area = float(tri_area.sum())
    bbox = np.vstack([V[used_vertices].min(axis=0), V[used_vertices].max(axis=0)])
    return {
        "n_triangles": int(T.shape[0]),
        "n_vertices": int(V.shape[0]),
        "n_used_vertices": int(used_vertices.size),
        "n_edges": int(uniq.size),
        "boundary_edges": boundary_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "bad_orientation_pairs": bad_orientation_pairs,
        "nonmanifold_vertices": nonmanifold_vertices,
        "oriented": bool(oriented),
        "edge_watertight": bool(boundary_edges == 0 and nonmanifold_edges == 0),
        "vertex_manifold": bool(nonmanifold_vertices == 0),
        "watertight": bool(oriented and nonmanifold_vertices == 0),
        "signed_volume": signed_volume,
        "surface_area": surface_area,
        "bbox": bbox.tolist(),
        "euler_characteristic": int(used_vertices.size - uniq.size + T.shape[0]),
    }


def write_binary_stl(path: str | Path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    """Write a standard little-endian binary STL."""
    path = Path(path)
    V = np.asarray(vertices, dtype=np.float64)
    T = np.asarray(triangles, dtype=np.int64)
    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    lengths = np.linalg.norm(normals, axis=1)
    normals = np.divide(
        normals, lengths[:, None], out=np.zeros_like(normals), where=lengths[:, None] > 0
    )

    dt = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    rec = np.zeros(T.shape[0], dtype=dt)
    rec["normal"] = normals.astype("<f4")
    rec["v0"] = p0.astype("<f4")
    rec["v1"] = p1.astype("<f4")
    rec["v2"] = p2.astype("<f4")
    header = STL_HEADER.ljust(80, b" ")[:80]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", T.shape[0]))
        rec.tofile(fh)


def read_binary_stl(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read back a binary STL; returns normals [T,3] and corner coords [T,3,3]."""
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ValueError("STL too short")
    (ntri,) = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + 50 * ntri:
        raise ValueError(f"STL byte length {len(data)} != expected {84 + 50 * ntri}")
    dt = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    rec = np.frombuffer(data, dtype=dt, offset=84, count=ntri)
    corners = np.stack([rec["v0"], rec["v1"], rec["v2"]], axis=1).astype(np.float64)
    return rec["normal"].astype(float), corners


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_design_stl(
    density: np.ndarray,
    Lx: float,
    Ly: float,
    thickness: float,
    threshold: float,
    keep_largest_component: bool,
    path: str | Path,
) -> dict[str, Any]:
    """Threshold ``density`` (ny,nx), keep the largest 4-connected island, extrude, validate.

    Returns a dict with the mask, connectivity info and validation.  If the
    on-disk STL is not watertight, the file is removed and ``written`` is
    False (the caller reports a verification failure instead of leaving a
    broken design.stl behind).  Raises ``ValueError`` when the threshold
    leaves no solid cells.
    """
    d = np.asarray(density, dtype=float)
    if d.ndim != 2:
        raise ValueError("density must be 2-D (ny,nx)")
    threshold = float(threshold)
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("stl_threshold must be in [0,1]")
    ny, nx = d.shape
    hx, hy = float(Lx) / nx, float(Ly) / ny
    thickness = float(thickness)
    raw_mask = d >= threshold
    if not raw_mask.any():
        raise ValueError(f"threshold {threshold:g} leaves no solid cells")

    labels, ncomp = ndimage.label(raw_mask)  # default cross structure = 4-connectivity
    sizes = np.bincount(labels.ravel())[1:]
    ordered = sorted([int(x) for x in sizes], reverse=True)
    mask = raw_mask
    dropped = 0
    kept_largest = False
    if keep_largest_component and ncomp > 1:
        largest_label = int(np.argmax(sizes)) + 1
        mask = labels == largest_label
        dropped = int(raw_mask.sum() - mask.sum())
        kept_largest = True

    vertices, triangles = extrude_mask_to_triangles(mask, hx, hy, thickness, z0=0.0)
    preliminary = validate_triangle_mesh(vertices, triangles)
    path = Path(path)
    write_binary_stl(path, vertices, triangles)

    # Re-read the bytes on disk and validate the actual float32 coordinates.
    _, corners = read_binary_stl(path)
    flat = corners.reshape(-1, 3)
    # The exporter gives every grid vertex identical float32 coordinates, so
    # exact unique on the float32-derived float64 values merges them without
    # the collision risk of rounding to a fixed number of decimals.
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    tris_idx = inv.reshape(-1, 3).astype(np.int64)
    good = (
        (tris_idx[:, 0] != tris_idx[:, 1])
        & (tris_idx[:, 1] != tris_idx[:, 2])
        & (tris_idx[:, 0] != tris_idx[:, 2])
    )
    if not np.all(good):
        tris_idx = tris_idx[good]
    disk_validation = validate_triangle_mesh(uniq, tris_idx)

    expected_volume = float(mask.sum() * hx * hy * thickness)
    volume_err = abs(disk_validation["signed_volume"] - expected_volume) / expected_volume
    watertight = bool(disk_validation["watertight"])
    info: dict[str, Any] = {
        "path": str(path.resolve()),
        "format": "binary STL (little-endian)",
        "threshold": threshold,
        "hx": hx,
        "hy": hy,
        "thickness": thickness,
        "z_range": [0.0, thickness],
        "raw_solid_cells": int(raw_mask.sum()),
        "solid_cells": int(mask.sum()),
        "n_cells": int(nx * ny),
        "threshold_volume_fraction": float(raw_mask.mean()),
        "solid_volume_fraction": float(mask.mean()),
        "connected_components_raw": int(ncomp),
        "component_sizes_raw_desc": ordered[:12],
        "kept_largest_component": bool(kept_largest),
        "dropped_cells": int(dropped),
        "expected_volume": expected_volume,
        "volume_relative_error": float(volume_err),
        "validation_pre_export": preliminary,
        "validation_readback": disk_validation,
        "watertight": watertight,
        "written": watertight,
        "file_bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
        "mask": mask,
    }
    if not watertight:
        path.unlink(missing_ok=True)
        info["file_bytes"] = 0
        info["sha256"] = None
        info["path"] = None
    return info

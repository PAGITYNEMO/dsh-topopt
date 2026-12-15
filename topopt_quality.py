#!/usr/bin/env python3
"""Threshold-geometry quality gate shared by run verification and op:"verify".

``verification.passed`` is not only a self-consistency statement.  A run also
has to clear this quality gate before its thresholded STL/mask may be reported
as a usable result:

  optimization_converged           metrics.converged is True (plateau or change_tol)
  threshold_no_cells_dropped       keep_largest_component dropped 0 cells
  threshold_volume_feasible        abs(V_threshold - V*) <= max(0.03, 0.10 * V*)
  threshold_compliance_reasonable  C_threshold / C_solid <= 100
  threshold_connectivity_ok        threshold solid touches a support boundary,
                                   covers every load node, and every solid cell
                                   is connected to a support boundary

These are deliberately generous safety bounds, not design criteria or an
optimality/KKT proof.  A run that fails a gate still returns its arrays,
metrics and artifacts (``ok: true``), but ``verification.passed=false``,
``status`` is ``quality_failed`` (or ``verification_failed`` when a
consistency check also fails), and top-level ``warnings`` explain why.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

# Thresholded volume fraction is allowed to differ from the filtered target:
# at least 0.03 absolute, or 10% of V*, whichever is larger.  The reference
# default run differs by 0.001389 (0.28% relative) and passes comfortably.
THRESHOLD_VOLUME_ABS_TOL = 0.03
THRESHOLD_VOLUME_REL_TOL = 0.10

# A threshold design more than 100x the compliance of the full-solid mesh is
# treated as structurally degraded (default: 1.56x; the P1 regression: 1.6e8x).
THRESHOLD_COMPLIANCE_RATIO_TO_SOLID_LIMIT = 100.0

QUALITY_CHECK_NAMES = (
    "optimization_converged",
    "threshold_no_cells_dropped",
    "threshold_volume_feasible",
    "threshold_compliance_reasonable",
    "threshold_connectivity_ok",
)


def threshold_volume_tolerance(volume_fraction: float) -> float:
    """Allowed |V_threshold - V*|: max(0.03, 10% of V*)."""
    return max(THRESHOLD_VOLUME_ABS_TOL, THRESHOLD_VOLUME_REL_TOL * abs(float(volume_fraction)))


def _boundary_nodes(edge: str, nx: int, ny: int) -> list[int]:
    """Node indices on one boundary edge of a (ny x nx)-cell structured mesh."""
    if edge == "left":
        return [j * (nx + 1) for j in range(ny + 1)]
    if edge == "right":
        return [j * (nx + 1) + nx for j in range(ny + 1)]
    if edge == "bottom":
        return list(range(nx + 1))
    if edge == "top":
        base = ny * (nx + 1)
        return [base + i for i in range(nx + 1)]
    return []


def threshold_connectivity(
    mask: np.ndarray,
    support_edges: Iterable[str],
    load_nodes: Iterable[int],
) -> dict[str, Any]:
    """Check the thresholded solid has a load path: supports -> solid -> load.

    Connectivity is at shared Q4 nodes: two solid cells touching at a node are
    in the same component (equivalently 8-connected cells).  A support edge is
    "touched" when at least one node on that edge belongs to a solid cell; a
    load node is "covered" when it belongs to a solid cell; all solid nodes
    must be in a component that contains a support boundary node.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be 2-D (ny,nx)")
    ny, nx = mask.shape
    nnode = (ny + 1) * (nx + 1)
    parent = list(range(nnode))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    solid = np.zeros(nnode, dtype=bool)
    for j, i in np.argwhere(mask):
        n0 = int(j * (nx + 1) + i)
        n1 = n0 + 1
        n2 = n0 + nx + 2
        n3 = n2 - 1
        solid[n0] = True
        solid[n1] = True
        solid[n2] = True
        solid[n3] = True
        union(n0, n1)
        union(n0, n2)
        union(n0, n3)

    support_node_set: set[int] = set()
    for edge in support_edges:
        support_node_set.update(_boundary_nodes(str(edge), nx, ny))
    support_hit = sorted(n for n in support_node_set if solid[n])
    support_roots = {find(n) for n in support_hit}

    loads = [int(n) for n in load_nodes]
    loads_touched = bool(loads) and all(0 <= n < nnode and bool(solid[n]) for n in loads)
    loads_connected = bool(
        loads_touched
        and support_hit
        and all(find(n) in support_roots for n in loads)
    )
    solid_nodes = np.flatnonzero(solid)
    solid_roots = {find(int(n)) for n in solid_nodes}
    all_solid_connected = bool(
        solid_nodes.size > 0 and solid_roots.issubset(support_roots)
    )
    ok = bool(
        solid_nodes.size > 0
        and support_hit
        and loads_touched
        and loads_connected
        and all_solid_connected
    )
    return {
        "ok": ok,
        "support_touched": bool(support_hit),
        "support_nodes_solid": len(support_hit),
        "loads_touched": bool(loads_touched),
        "loads_connected_to_support": bool(loads_connected),
        "all_solid_connected_to_support": bool(all_solid_connected),
        "solid_node_components": len(solid_roots),
        "load_nodes": loads,
    }


def evaluate_threshold_quality(
    *,
    converged: bool,
    termination: str,
    threshold_available: bool,
    stl_threshold: float | None = None,
    dropped_cells: int = 0,
    raw_solid_cells: int = 0,
    connected_components_raw: int = 0,
    threshold_volume_fraction: float = 0.0,
    volume_target: float = 0.0,
    threshold_compliance: float | None = None,
    solid_compliance: float | None = None,
    connectivity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the threshold-geometry quality gate; return a JSON-safe dict."""
    conn = connectivity or {}
    tol = threshold_volume_tolerance(volume_target)
    vol_error = abs(float(threshold_volume_fraction) - float(volume_target))
    vol_ok = bool(
        threshold_available and math.isfinite(vol_error) and vol_error <= tol
    )

    ratio: float | None = None
    if (
        threshold_compliance is not None
        and solid_compliance is not None
        and math.isfinite(float(solid_compliance))
        and float(solid_compliance) > 0
        and math.isfinite(float(threshold_compliance))
    ):
        ratio = float(threshold_compliance) / float(solid_compliance)
    comp_ok = bool(
        ratio is not None
        and math.isfinite(ratio)
        and ratio <= THRESHOLD_COMPLIANCE_RATIO_TO_SOLID_LIMIT
    )
    dropped_ok = bool(threshold_available and int(dropped_cells) == 0)
    conv_ok = bool(converged)
    conn_ok = bool(threshold_available and conn.get("ok") is True)

    threshold_text = f"rho >= {stl_threshold:g}" if stl_threshold is not None else "the threshold"
    issues: list[str] = []
    if not conv_ok:
        issues.append(
            f"optimization did not converge (termination={termination}, converged=false): "
            "the filtered density is an intermediate design; its threshold geometry and "
            "compliance are provisional"
        )
    if not dropped_ok:
        if threshold_available:
            issues.append(
                f"threshold mask: raw {threshold_text} has {int(connected_components_raw)} "
                f"4-connected component(s); keep_largest_component dropped "
                f"{int(dropped_cells)} of {int(raw_solid_cells)} solid cells "
                f"(threshold V={float(threshold_volume_fraction):.6g} vs target {float(volume_target):g})"
            )
        else:
            issues.append("threshold geometry is unavailable (no accepted threshold mask/STL)")
    if threshold_available and not vol_ok:
        issues.append(
            f"threshold mask volume fraction {float(threshold_volume_fraction):.6g} is "
            f"{vol_error:.6g} away from target {float(volume_target):g} (tolerance {tol:.6g}): "
            "the threshold design is not volume-feasible"
        )
    if threshold_available and not comp_ok:
        comp_txt = (
            f"{float(threshold_compliance):.6g} = {ratio:.6g}x the full-solid baseline"
            if ratio is not None
            else "unavailable/not finite"
        )
        issues.append(
            f"threshold mask compliance {comp_txt} (limit "
            f"{THRESHOLD_COMPLIANCE_RATIO_TO_SOLID_LIMIT:g}x): the threshold geometry is "
            "structurally degraded (likely disintegrated or detached from supports)"
        )
    if threshold_available and not conn_ok:
        parts: list[str] = []
        if not conn.get("support_touched"):
            parts.append("does not touch any support boundary")
        if not conn.get("loads_touched"):
            parts.append(f"does not cover the load node(s) {conn.get('load_nodes', [])}")
        elif not conn.get("loads_connected_to_support"):
            parts.append("load node(s) are not connected to a support boundary through solid cells")
        if conn.get("support_touched") and not conn.get("all_solid_connected_to_support"):
            parts.append(
                f"{int(conn.get('solid_node_components', 0))} solid component(s) are not "
                "connected to any support boundary (floating material)"
            )
        if not parts:
            parts.append("threshold mask has no valid load path")
        issues.append("threshold mask load path broken: " + "; ".join(parts))
    checks = {
        "optimization_converged": conv_ok,
        "threshold_no_cells_dropped": dropped_ok,
        "threshold_volume_feasible": vol_ok,
        "threshold_compliance_reasonable": comp_ok,
        "threshold_connectivity_ok": conn_ok,
    }
    passed = bool(all(checks.values()))
    return {
        "passed": passed,
        "checks": checks,
        "converged": conv_ok,
        "termination": str(termination),
        "threshold_available": bool(threshold_available),
        "dropped_cells": int(dropped_cells),
        "raw_solid_cells": int(raw_solid_cells),
        "connected_components_raw": int(connected_components_raw),
        "threshold_volume_fraction": float(threshold_volume_fraction),
        "volume_target": float(volume_target),
        "threshold_volume_abs_error": float(vol_error),
        "threshold_volume_tolerance": float(tol),
        "threshold_compliance": None if threshold_compliance is None else float(threshold_compliance),
        "solid_compliance": None if solid_compliance is None else float(solid_compliance),
        "threshold_compliance_ratio_to_solid": ratio,
        "threshold_compliance_ratio_limit_to_solid": THRESHOLD_COMPLIANCE_RATIO_TO_SOLID_LIMIT,
        "connectivity": conn,
        "issues": issues,
    }

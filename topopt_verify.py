#!/usr/bin/env python3
"""Independent verification of a completed dsh-topopt run, using files on disk.

`verify` re-reads manifest.json, the NPZ arrays and design.stl, checks artifact
hashes, re-solves the Q4 FEA for the filtered density and for the thresholded
binary mask, and compares every recomputed number with the manifest.  It does
not re-run the optimizer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from stl_utils import read_binary_stl, validate_triangle_mesh
from topopt_artifacts import sha256_file
from topopt_core import FEM2D, Mesh2D
from topopt_quality import (
    QUALITY_CHECK_NAMES,
    evaluate_threshold_quality,
    threshold_connectivity,
)
from topopt_run import MANIFEST_SCHEMA, json_safe
from topopt_spec import TopOptError, parse_spec


def _validate_stl_file(path: Path) -> dict[str, Any]:
    """Re-index the binary STL read from disk by exact float32 vertex position."""
    _, corners = read_binary_stl(path)
    flat = corners.reshape(-1, 3)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    tris = inv.reshape(-1, 3).astype(np.int64)
    good = (
        (tris[:, 0] != tris[:, 1])
        & (tris[:, 1] != tris[:, 2])
        & (tris[:, 0] != tris[:, 2])
    )
    if not np.all(good):
        tris = tris[good]
    val = validate_triangle_mesh(uniq, tris)
    val["file_bytes"] = int(path.stat().st_size)
    return val


def _resolve_out_dir(raw: Any, cwd: Path) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise TopOptError(
            "INVALID_ARGUMENT",
            "verify requires args.out_dir (the directory returned as artifacts.dir by a run)",
            'Example: topopt({op:"verify", args:{out_dir:"topopt-out/cantilever-..."}}).',
        )
    p = Path(raw.strip())
    if not p.is_absolute():
        p = cwd / p
    return p.resolve()


def verify_run(args: Any, cwd: str | Path) -> dict[str, Any]:
    """Verify one run directory; returns ok:true with passed:true/false and check details."""
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise TopOptError("INVALID_ARGUMENT", "args must be a JSON object")
    cwd_path = Path(cwd).expanduser().resolve()
    out_dir = _resolve_out_dir(args.get("out_dir"), cwd_path)
    manifest_path = out_dir / "manifest.json"
    if not out_dir.is_dir():
        raise TopOptError(
            "MANIFEST_NOT_FOUND",
            f"run directory does not exist: {out_dir}",
            "Pass the artifacts.dir path returned by a completed topopt run.",
        )
    if not manifest_path.is_file():
        raise TopOptError(
            "MANIFEST_NOT_FOUND",
            f"no manifest.json in {out_dir}",
            "Pass the artifacts.dir of a completed dsh-topopt run; verify cannot reconstruct the spec without its manifest.",
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise TopOptError(
            "MANIFEST_UNREADABLE", f"could not parse {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise TopOptError(
            "MANIFEST_UNSUPPORTED",
            f"{manifest_path} is not a {MANIFEST_SCHEMA} manifest (got "
            f"{manifest.get('schema_version') if isinstance(manifest, dict) else type(manifest).__name__})",
            "Re-run topopt with this version of the plugin to produce a current manifest.",
        )
    spec = parse_spec(manifest.get("spec") or {})
    metrics = manifest.get("metrics") or {}
    verification = manifest.get("verification") or {}

    checks: dict[str, bool] = {}
    errors: list[str] = []
    recomputed: dict[str, Any] = {}

    # -- 1. artifact presence and hashes -----------------------------------
    entries = manifest.get("artifacts") or []
    present_ok = True
    hash_ok = True
    seen_names: set[str] = set()
    for entry in entries:
        name = entry.get("name")
        file_name = entry.get("file")
        seen_names.add(str(name))
        p = out_dir / str(file_name)
        if not p.is_file():
            present_ok = False
            hash_ok = False
            errors.append(f"missing artifact: {file_name}")
            continue
        if int(p.stat().st_size) != int(entry.get("bytes", -1)):
            hash_ok = False
            errors.append(f"size mismatch: {file_name}")
        elif sha256_file(p) != entry.get("sha256"):
            hash_ok = False
            errors.append(f"sha256 mismatch: {file_name}")
    required_files = {
        "density_preview_png",
        "density_raw_png",
        "density_npy",
        "design_variables_npy",
        "result_npz",
        "solid_mask_npy",
        "history_csv",
    }
    checks["artifacts_present"] = bool(present_ok and required_files.issubset(seen_names))
    checks["artifact_hashes_match"] = bool(hash_ok and present_ok and len(entries) > 0)
    if len(entries) == 0:
        errors.append("manifest lists no artifacts")

    # -- 2. reload NPZ and re-solve the filtered density --------------------
    npz_path = out_dir / "topopt_result.npz"
    density: np.ndarray | None = None
    mask: np.ndarray | None = None
    fem: FEM2D | None = None
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            npz_keys = sorted(z.files)
            density = np.asarray(z["density"], dtype=float)
            x_design = np.asarray(z["design_variables"], dtype=float)
            mask = np.asarray(z["solid_mask"]).astype(bool)
            hist_iter = np.asarray(z["history_iter"]).astype(np.int64)
            hist_c = np.asarray(z["history_compliance"], dtype=float)
        shape_ok = bool(
            density.shape == (spec.ny, spec.nx)
            and x_design.shape == (spec.ny, spec.nx)
            and mask.shape == (spec.ny, spec.nx)
            and hist_iter.size == hist_c.size
            and hist_iter.size == int(metrics.get("evaluations", -1))
            and set(
                [
                    "density",
                    "design_variables",
                    "solid_mask",
                    "history_iter",
                    "history_compliance",
                ]
            ).issubset(npz_keys)
        )
        checks["npz_keys_shape"] = shape_ok
        if not shape_ok:
            errors.append("NPZ keys/shapes do not match the manifest mesh/spec")
        if density is not None and shape_ok:
            finite = bool(
                np.all(np.isfinite(density))
                and density.min() >= -1e-12
                and density.max() <= 1.0 + 1e-12
            )
            checks["density_in_unit_range"] = finite
            if finite:
                fem = FEM2D(spec, Mesh2D(spec.domain, spec.nx, spec.ny))
                sol = fem.solve_density(density.ravel())
                vol = float(density.mean())
                c_rel = abs(sol["compliance"] - float(metrics["final_compliance"])) / max(
                    abs(float(metrics["final_compliance"])), 1e-300
                )
                recomputed["density"] = {
                    "compliance": float(sol["compliance"]),
                    "compliance_rel_diff": float(c_rel),
                    "volume_fraction": vol,
                    "residual_rel": float(sol["residual_rel"]),
                    "energy_rel": float(sol["energy_rel"]),
                }
                checks["density_compliance_recomputed"] = bool(c_rel <= 1e-8)
                checks["density_volume_matches"] = bool(
                    abs(vol - float(metrics["volume_fraction"])) <= 1e-9
                )
                checks["density_residual_ok"] = bool(sol["residual_rel"] <= 1e-8)
        else:
            checks["density_in_unit_range"] = False
    except Exception as exc:
        checks["npz_keys_shape"] = False
        errors.append(f"could not reload topopt_result.npz: {type(exc).__name__}: {exc}")

    # default all recompute checks to False when they could not run
    for name in [
        "density_compliance_recomputed",
        "density_volume_matches",
        "density_residual_ok",
        "density_in_unit_range",
    ]:
        checks.setdefault(name, False)

    # -- 3. history bookkeeping --------------------------------------------
    if density is not None and "hist_iter" in locals() and "hist_c" in locals():
        try:
            best_iter = int(metrics.get("best_iter", -1))
            final_from_hist = float(hist_c[best_iter]) if 0 <= best_iter < hist_c.size else float("nan")
            hist_ok = bool(
                hist_iter.size >= 1
                and int(hist_iter[0]) == 0
                and int(hist_iter[-1]) == int(metrics.get("iterations", -2))
                and int(best_iter) < hist_c.size
                and math.isfinite(final_from_hist)
                and abs(final_from_hist - float(metrics["final_compliance"]))
                <= 1e-10 * max(abs(float(metrics["final_compliance"])), 1.0)
            )
            checks["history_consistent"] = hist_ok
            recomputed["history"] = {
                "evaluations": int(hist_iter.size),
                "iterations": int(hist_iter[-1]),
                "best_iter": best_iter,
                "final_compliance_from_history": final_from_hist,
            }
            if not hist_ok:
                errors.append("history arrays disagree with manifest metrics")
        except Exception as exc:
            checks["history_consistent"] = False
            errors.append(f"history check failed: {type(exc).__name__}: {exc}")
    else:
        checks["history_consistent"] = False

    # -- 4. threshold mask rule + STL readback ------------------------------
    raw_mask: np.ndarray | None = None
    expected_mask: np.ndarray | None = None
    raw_solid_cells = 0
    dropped_recomputed = 0
    ncomp_raw = 0
    if density is not None and mask is not None:
        raw_mask = density >= spec.stl_threshold
        labels, ncomp_all = ndimage.label(raw_mask)
        ncomp_raw = int(ncomp_all)
        expected = raw_mask.copy()
        if spec.keep_largest_component and raw_mask.any() and ncomp_all > 1:
            sizes = np.bincount(labels.ravel())[1:]
            expected = labels == (int(np.argmax(sizes)) + 1)
        expected_mask = expected
        raw_solid_cells = int(raw_mask.sum())
        dropped_recomputed = int(raw_mask.sum() - expected.sum())
        checks["threshold_mask_matches_rule"] = bool(np.array_equal(expected, mask))
        if not checks["threshold_mask_matches_rule"]:
            errors.append("solid_mask does not equal the documented threshold/keep-largest rule")
    else:
        checks["threshold_mask_matches_rule"] = False

    stl_path = out_dir / "design.stl"
    stl_expected = verification.get("stl") or {}
    if stl_path.is_file():
        try:
            val = _validate_stl_file(stl_path)
            checks["stl_watertight"] = bool(
                val["watertight"]
                and val["boundary_edges"] == 0
                and val["nonmanifold_edges"] == 0
                and val["nonmanifold_vertices"] == 0
            )
            checks["stl_matches_manifest"] = bool(
                val["n_triangles"] == stl_expected.get("n_triangles")
                and val["n_vertices"] == stl_expected.get("n_vertices")
                and val["n_used_vertices"] == stl_expected.get("n_used_vertices")
                and abs(float(val["signed_volume"]) - float(stl_expected.get("signed_volume", float("nan"))))
                <= 1e-9 * max(abs(float(val["signed_volume"])), 1.0)
            )
            volume_ok = False
            volume_rel = None
            if mask is not None and mask.any():
                expected_volume = (
                    float(mask.sum())
                    * spec.domain.Lx
                    / spec.nx
                    * spec.domain.Ly
                    / spec.ny
                    * spec.domain.thickness
                )
                volume_rel = abs(float(val["signed_volume"]) - expected_volume) / expected_volume
                volume_ok = bool(volume_rel <= 1e-5)
            checks["stl_volume_matches_mask"] = volume_ok
            recomputed["stl"] = {
                "n_triangles": val["n_triangles"],
                "n_used_vertices": val["n_used_vertices"],
                "boundary_edges": val["boundary_edges"],
                "nonmanifold_edges": val["nonmanifold_edges"],
                "nonmanifold_vertices": val["nonmanifold_vertices"],
                "watertight": val["watertight"],
                "signed_volume": val["signed_volume"],
                "volume_relative_error": volume_rel,
                "euler_characteristic": val["euler_characteristic"],
            }
            if not checks["stl_watertight"]:
                errors.append("design.stl is not a closed oriented manifold on readback")
        except Exception as exc:
            for name in ("stl_watertight", "stl_matches_manifest", "stl_volume_matches_mask"):
                checks[name] = False
            errors.append(f"STL readback failed: {type(exc).__name__}: {exc}")
    else:
        for name in ("stl_watertight", "stl_matches_manifest", "stl_volume_matches_mask"):
            checks[name] = False
        if stl_expected.get("available") is True or stl_expected.get("written") is True:
            errors.append("design.stl is missing although the manifest lists it as available")

    # -- 5. threshold design recomputation ---------------------------------
    threshold_expected = verification.get("threshold_design") or {}
    threshold_compliance_value: float | None = None
    if fem is not None and mask is not None and bool(mask.any()):
        try:
            bsol = fem.solve_density(mask.astype(float).ravel())
            threshold_compliance_value = float(bsol["compliance"])
            c_exp = threshold_expected.get("compliance")
            c_rel = (
                abs(bsol["compliance"] - float(c_exp)) / max(abs(float(c_exp)), 1e-300)
                if isinstance(c_exp, (int, float))
                else float("inf")
            )
            recomputed["threshold"] = {
                "compliance": float(bsol["compliance"]),
                "compliance_rel_diff": float(c_rel),
                "volume_fraction": float(mask.mean()),
                "residual_rel": float(bsol["residual_rel"]),
            }
            checks["threshold_compliance_recomputed"] = bool(c_rel <= 1e-8)
            checks["threshold_volume_matches"] = bool(
                isinstance(threshold_expected.get("volume_fraction"), (int, float))
                and abs(float(mask.mean()) - float(threshold_expected["volume_fraction"])) <= 1e-9
            )
        except Exception as exc:
            checks["threshold_compliance_recomputed"] = False
            checks["threshold_volume_matches"] = False
            errors.append(f"threshold FEA failed: {type(exc).__name__}: {exc}")
    else:
        checks["threshold_compliance_recomputed"] = False
        checks["threshold_volume_matches"] = False
        if threshold_expected.get("available") is True:
            errors.append("solid_mask is missing/empty but the manifest reports a threshold design")

    # -- 6. threshold-geometry quality gate (same policy as run) -----------
    solid_compliance_recomputed: float | None = None
    if fem is not None:
        try:
            solid_compliance_recomputed = float(
                fem.solve_E(np.full(spec.nx * spec.ny, spec.material.E))["compliance"]
            )
            recomputed["solid_compliance"] = solid_compliance_recomputed
        except Exception as exc:
            errors.append(f"solid-baseline recompute failed: {type(exc).__name__}: {exc}")

    quality_available = bool(fem is not None and mask is not None and bool(mask.any()))
    try:
        conn_mask = mask if mask is not None else np.zeros((spec.ny, spec.nx), dtype=bool)
        load_nodes = (
            [int(load["node"]) for load in fem.snapped_loads] if fem is not None else []
        )
        connectivity = threshold_connectivity(
            conn_mask, [sup["edge"] for sup in spec.supports], load_nodes
        )
    except Exception as exc:
        connectivity = {"ok": False, "load_nodes": []}
        errors.append(f"threshold connectivity check failed: {type(exc).__name__}: {exc}")

    quality = evaluate_threshold_quality(
        converged=bool(
            metrics.get("converged") is True
            and metrics.get("termination") in ("plateau", "change_tol")
        ),
        termination=str(metrics.get("termination")),
        threshold_available=quality_available,
        stl_threshold=float(spec.stl_threshold),
        dropped_cells=int(dropped_recomputed),
        raw_solid_cells=int(raw_solid_cells),
        connected_components_raw=int(ncomp_raw),
        threshold_volume_fraction=float(expected_mask.mean())
        if expected_mask is not None
        else 0.0,
        volume_target=float(spec.volume_fraction),
        threshold_compliance=threshold_compliance_value,
        solid_compliance=solid_compliance_recomputed,
        connectivity=connectivity,
    )
    checks.update(quality["checks"])
    for issue in quality["issues"]:
        if issue not in errors:
            errors.append(issue)

    passed = bool(all(checks.values()))
    consistency_ok = all(
        ok for name, ok in checks.items() if name not in QUALITY_CHECK_NAMES
    )
    status = "ok" if passed else ("quality_failed" if consistency_ok else "verification_failed")
    response = {
        "ok": True,
        "op": "verify",
        "out_dir": str(out_dir),
        "run_id": manifest.get("run_id"),
        "passed": passed,
        "status": status,
        "n_checks": len(checks),
        "checks": checks,
        "quality": quality,
        "recomputed": recomputed,
        "errors": errors,
        "manifest_path": str(manifest_path.resolve()),
        "notes": [
            "verify re-reads manifest.json, NPZ and design.stl from disk, checks sha256 hashes "
            "and re-solves the Q4 FEA for both the filtered density and the binary threshold mask; "
            "it also re-applies the threshold-geometry quality gate (converged, dropped cells, "
            "threshold volume, threshold compliance sanity, support/load connectivity) and does "
            "not re-run the optimizer",
        ],
    }
    return json_safe(response)

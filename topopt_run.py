#!/usr/bin/env python3
"""Run orchestration for dsh-topopt: args -> spec -> SIMP -> artifacts -> manifest."""

from __future__ import annotations

import json
import math
import os
import platform
import re
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy

from stl_utils import extract_design_stl
from topopt_artifacts import (
    ARTIFACT_FILES,
    save_convergence_png,
    save_density_preview,
    sha256_file,
    write_density_raw_png,
    write_history_csv,
)
from topopt_core import FEM2D, Mesh2D, optimize_2d
from topopt_quality import (
    QUALITY_CHECK_NAMES,
    evaluate_threshold_quality,
    threshold_connectivity,
)
from topopt_spec import Spec2D, TopOptError, parse_spec

PLUGIN_NAME = "@local/dsh-topopt"
PLUGIN_VERSION = "0.1.0"
MANIFEST_SCHEMA = "dsh-topopt-manifest/1"

CAVEATS = [
    "continuous SIMP filtered-density design: the thresholded STL is a derived binary geometry "
    "with its own compliance and volume fraction (see verification.threshold_design); "
    "the two numbers must not be conflated",
    "verification.passed is a consistency + threshold-geometry quality gate, not a design "
    "certificate: it requires converged=true, keep_largest_component dropped 0 cells, "
    "abs(V_threshold - V*) <= max(0.03, 0.10*V*), C_threshold/C_solid <= 100, and a threshold "
    "solid connected from a support boundary to every load node; a failed gate gives status "
    "quality_failed and warnings while metrics/artifacts remain on disk (treat the STL as provisional)",
    "local optimum from a uniform initial design using optimality criteria; "
    "'converged' means the compliance plateaued, not a KKT certificate",
    "2-D plane-stress, single material, single load case; no stress, buckling, fatigue, "
    "thermal or manufacturing constraints; not a manufacturing certificate",
    "mesh-dependent: default filter radius = 2h (so a finer mesh gets a smaller physical radius) "
    "and must be >= 1.5h; holding rmin=0.033333 fixed, 120x60 -> 160x80 changes final C by +1.02% "
    "(see README); no mesh-independence claim",
    "design.stl is a voxel-extruded staircase solid (ny x nx x 1 cells), not a smooth B-rep; "
    "dsh-brep.import does not accept STL and there is no B-rep round-trip in v0.1",
]

_TOOL_ARGS = {"spec", "spec_path", "out_dir", "overwrite", "run_id"}
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def json_safe(value: Any) -> Any:
    """Normalise numpy scalars, non-finite floats and -0.0 for lossless JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        if not math.isfinite(f):
            return None
        return 0.0 if f == 0 else f
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    try:
        import matplotlib

        env["matplotlib"] = matplotlib.__version__
    except Exception:
        env["matplotlib"] = None
    return env


def _slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._").lower()
    s = re.sub(r"-{2,}", "-", s)
    return s[:40] or "run"


def _load_run_args(args: Any, cwd: Path) -> Spec2D:
    """Accept {spec}, {spec_path} or inline spec fields and parse the spec."""
    if not isinstance(args, dict):
        raise TopOptError(
            "INVALID_ARGUMENT",
            "args must be a JSON object",
            'Use {"op":"run","args":{"spec":{...},"out_dir":"..."}} or omit spec for the default cantilever.',
        )
    has_spec = "spec" in args
    has_path = "spec_path" in args
    if has_spec and has_path:
        raise TopOptError(
            "INVALID_ARGUMENT",
            "pass either args.spec or args.spec_path, not both",
        )
    inline = {k: v for k, v in args.items() if k not in _TOOL_ARGS}
    if (has_spec or has_path) and inline:
        raise TopOptError(
            "INVALID_ARGUMENT",
            "cannot combine args.spec/spec_path with inline spec fields: "
            + ", ".join(sorted(inline)),
            "Put the whole spec inside args.spec (or omit spec and pass the fields inline).",
        )
    if has_spec:
        raw = args["spec"]
    elif has_path:
        raw_path = args["spec_path"]
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise TopOptError("INVALID_ARGUMENT", "args.spec_path must be a non-empty string")
        p = Path(raw_path.strip())
        if not p.is_absolute():
            p = cwd / p
        p = p.resolve()
        if not p.is_file():
            raise TopOptError(
                "SPEC_NOT_FOUND",
                f"spec file not found: {p}",
                "Pass a path relative to the session cwd, or pass the spec inline as args.spec.",
            )
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TopOptError(
                "INVALID_SPEC",
                f"spec file {p} is not valid JSON: {exc}",
            ) from exc
        except OSError as exc:
            raise TopOptError("SPEC_NOT_FOUND", f"could not read spec file {p}: {exc}") from exc
    else:
        raw = inline
    return parse_spec(raw)


def _resolve_output(
    args: dict[str, Any], cwd: Path, spec: Spec2D
) -> tuple[Path, str]:
    """Resolve out_dir / run_id and enforce the non-empty-directory guard."""
    overwrite = args.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise TopOptError("INVALID_ARGUMENT", "args.overwrite must be a boolean (true/false)")
    run_id_arg = args.get("run_id")
    if run_id_arg is not None:
        if not isinstance(run_id_arg, str) or not _RUN_ID_RE.fullmatch(run_id_arg):
            raise TopOptError(
                "INVALID_ARGUMENT",
                "args.run_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}",
                'Example run_id: "cantilever-run1".',
            )
    raw = args.get("out_dir")
    if raw is not None:
        if not isinstance(raw, str) or not raw.strip():
            raise TopOptError("INVALID_ARGUMENT", "args.out_dir must be a non-empty path string")
        p = Path(raw.strip())
        if not p.is_absolute():
            p = cwd / p
        p = p.resolve()
        if p.exists() and not p.is_dir():
            raise TopOptError(
                "OUT_DIR_INVALID",
                f"out_dir exists and is not a directory: {p}",
                "Pass a directory path (new or empty) for out_dir.",
            )
        if p.exists() and any(p.iterdir()) and not overwrite:
            raise TopOptError(
                "OUT_DIR_NOT_EMPTY",
                f"out_dir is not empty: {p}",
                "Choose a new out_dir, or pass args.overwrite=true to overwrite topopt's own "
                "artifact files in this directory (other files are left untouched).",
            )
        p.mkdir(parents=True, exist_ok=True)
        run_id = run_id_arg or _slugify(p.name)
        return p, run_id

    base = cwd / "topopt-out"
    base.mkdir(parents=True, exist_ok=True)
    if run_id_arg is not None:
        p = base / run_id_arg
        if p.exists() and any(p.iterdir()) and not overwrite:
            raise TopOptError(
                "OUT_DIR_NOT_EMPTY",
                f"out_dir is not empty: {p}",
                "Choose a new run_id, or pass args.overwrite=true.",
            )
        p.mkdir(parents=True, exist_ok=True)
        return p, run_id_arg

    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    for _ in range(8):
        rid = f"{_slugify(spec.name)}-{stamp}-{secrets.token_hex(2)}"
        p = base / rid
        try:
            p.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return p, rid
    raise TopOptError(
        "OUT_DIR_INVALID",
        f"could not allocate a fresh run directory under {base}",
        "Pass an explicit args.out_dir instead.",
    )


def _write_outputs(
    spec: Spec2D,
    result: dict[str, Any],
    out_dir: Path,
    run_id: str,
    total_started: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write all artifacts, verify them from disk, and return (manifest, response)."""
    out_dir = Path(out_dir)
    density = np.asarray(result["density"], dtype=np.float64)
    x_design = np.asarray(result["design_variables"], dtype=np.float64)
    history = result["history"]
    metrics = dict(result["metrics"])
    baselines = dict(result["baselines"])
    ny, nx = density.shape
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- arrays / CSV -------------------------------------------------------
    np.save(out_dir / "density_final.npy", density)
    np.save(out_dir / "design_variables.npy", x_design)
    write_history_csv(out_dir / "history.csv", history)

    # -- threshold STL ------------------------------------------------------
    stl_info: dict[str, Any] | None = None
    stl_error: str | None = None
    mask = np.zeros((ny, nx), dtype=bool)
    try:
        info = extract_design_stl(
            density,
            spec.domain.Lx,
            spec.domain.Ly,
            spec.domain.thickness,
            spec.stl_threshold,
            spec.keep_largest_component,
            out_dir / "design.stl",
        )
        mask = np.asarray(info.pop("mask"), dtype=bool)
        stl_info = info
        # Promote the readback validation numbers to top-level STL fields so
        # consumers can read verification.stl.boundary_edges directly.
        readback = info.get("validation_readback") or {}
        for key in (
            "n_triangles",
            "n_vertices",
            "n_used_vertices",
            "n_edges",
            "boundary_edges",
            "nonmanifold_edges",
            "nonmanifold_vertices",
            "bad_orientation_pairs",
            "oriented",
            "watertight",
            "signed_volume",
            "surface_area",
            "bbox",
            "euler_characteristic",
        ):
            info[key] = readback.get(key)
    except Exception as exc:  # keep density artefacts even if STL extraction fails
        stl_error = f"{type(exc).__name__}: {exc}"
        if (out_dir / "design.stl").exists():
            (out_dir / "design.stl").unlink(missing_ok=True)

    # -- recompute the actual thresholded geometry -------------------------
    tfem = FEM2D(spec, Mesh2D(spec.domain, spec.nx, spec.ny))
    threshold_design: dict[str, Any]
    if mask.any():
        bsol = tfem.solve_density(mask.astype(float).ravel())
        threshold_design = {
            "available": True,
            "rule": f"rho >= {spec.stl_threshold:g}; keep_largest_component="
            f"{str(spec.keep_largest_component).lower()}",
            "kept_largest_component": bool(
                stl_info is not None and stl_info.get("kept_largest_component")
            ),
            "compliance": float(bsol["compliance"]),
            "volume_fraction": float(mask.mean()),
            "residual_rel": float(bsol["residual_rel"]),
            "energy_rel": float(bsol["energy_rel"]),
            "compliance_ratio_to_solid": float(bsol["compliance"])
            / float(baselines["solid_compliance"]),
            "compliance_ratio_to_uniform_vf": float(bsol["compliance"])
            / float(baselines["uniform_vf_compliance"]),
            "note": "binary-threshold reconstruction: a different design from the filtered gray field",
        }
    else:
        threshold_design = {
            "available": False,
            "reason": stl_error
            or f"threshold {spec.stl_threshold:g} leaves no solid cells",
            "volume_fraction": float(mask.mean()),
        }

    np.save(out_dir / "solid_mask.npy", mask.astype(np.uint8))

    hist_iter = np.asarray([r["iter"] for r in history], dtype=np.int64)
    hist_c = np.asarray([r["compliance"] for r in history], dtype=np.float64)
    hist_vf = np.asarray([r["volume_fraction"] for r in history], dtype=np.float64)
    hist_gray = np.asarray([r["grayness"] for r in history], dtype=np.float64)
    hist_change = np.asarray([r["max_change"] for r in history], dtype=np.float64)
    hist_res = np.asarray([r["residual_rel"] for r in history], dtype=np.float64)
    npz_path = out_dir / "topopt_result.npz"
    np.savez_compressed(
        npz_path,
        density=density,
        design_variables=x_design,
        solid_mask=mask.astype(np.uint8),
        history_iter=hist_iter,
        history_compliance=hist_c,
        history_volume_fraction=hist_vf,
        history_grayness=hist_gray,
        history_max_change=hist_change,
        history_residual_rel=hist_res,
        meta_mesh_nx=np.int64(nx),
        meta_mesh_ny=np.int64(ny),
        meta_Lx=np.float64(spec.domain.Lx),
        meta_Ly=np.float64(spec.domain.Ly),
        meta_thickness=np.float64(spec.domain.thickness),
        meta_volume_target=np.float64(spec.volume_fraction),
        meta_stl_threshold=np.float64(spec.stl_threshold),
        meta_filter_radius=np.float64(spec.filter.radius),
    )

    # -- previews -----------------------------------------------------------
    write_density_raw_png(out_dir / "density_raw.png", density)
    preview_renderer = save_density_preview(out_dir / "density_preview.png", spec, result)
    convergence_ok = save_convergence_png(out_dir / "convergence.png", spec, result)
    if not convergence_ok:
        (out_dir / "convergence.png").unlink(missing_ok=True)

    # -- hash artifacts -----------------------------------------------------
    entries: list[dict[str, Any]] = []
    files_present: dict[str, bool] = {}
    for name, filename in ARTIFACT_FILES.items():
        p = out_dir / filename
        if p.is_file():
            entries.append(
                {
                    "name": name,
                    "file": filename,
                    "path": str(p.resolve()),
                    "bytes": int(p.stat().st_size),
                    "sha256": sha256_file(p),
                }
            )
            files_present[name] = True
        else:
            files_present[name] = False

    # -- independent round-trip checks from disk ---------------------------
    with np.load(npz_path, allow_pickle=False) as z:
        npz_keys = sorted(z.files)
        d_reload = np.asarray(z["density"])
        x_reload = np.asarray(z["design_variables"])
        mask_reload = np.asarray(z["solid_mask"]).astype(bool)
    npz_roundtrip = bool(
        d_reload.shape == density.shape
        and np.array_equal(d_reload, density)
        and np.array_equal(x_reload, x_design)
        and np.array_equal(mask_reload, mask)
    )
    re_sol = tfem.solve_density(d_reload.ravel())
    compliance_rel_diff = abs(re_sol["compliance"] - metrics["final_compliance"]) / max(
        abs(metrics["final_compliance"]), 1e-300
    )

    stl_ok = bool(
        stl_info is not None
        and stl_info.get("written") is True
        and stl_info.get("watertight") is True
        and stl_info.get("validation_readback", {}).get("boundary_edges") == 0
        and stl_info.get("validation_readback", {}).get("nonmanifold_edges") == 0
        and stl_info.get("validation_readback", {}).get("nonmanifold_vertices") == 0
    )
    checks: dict[str, bool] = {
        "volume_feasible": bool(abs(metrics["volume_fraction"] - spec.volume_fraction) <= 1e-4),
        "compliance_reduced": bool(
            metrics["final_compliance"] < metrics["initial_compliance"]
        ),
        "equilibrium": bool(metrics["residual_rel"] <= 1e-8),
        "energy_consistent": bool(metrics["energy_rel"] <= 1e-8),
        "stl_watertight": stl_ok,
        "stl_volume_match": bool(stl_ok and stl_info["volume_relative_error"] <= 1e-5),
        "threshold_analysis_ok": bool(
            threshold_design.get("available") is True
            and threshold_design.get("residual_rel", 1.0) <= 1e-8
            and threshold_design.get("compliance", 0.0) > 0
        ),
        "npz_roundtrip": npz_roundtrip,
        "density_recompute_matches": bool(compliance_rel_diff <= 1e-10 and re_sol["residual_rel"] <= 1e-8),
        "artifact_files_present": bool(
            all(
                files_present.get(key, False)
                for key in [
                    "density_preview_png",
                    "density_raw_png",
                    "density_npy",
                    "design_variables_npy",
                    "result_npz",
                    "solid_mask_npy",
                    "history_csv",
                ]
            )
        ),
    }
    # Threshold-geometry quality gate: consistency checks above say "the
    # numbers on disk agree with the model"; these checks say "the derived
    # threshold geometry is usable enough to call verified".
    connectivity = threshold_connectivity(
        mask,
        [sup["edge"] for sup in spec.supports],
        [int(load["node"]) for load in result["snapped_loads"]],
    )
    quality = evaluate_threshold_quality(
        converged=bool(metrics.get("converged")),
        termination=str(metrics.get("termination")),
        threshold_available=bool(threshold_design.get("available")),
        stl_threshold=float(spec.stl_threshold),
        dropped_cells=int(stl_info.get("dropped_cells", 0)) if stl_info is not None else 0,
        raw_solid_cells=int(stl_info.get("raw_solid_cells", 0)) if stl_info is not None else 0,
        connected_components_raw=int(stl_info.get("connected_components_raw", 0))
        if stl_info is not None
        else 0,
        threshold_volume_fraction=float(
            threshold_design.get("volume_fraction", float(mask.mean()))
        ),
        volume_target=float(spec.volume_fraction),
        threshold_compliance=threshold_design.get("compliance"),
        solid_compliance=float(baselines["solid_compliance"]),
        connectivity=connectivity,
    )
    checks.update(quality["checks"])
    passed = bool(all(checks.values()))
    consistency_ok = all(
        ok for name, ok in checks.items() if name not in QUALITY_CHECK_NAMES
    )
    status = "ok" if passed else ("quality_failed" if consistency_ok else "verification_failed")

    stl_public: dict[str, Any]
    if stl_info is not None:
        stl_public = {"available": True, **stl_info}
    else:
        stl_public = {"available": False, "error": stl_error}

    npz_info = {
        "file": "topopt_result.npz",
        "keys": npz_keys,
        "shapes": {
            "density": list(density.shape),
            "design_variables": list(x_design.shape),
            "solid_mask": list(mask.shape),
            "history_iter": [int(hist_iter.size)],
        },
        "dtypes": {
            "density": str(density.dtype),
            "design_variables": str(x_design.dtype),
            "solid_mask": "uint8",
        },
        "roundtrip": npz_roundtrip,
        "recomputed_compliance": float(re_sol["compliance"]),
        "compliance_rel_diff": float(compliance_rel_diff),
        "note": "NPZ reloaded from disk and FEA re-solved for the returned density field",
    }
    verification = {
        "passed": passed,
        "checks": checks,
        "quality": quality,
        "stl": stl_public,
        "threshold_design": threshold_design,
        "npz": npz_info,
    }

    warnings = list(spec.warnings())
    if stl_error:
        warnings.append(
            f"design.stl was not produced ({stl_error}); the density field/NPZ remain valid, "
            "but there is no accepted threshold geometry for this run"
        )
    elif stl_info is not None and not stl_ok:
        warnings.append(
            "threshold STL failed the watertight readback check; design.stl was removed. "
            "Try another stl_threshold or a finer mesh; do not treat this threshold geometry "
            "as a closed solid"
        )
    if not checks["volume_feasible"]:
        warnings.append(
            f"returned volume fraction {metrics['volume_fraction']:.6g} differs from the target "
            f"{spec.volume_fraction:g} by {metrics['volume_abs_error']:.3g}"
        )
    for issue in quality.get("issues", []):
        if issue not in warnings:
            warnings.append(issue)
    if preview_renderer != "matplotlib":
        warnings.append(
            "matplotlib is unavailable: density_preview.png is the stdlib grayscale + threshold "
            "outline fallback and convergence.png is omitted"
        )

    total_elapsed = time.perf_counter() - total_started
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA,
        "plugin": {"name": PLUGIN_NAME, "version": PLUGIN_VERSION, "tool": "topopt"},
        "created_at": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "run_id": run_id,
        "status": status,
        "spec": spec.to_dict(),
        "mesh": result["mesh"],
        "filter": result["filter"],
        "snapped_loads": result["snapped_loads"],
        "baselines": baselines,
        "metrics": metrics,
        "verification": verification,
        "warnings": warnings,
        "caveats": CAVEATS,
        "history": history,
        "artifacts": entries,
        "artifacts_by_name": {e["name"]: e["path"] for e in entries},
        "renderers": {
            "density_preview": preview_renderer,
            "convergence": "matplotlib" if convergence_ok else None,
        },
        "environment": _environment(),
        "total_elapsed_s": round(total_elapsed, 3),
    }
    manifest["metrics"]["total_elapsed_s"] = manifest["total_elapsed_s"]
    manifest = json_safe(manifest)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    artifacts = {"dir": str(out_dir.resolve())}
    for name, filename in ARTIFACT_FILES.items():
        artifacts[name] = (
            str((out_dir / filename).resolve()) if files_present.get(name) else None
        )
    artifacts["manifest_json"] = str(manifest_path.resolve())

    response = {
        "ok": True,
        "op": "run",
        "run_id": run_id,
        "status": manifest["status"],
        "spec": manifest["spec"],
        "mesh": manifest["mesh"],
        "baselines": manifest["baselines"],
        "metrics": manifest["metrics"],
        "verification": manifest["verification"],
        "artifacts": artifacts,
        "warnings": manifest["warnings"],
        "caveats": manifest["caveats"],
        "elapsed_s": manifest["total_elapsed_s"],
    }
    return manifest, response


def run_topopt(
    args: Any, cwd: str | Path, log: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Execute one `topopt` run: validate, optimise, write + verify artifacts."""
    started = time.perf_counter()
    cwd_path = Path(cwd).expanduser().resolve()
    if not cwd_path.is_dir():
        raise TopOptError(
            "INVALID_ARGUMENT",
            f"cwd is not a directory: {cwd_path}",
            "Call topopt from a session with a valid working directory.",
        )
    if not isinstance(args, dict):
        args = {}
    spec = _load_run_args(args, cwd_path)
    out_dir, run_id = _resolve_output(args, cwd_path, spec)
    if log:
        log(
            f"run {run_id}: {spec.nx}x{spec.ny} Q4, V*={spec.volume_fraction:g}, "
            f"radius={spec.filter.radius:.6g} ({spec.filter.radius_over_h:.2f} h), "
            f"max_iter={spec.optimizer.max_iter}"
        )
    try:
        result = optimize_2d(spec, log=log)
    except Exception:
        # Do not leave a freshly created empty output directory behind when
        # validation/factorisation fails before any artifact is written.
        try:
            if out_dir.is_dir() and not any(out_dir.iterdir()):
                out_dir.rmdir()
        except OSError:
            pass
        raise
    manifest, response = _write_outputs(spec, result, out_dir, run_id, started)
    if log:
        m = response["metrics"]
        log(
            f"done {run_id}: C {m['initial_compliance']:.6g} -> {m['final_compliance']:.6g} "
            f"({m['compliance_reduction_pct']:.2f}% reduction), V={m['volume_fraction']:.6f}, "
            f"verification={'PASS' if response['verification']['passed'] else 'FAIL'}, "
            f"{response['elapsed_s']:.2f} s"
        )
    return response

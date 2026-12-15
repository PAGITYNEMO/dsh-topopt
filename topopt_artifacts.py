#!/usr/bin/env python3
"""Artifact writers for dsh-topopt: previews (PNG), history CSV and hashes.

The pure-stdlib PNG writer is a fallback for environments without
matplotlib: all necessary numeric artifacts (NPZ, NPY, STL, manifest, CSV)
never depend on it.  Matplotlib is used for the annotated density preview
and the convergence plot when importable.
"""

from __future__ import annotations

import csv
import hashlib
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ARTIFACT_FILES = {
    "density_preview_png": "density_preview.png",
    "density_raw_png": "density_raw.png",
    "convergence_png": "convergence.png",
    "density_npy": "density_final.npy",
    "design_variables_npy": "design_variables.npy",
    "result_npz": "topopt_result.npz",
    "solid_mask_npy": "solid_mask.npy",
    "history_csv": "history.csv",
    "design_stl": "design.stl",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Minimal PNG writer (stdlib + numpy only)
# ---------------------------------------------------------------------------


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def write_png(path: str | Path, arr: np.ndarray) -> None:
    """Write a PNG from an uint8 array: (H,W) gray or (H,W,3) RGB; row 0 is top."""
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        raise ValueError("write_png expects uint8")
    if a.ndim == 2:
        h, w = a.shape
        color_type = 0
        rows = [b"\x00" + a[y].tobytes() for y in range(h)]
    elif a.ndim == 3 and a.shape[2] == 3:
        h, w, _ = a.shape
        color_type = 2
        rows = [b"\x00" + a[y].tobytes() for y in range(h)]
    else:
        raise ValueError("write_png expects (H,W) or (H,W,3)")
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(b"".join(rows), 9))
        + _png_chunk(b"IEND", b"")
    )
    Path(path).write_bytes(data)


def _upscale_nearest(arr: np.ndarray, target_width: int = 760) -> np.ndarray:
    h, w = arr.shape[:2]
    scale = max(1, int(math.ceil(target_width / float(w))))
    if scale == 1:
        return arr
    reps = (scale, scale) + ((1,) if arr.ndim == 3 else ())
    return np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)


def write_density_raw_png(path: str | Path, density: np.ndarray) -> None:
    """8-bit grayscale density, physically north-up, nearest-neighbour upscaled.

    The array convention is row 0 = y=0 (bottom); this PNG is flipped so the
    top of the image is y=Ly.  Use the NPZ/NPY arrays for exact values.
    """
    d = np.asarray(density, dtype=float)
    u8 = np.clip(np.rint(d * 255.0), 0, 255).astype(np.uint8)[::-1]
    write_png(path, _upscale_nearest(u8))


def _save_density_preview_fallback(path: Path, density: np.ndarray, spec) -> None:
    """Annotated preview without matplotlib: grayscale density + blue threshold outline."""
    from scipy import ndimage

    d = np.asarray(density, dtype=float)
    u8 = np.clip(np.rint(d * 255.0), 0, 255).astype(np.uint8)[::-1]
    mask = d >= spec.stl_threshold
    eroded = ndimage.binary_erosion(
        mask, structure=np.ones((3, 3), dtype=bool), border_value=0
    )
    boundary = (mask & ~eroded)[::-1]
    big = _upscale_nearest(u8)
    bnd = _upscale_nearest(boundary.astype(np.uint8)).astype(bool)
    rgb = np.stack([big, big, big], axis=-1).copy()
    rgb[bnd] = np.array([56, 189, 248], dtype=np.uint8)
    write_png(path, rgb)


def save_density_preview(path: str | Path, spec, result: dict[str, Any]) -> str:
    """Save density_preview.png; returns the renderer name."""
    path = Path(path)
    density = np.asarray(result["density"], dtype=float)
    ny, nx = density.shape
    Lx, Ly = float(spec.domain.Lx), float(spec.domain.Ly)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
        im = ax.imshow(
            density,
            origin="lower",
            extent=[0.0, Lx, 0.0, Ly],
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            aspect="equal",
        )
        cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
        cbar.set_label("filtered density ρ")
        cxs = (np.arange(nx) + 0.5) * Lx / nx
        cys = (np.arange(ny) + 0.5) * Ly / ny
        ax.contour(
            cxs,
            cys,
            density,
            levels=[float(spec.stl_threshold)],
            colors=["#38bdf8"],
            linewidths=1.0,
        )
        # Whole-edge supports: thick green line on the fixed boundary.
        for sup in spec.supports:
            edge = sup["edge"]
            if edge == "left":
                xs, ys = [0.0, 0.0], [0.0, Ly]
            elif edge == "right":
                xs, ys = [Lx, Lx], [0.0, Ly]
            elif edge == "bottom":
                xs, ys = [0.0, Lx], [0.0, 0.0]
            else:
                xs, ys = [0.0, Lx], [Ly, Ly]
            ax.plot(
                xs,
                ys,
                color="#22c55e",
                lw=4.2,
                solid_capstyle="butt",
                zorder=6,
                clip_on=False,
            )
        # Point loads: arrow pointing at the snapped node, in the force direction.
        arrow_len = 0.14 * min(Lx, Ly)
        for load in result.get("snapped_loads", []):
            x, y = load["at_snapped"]
            fx, fy = load["force"]
            mag = math.hypot(fx, fy)
            if mag <= 0:
                continue
            ux, uy = fx / mag, fy / mag
            ax.annotate(
                "",
                xy=(x - ux * 0.012 * Lx, y - uy * 0.012 * Ly),
                xytext=(x - ux * arrow_len, y - uy * arrow_len),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#f43f5e",
                    lw=2.0,
                    mutation_scale=14,
                    shrinkA=0,
                    shrinkB=0,
                ),
                zorder=8,
                annotation_clip=False,
            )
        handles = [
            Line2D([0], [0], color="#22c55e", lw=3.6, label="support (fixed edge)"),
            Line2D([0], [0], color="#f43f5e", lw=2.0, label="point load (snapped)"),
            Line2D(
                [0],
                [0],
                color="#38bdf8",
                lw=1.3,
                label=f"ρ = {spec.stl_threshold:g} contour",
            ),
        ]
        ax.legend(handles=handles, loc="upper right", fontsize=7.5, framealpha=0.88)
        m = result["metrics"]
        ax.set_title(
            f"{spec.name} — filtered density ({nx}×{ny} Q4)   "
            f"C={m['final_compliance']:.4g}   V={m['volume_fraction']:.4f}   "
            f"iter {m['iterations']} ({m['termination']})",
            fontsize=10.5,
        )
        ax.set_xlabel("x  (input length unit)")
        ax.set_ylabel("y  (input length unit)")
        fig.savefig(path, dpi=170)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        try:
            plt.close("all")  # type: ignore[name-defined]
        except Exception:
            pass
        _save_density_preview_fallback(path, density, spec)
        return "stdlib-fallback"


def save_convergence_png(path: str | Path, spec, result: dict[str, Any]) -> bool:
    """Save convergence.png with matplotlib; returns False when unavailable."""
    history = result["history"]
    it = [r["iter"] for r in history]
    comp = [r["compliance"] for r in history]
    vf = [r["volume_fraction"] for r in history]
    gray = [r["grayness"] for r in history]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (a1, a2) = plt.subplots(
            2, 1, figsize=(8.0, 6.0), sharex=True, constrained_layout=True
        )
        a1.semilogy(it, comp, color="#0ea5e9", lw=1.5)
        a1.set_ylabel("compliance  Fᵀu")
        a1.grid(True, which="both", alpha=0.25)
        a1.set_title(f"{spec.name}: compliance and feasibility history")
        a1.axvline(history[-1]["iter"], color="gray", ls=":", lw=1)
        a2.plot(it, vf, label="volume fraction", color="#22c55e", lw=1.5)
        a2.axhline(
            spec.volume_fraction, color="#22c55e", ls="--", lw=1, alpha=0.6
        )
        a2.plot(it, gray, label="grayness 4·mean(ρ(1−ρ))", color="#ef4444", lw=1.3)
        a2.set_xlabel("iteration")
        a2.set_ylabel("fraction / grayness")
        a2.set_ylim(-0.02, 1.02)
        a2.grid(True, alpha=0.25)
        a2.legend(loc="best", fontsize=8)
        fig.savefig(path, dpi=170)
        plt.close(fig)
        return True
    except Exception:
        try:
            plt.close("all")  # type: ignore[name-defined]
        except Exception:
            pass
        return False


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

HISTORY_FIELDS = [
    "iter",
    "compliance",
    "volume_fraction",
    "grayness",
    "max_change",
    "lambda",
    "residual_rel",
    "energy_rel",
    "reaction_sum",
]


def write_history_csv(path: str | Path, history: list[dict[str, Any]]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in history:
            out: dict[str, Any] = {}
            for key in HISTORY_FIELDS:
                value = row.get(key)
                if isinstance(value, float) and not math.isfinite(value):
                    out[key] = ""
                else:
                    out[key] = value
            writer.writerow(out)

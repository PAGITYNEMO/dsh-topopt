#!/usr/bin/env python3
"""Spec parsing, validation and defaults for dsh-topopt (2-D SIMP).

The spec is deliberately small and explicit: a rectangular 2-D design domain,
a structured Q4 mesh, isotropic plane-stress material, whole-edge supports,
point loads, a volume-fraction target and a density-filter radius.

Both the grouped form (``domain``, ``mesh``, ``material``, ``filter``,
``optimizer``) and flat synonyms (``nx``, ``ny``, ``E``, ``nu``, ``penal``,
``iterations``, ``filter_radius``, ...) are accepted.  Supplying the same leaf
twice is an error rather than a silent last-write-wins.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

# Synchronous budget for v0.1.  The 120x60 default and the 160x80
# mesh-convergence study both fit; larger requests are rejected up front.
MAX_ELEMENTS = 16000
MAX_ITER_LIMIT = 300
MIN_DIM = 4
MAX_DIM = 400
MIN_FILTER_RATIO = 1.5
DEFAULT_FILTER_RATIO = 2.0

SUPPORT_EDGES = ("left", "right", "top", "bottom")
DOF_NAMES = ("ux", "uy")


class TopOptError(Exception):
    """A user-facing validation or numerical failure with a stable code."""

    def __init__(self, code: str, message: str, fix: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix

    def to_dict(self) -> dict[str, str]:
        out = {"code": self.code, "message": self.message}
        if self.fix:
            out["fix"] = self.fix
        return out


@dataclass
class Domain2D:
    Lx: float = 2.0
    Ly: float = 1.0
    thickness: float = 1.0


@dataclass
class Material2D:
    E: float = 1.0
    nu: float = 0.3
    penalty: float = 3.0
    Emin_ratio: float = 1e-9


@dataclass
class Optimizer2D:
    max_iter: int = 160
    move: float = 0.2
    tol: float = 0.002
    patience: int = 8
    plateau_window: int = 20
    plateau_rtol: float = 5e-4
    x_min: float = 0.001
    x_max: float = 1.0
    bisection_steps: int = 80


@dataclass
class Filter2D:
    type: str = "density"
    radius: float = 0.0
    radius_over_h: float = 0.0
    auto_radius: bool = False


@dataclass
class Spec2D:
    name: str
    domain: Domain2D
    nx: int
    ny: int
    material: Material2D
    supports: list[dict[str, Any]]
    loads: list[dict[str, Any]]
    volume_fraction: float
    filter: Filter2D
    optimizer: Optimizer2D
    stl_threshold: float = 0.5
    keep_largest_component: bool = True

    @property
    def hx(self) -> float:
        return self.domain.Lx / float(self.nx)

    @property
    def hy(self) -> float:
        return self.domain.Ly / float(self.ny)

    @property
    def h_ref(self) -> float:
        """Reference element size used for the filter-radius sanity check."""
        return max(self.hx, self.hy)

    @property
    def n_elem(self) -> int:
        return self.nx * self.ny

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domain": asdict(self.domain),
            "mesh": {"nx": self.nx, "ny": self.ny},
            "material": asdict(self.material),
            "supports": [
                {"edge": s["edge"], "dofs": list(s["dofs"])} for s in self.supports
            ],
            "loads": [
                {
                    "type": "point",
                    "at": [float(v) for v in load["at"]],
                    "force": [float(v) for v in load["force"]],
                }
                for load in self.loads
            ],
            "volume_fraction": self.volume_fraction,
            # Only the user-settable form is echoed in the spec: derived values
            # (radius_over_h, auto_radius) live under manifest["filter"].
            "filter": {"type": self.filter.type, "radius": self.filter.radius},
            "optimizer": asdict(self.optimizer),
            "stl_threshold": self.stl_threshold,
            "keep_largest_component": self.keep_largest_component,
        }

    def warnings(self) -> list[str]:
        notes: list[str] = []
        if (
            not self.filter.auto_radius
            and self.filter.radius_over_h < DEFAULT_FILTER_RATIO - 1e-9
        ):
            notes.append(
                f"filter radius is {self.filter.radius_over_h:.2f}x the reference element "
                f"size h ({self.h_ref:.6g}); 2x h is recommended (1x h produced checkerboards "
                "in the prototype study)"
            )
        if self.volume_fraction < 0.1 or self.volume_fraction > 0.9:
            notes.append(
                f"volume_fraction {self.volume_fraction:g} is outside the usual 0.1-0.9 range; "
                "results may be a thin mechanism-like layout rather than a stiff structure"
            )
        return notes


_TOP_ALLOWED = {
    "name",
    "domain",
    "mesh",
    "material",
    "supports",
    "loads",
    "volume_fraction",
    "filter",
    "optimizer",
    "stl_threshold",
    "keep_largest_component",
    # flat synonyms
    "Lx",
    "Ly",
    "thickness",
    "nx",
    "ny",
    "E",
    "E0",
    "nu",
    "penal",
    "penalty",
    "Emin_ratio",
    "iterations",
    "filter_radius",
    "radius",
    "move",
    "tol",
    "patience",
    "plateau_window",
    "plateau_rtol",
    "x_min",
    "x_max",
    # explicit 3-D rejections
    "dim",
    "nz",
    "Lz",
}

_DOMAIN_ALLOWED = {"Lx", "Ly", "thickness", "Lz"}
_MESH_ALLOWED = {"nx", "ny", "nz"}
_MATERIAL_ALLOWED = {"E", "E0", "nu", "penalty", "penal", "Emin_ratio"}
_FILTER_ALLOWED = {"type", "radius", "filter_radius"}
_OPT_ALLOWED = {
    "max_iter",
    "iterations",
    "move",
    "tol",
    "patience",
    "plateau_window",
    "plateau_rtol",
    "x_min",
    "x_max",
    "bisection_steps",
}
_SUPPORT_ALLOWED = {"edge", "dofs"}
_LOAD_ALLOWED = {"type", "at", "force"}


def _unsupported_3d(where: str) -> TopOptError:
    return TopOptError(
        "UNSUPPORTED_3D",
        f"{where} requests a 3-D mesh/domain, but dsh-topopt 0.1.0 solves 2-D plane-stress "
        "SIMP only. The exploratory 3-D Q8 prototype was coarse, gray and threshold-sensitive, "
        "so it is intentionally not exposed.",
        "Use a 2-D spec: domain {Lx, Ly, thickness} and mesh {nx, ny}; remove nz / Lz / dim:3.",
    )


def _as_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        got = "null" if value is None else type(value).__name__
        raise TopOptError(
            "INVALID_SPEC",
            f"{label} must be a JSON object, got {got}",
            "See topopt op:'help' for the spec schema and a complete example.",
        )
    return value


def _check_keys(obj: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise TopOptError(
            "UNKNOWN_FIELD",
            f"unknown {label} field(s): {', '.join(unknown)}",
            f"Remove or rename them. Allowed {label} fields: {', '.join(sorted(allowed))}. "
            "See topopt op:'help'.",
        )


def _range_text(
    minimum: float | None,
    maximum: float | None,
    min_open: bool,
    max_open: bool,
) -> str:
    parts: list[str] = []
    if minimum is not None:
        parts.append(f"{'>' if min_open else '>='} {minimum:g}")
    if maximum is not None:
        parts.append(f"{'<' if max_open else '<='} {maximum:g}")
    return " and ".join(parts) if parts else "any finite number"


def _require_number(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    min_open: bool = False,
    max_open: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TopOptError(
            "INVALID_SPEC",
            f"{label} must be a finite number, got {value!r}",
            f"Set {label} to a number ({_range_text(minimum, maximum, min_open, max_open)}).",
        )
    v = float(value)
    if not math.isfinite(v):
        raise TopOptError(
            "INVALID_SPEC",
            f"{label} must be finite, got {value!r}",
            f"Set {label} to a finite number ({_range_text(minimum, maximum, min_open, max_open)}).",
        )
    if minimum is not None and (v < minimum or (min_open and v == minimum)):
        raise TopOptError(
            "INVALID_SPEC",
            f"{label}={v:g} is out of range; expected {_range_text(minimum, maximum, min_open, max_open)}",
            f"Set {label} within {_range_text(minimum, maximum, min_open, max_open)}.",
        )
    if maximum is not None and (v > maximum or (max_open and v == maximum)):
        raise TopOptError(
            "INVALID_SPEC",
            f"{label}={v:g} is out of range; expected {_range_text(minimum, maximum, min_open, max_open)}",
            f"Set {label} within {_range_text(minimum, maximum, min_open, max_open)}.",
        )
    return v


def _require_int(
    value: Any,
    label: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TopOptError(
            "INVALID_SPEC",
            f"{label} must be an integer, got {value!r}",
            f"Set {label} to an integer within its allowed range; see op:'help'.",
        )
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise TopOptError(
            "INVALID_SPEC",
            f"{label} must be an integer, got {value!r}",
            f"Set {label} to an integer within its allowed range; see op:'help'.",
        )
    v = int(value)
    if minimum is not None and v < minimum:
        raise TopOptError(
            "INVALID_SPEC",
            f"{label}={v} is below the minimum {minimum}",
            f"Choose {label} >= {minimum}.",
        )
    if maximum is not None and v > maximum:
        raise TopOptError(
            "INVALID_SPEC",
            f"{label}={v} is above the maximum {maximum}",
            f"Choose {label} <= {maximum}.",
        )
    return v


def _resolve_leaf(
    sources: list[tuple[dict[str, Any], str]],
    label: str,
    default: Any,
) -> tuple[Any, bool]:
    """Pick one leaf value from several alias locations; reject duplicates."""
    found = [(obj, key) for obj, key in sources if key in obj]
    if len(found) > 1:
        names = " / ".join(key for _, key in found)
        raise TopOptError(
            "CONFLICTING_SPEC",
            f"{label} was set more than once ({names}); set it in exactly one place",
            "Use either the grouped field (e.g. mesh.nx) or the flat synonym (nx), not both.",
        )
    if not found:
        return default, False
    obj, key = found[0]
    return obj[key], True


def _normalize_supports(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) == 0:
        raise TopOptError(
            "INVALID_SPEC",
            "supports must be a non-empty list of {edge, dofs} objects",
            'Example: [{"edge":"left","dofs":["ux","uy"]}] (whole-edge supports only in v0.1).',
        )
    out: list[dict[str, Any]] = []
    for index, entry in enumerate(value):
        label = f"supports[{index}]"
        if not isinstance(entry, dict):
            raise TopOptError(
                "INVALID_SPEC",
                f"{label} must be an object like {{\"edge\":\"left\",\"dofs\":[\"ux\",\"uy\"]}}",
                'Example: {"edge":"left","dofs":["ux","uy"]}.',
            )
        _check_keys(entry, _SUPPORT_ALLOWED, label)
        edge = entry.get("edge")
        if edge not in SUPPORT_EDGES:
            raise TopOptError(
                "INVALID_SPEC",
                f"{label}.edge must be one of {list(SUPPORT_EDGES)}, got {edge!r}",
                "v0.1 supports a whole edge only (left/right/top/bottom); partial or elastic supports are not implemented.",
            )
        dofs = entry.get("dofs", ["ux", "uy"])
        if not isinstance(dofs, list) or len(dofs) == 0:
            raise TopOptError(
                "INVALID_SPEC",
                f"{label}.dofs must be a non-empty subset of ['ux','uy']",
                'Example: "dofs":["ux","uy"] (or just ["uy"] for a vertical roller).',
            )
        if any(d not in DOF_NAMES for d in dofs):
            raise TopOptError(
                "INVALID_SPEC",
                f"{label}.dofs must contain only 'ux' and/or 'uy', got {dofs!r}",
                'Use "dofs":["ux","uy"], ["ux"], or ["uy"].',
            )
        if len(set(dofs)) != len(dofs):
            raise TopOptError(
                "INVALID_SPEC",
                f"{label}.dofs has duplicate entries: {dofs!r}",
                'List each DOF once, e.g. "dofs":["ux","uy"].',
            )
        out.append({"edge": edge, "dofs": list(dofs)})
    return out


def _normalize_loads(value: Any, Lx: float, Ly: float) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) == 0:
        raise TopOptError(
            "INVALID_SPEC",
            "loads must be a non-empty list of point loads {at:[x,y], force:[Fx,Fy]}",
            'Example: [{"at":[2.0,0.5],"force":[0,-1]}]. Distributed loads / pressures are not implemented.',
        )
    out: list[dict[str, Any]] = []
    tol = 1e-9 * max(1.0, abs(Lx), abs(Ly))
    for index, entry in enumerate(value):
        label = f"loads[{index}]"
        if not isinstance(entry, dict):
            raise TopOptError(
                "INVALID_SPEC",
                f"{label} must be an object like {{\"at\":[2.0,0.5],\"force\":[0,-1]}}",
                'Example: {"at":[2.0,0.5],"force":[0,-1]}.',
            )
        _check_keys(entry, _LOAD_ALLOWED, label)
        kind = entry.get("type", "point")
        if kind != "point":
            raise TopOptError(
                "UNSUPPORTED_LOAD",
                f"{label}.type={kind!r} is not supported; v0.1 accepts point loads only",
                f'Use {{"at":[x,y],"force":[Fx,Fy]}} (type "point" may be omitted).',
            )
        at = entry.get("at")
        if (
            not isinstance(at, (list, tuple))
            or len(at) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in at)
        ):
            raise TopOptError(
                "INVALID_SPEC",
                f"{label}.at must be a pair [x, y] of finite numbers, got {at!r}",
                'Use "at":[x,y] with x in [0,Lx] and y in [0,Ly].',
            )
        x, y = float(at[0]), float(at[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise TopOptError(
                "INVALID_SPEC",
                f"{label}.at must be finite, got {at!r}",
                'Use "at":[x,y] with x in [0,Lx] and y in [0,Ly].',
            )
        if not (-tol <= x <= Lx + tol and -tol <= y <= Ly + tol):
            raise TopOptError(
                "LOAD_OUTSIDE_DOMAIN",
                f"{label}.at=[{x:g}, {y:g}] is outside the domain [0,{Lx:g}] x [0,{Ly:g}]",
                "Place the point load inside or on the boundary of the design domain; "
                "loads within one element of a node are snapped to that node.",
            )
        force = entry.get("force")
        if (
            not isinstance(force, (list, tuple))
            or len(force) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in force)
        ):
            raise TopOptError(
                "INVALID_SPEC",
                f"{label}.force must be a pair [Fx, Fy] of finite numbers, got {force!r}",
                'Use "force":[Fx,Fy], e.g. [0,-1] for a downward unit load.',
            )
        fx, fy = float(force[0]), float(force[1])
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise TopOptError(
                "INVALID_SPEC",
                f"{label}.force must be finite, got {force!r}",
                'Use "force":[Fx,Fy], e.g. [0,-1] for a downward unit load.',
            )
        if fx == 0.0 and fy == 0.0:
            raise TopOptError(
                "INVALID_SPEC",
                f"{label}.force is zero; at least one load must be nonzero",
                "Use at least one nonzero force component, e.g. [0,-1].",
            )
        out.append({"at": [x, y], "force": [fx, fy]})
    return out


def parse_spec(raw: Any = None) -> Spec2D:
    """Validate a raw spec dict and resolve defaults; raise TopOptError on bad input."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise TopOptError(
            "INVALID_SPEC",
            "spec must be a JSON object",
            "Pass args.spec as an object, or omit it for the default cantilever.",
        )
    _check_keys(raw, _TOP_ALLOWED, "spec")

    # ---- explicit 3-D rejection (v0.1: 2-D plane stress only) ---------------
    for key in ("nz", "Lz"):
        if key in raw:
            raise _unsupported_3d(f"spec.{key}")
    if "dim" in raw:
        dim = raw["dim"]
        if isinstance(dim, bool) or not isinstance(dim, (int, float)) or float(dim) != 2.0:
            raise _unsupported_3d(f"spec.dim={dim!r}")

    domain_raw = _as_object(raw.get("domain", {}), "domain")
    mesh_raw = _as_object(raw.get("mesh", {}), "mesh")
    material_raw = _as_object(raw.get("material", {}), "material")
    filter_raw = _as_object(raw.get("filter", {}), "filter")
    opt_raw = _as_object(raw.get("optimizer", {}), "optimizer")
    _check_keys(domain_raw, _DOMAIN_ALLOWED, "domain")
    _check_keys(mesh_raw, _MESH_ALLOWED, "mesh")
    _check_keys(material_raw, _MATERIAL_ALLOWED, "material")
    _check_keys(filter_raw, _FILTER_ALLOWED, "filter")
    _check_keys(opt_raw, _OPT_ALLOWED, "optimizer")
    if "nz" in mesh_raw:
        raise _unsupported_3d("mesh.nz")
    if "Lz" in domain_raw:
        raise _unsupported_3d("domain.Lz")

    # ---- name ---------------------------------------------------------------
    name_raw = raw.get("name", "cantilever")
    if not isinstance(name_raw, str) or not name_raw.strip():
        raise TopOptError(
            "INVALID_SPEC",
            "name must be a non-empty string when supplied",
            'Example: "cantilever-120x60" (a label used in plots and the manifest; it is not a path).',
        )
    name = " ".join(name_raw.split())[:120]

    # ---- domain -------------------------------------------------------------
    Lx, _ = _resolve_leaf([(raw, "Lx"), (domain_raw, "Lx")], "domain.Lx", 2.0)
    Ly, _ = _resolve_leaf([(raw, "Ly"), (domain_raw, "Ly")], "domain.Ly", 1.0)
    thickness, _ = _resolve_leaf(
        [(raw, "thickness"), (domain_raw, "thickness")], "domain.thickness", 1.0
    )
    Lx = _require_number(Lx, "domain.Lx", minimum=0.0, min_open=True)
    Ly = _require_number(Ly, "domain.Ly", minimum=0.0, min_open=True)
    thickness = _require_number(thickness, "domain.thickness", minimum=0.0, min_open=True)
    domain = Domain2D(Lx=Lx, Ly=Ly, thickness=thickness)

    # ---- mesh ---------------------------------------------------------------
    nx_raw, _ = _resolve_leaf([(raw, "nx"), (mesh_raw, "nx")], "mesh.nx", 120)
    ny_raw, _ = _resolve_leaf([(raw, "ny"), (mesh_raw, "ny")], "mesh.ny", 60)
    nx = _require_int(nx_raw, "mesh.nx", minimum=MIN_DIM, maximum=MAX_DIM)
    ny = _require_int(ny_raw, "mesh.ny", minimum=MIN_DIM, maximum=MAX_DIM)
    n_elem = nx * ny
    if n_elem > MAX_ELEMENTS:
        raise TopOptError(
            "MESH_TOO_LARGE",
            f"mesh {nx}x{ny} = {n_elem} elements exceeds the v0.1 synchronous budget of "
            f"{MAX_ELEMENTS} elements (e.g. 160x80 = 12800 or 200x80 = 16000)",
            "Use nx*ny <= 16000, e.g. mesh {nx:120, ny:60} (default), {nx:160, ny:80} for a "
            "mesh study, or {nx:200, ny:80}. Whole runs are synchronous; there is no background job in v0.1.",
        )

    # ---- material -----------------------------------------------------------
    E_raw, _ = _resolve_leaf(
        [(raw, "E"), (raw, "E0"), (material_raw, "E"), (material_raw, "E0")],
        "material.E",
        1.0,
    )
    nu_raw, _ = _resolve_leaf([(raw, "nu"), (material_raw, "nu")], "material.nu", 0.3)
    penalty_raw, _ = _resolve_leaf(
        [
            (raw, "penal"),
            (raw, "penalty"),
            (material_raw, "penalty"),
            (material_raw, "penal"),
        ],
        "material.penalty",
        3.0,
    )
    emin_raw, _ = _resolve_leaf(
        [(raw, "Emin_ratio"), (material_raw, "Emin_ratio")], "material.Emin_ratio", 1e-9
    )
    E = _require_number(E_raw, "material.E", minimum=0.0, min_open=True)
    nu = _require_number(nu_raw, "material.nu", minimum=0.0, maximum=0.5, max_open=True)
    penalty = _require_number(penalty_raw, "material.penalty", minimum=1.0, maximum=6.0)
    Emin_ratio = _require_number(
        emin_raw, "material.Emin_ratio", minimum=0.0, maximum=0.1, min_open=True
    )
    material = Material2D(E=E, nu=nu, penalty=penalty, Emin_ratio=Emin_ratio)

    # ---- optimizer ----------------------------------------------------------
    max_iter_raw, _ = _resolve_leaf(
        [(raw, "iterations"), (opt_raw, "max_iter"), (opt_raw, "iterations")],
        "optimizer.max_iter",
        160,
    )
    move_raw, _ = _resolve_leaf([(raw, "move"), (opt_raw, "move")], "optimizer.move", 0.2)
    tol_raw, _ = _resolve_leaf([(raw, "tol"), (opt_raw, "tol")], "optimizer.tol", 0.002)
    patience_raw, _ = _resolve_leaf(
        [(raw, "patience"), (opt_raw, "patience")], "optimizer.patience", 8
    )
    plateau_window_raw, _ = _resolve_leaf(
        [(raw, "plateau_window"), (opt_raw, "plateau_window")], "optimizer.plateau_window", 20
    )
    plateau_rtol_raw, _ = _resolve_leaf(
        [(raw, "plateau_rtol"), (opt_raw, "plateau_rtol")], "optimizer.plateau_rtol", 5e-4
    )
    x_min_raw, _ = _resolve_leaf(
        [(raw, "x_min"), (opt_raw, "x_min")], "optimizer.x_min", 0.001
    )
    x_max_raw, _ = _resolve_leaf(
        [(raw, "x_max"), (opt_raw, "x_max")], "optimizer.x_max", 1.0
    )
    bisection_raw, _ = _resolve_leaf(
        [(opt_raw, "bisection_steps")], "optimizer.bisection_steps", 80
    )
    max_iter = _require_int(max_iter_raw, "optimizer.max_iter", minimum=1, maximum=MAX_ITER_LIMIT)
    move = _require_number(move_raw, "optimizer.move", minimum=0.0, maximum=1.0, min_open=True)
    tol = _require_number(tol_raw, "optimizer.tol", minimum=0.0, maximum=0.1, min_open=True)
    patience = _require_int(patience_raw, "optimizer.patience", minimum=1, maximum=100)
    plateau_window = _require_int(
        plateau_window_raw, "optimizer.plateau_window", minimum=0, maximum=MAX_ITER_LIMIT
    )
    plateau_rtol = _require_number(
        plateau_rtol_raw, "optimizer.plateau_rtol", minimum=0.0, maximum=0.1, min_open=True
    )
    x_min = _require_number(x_min_raw, "optimizer.x_min", minimum=0.0, maximum=1.0, min_open=True)
    x_max = _require_number(x_max_raw, "optimizer.x_max", minimum=0.0, maximum=1.0, min_open=True)
    if not (x_min < x_max):
        raise TopOptError(
            "INVALID_SPEC",
            f"optimizer.x_min ({x_min:g}) must be strictly below optimizer.x_max ({x_max:g})",
            "Set 0 < optimizer.x_min < optimizer.x_max <= 1 (defaults 0.001 and 1.0).",
        )
    bisection_steps = _require_int(
        bisection_raw, "optimizer.bisection_steps", minimum=20, maximum=200
    )
    optimizer = Optimizer2D(
        max_iter=max_iter,
        move=move,
        tol=tol,
        patience=patience,
        plateau_window=plateau_window,
        plateau_rtol=plateau_rtol,
        x_min=x_min,
        x_max=x_max,
        bisection_steps=bisection_steps,
    )

    # ---- volume fraction ----------------------------------------------------
    vf_raw = raw.get("volume_fraction", 0.5)
    volume_fraction = _require_number(
        vf_raw, "volume_fraction", minimum=0.0, maximum=1.0, min_open=True, max_open=True
    )
    if not (x_min <= volume_fraction <= x_max):
        raise TopOptError(
            "INVALID_SPEC",
            f"volume_fraction={volume_fraction:g} is outside the design-variable bounds "
            f"[x_min={x_min:g}, x_max={x_max:g}]; the filtered volume could never reach it",
            "Choose volume_fraction inside [optimizer.x_min, optimizer.x_max] (default 0.001..1).",
        )

    # ---- filter -------------------------------------------------------------
    filter_type = filter_raw.get("type", "density")
    if filter_type != "density":
        raise TopOptError(
            "UNSUPPORTED_FILTER",
            f"filter.type={filter_type!r} is not supported; v0.1 implements the cone density filter only",
            'Use filter {"type":"density","radius": ...} or omit filter to get radius = 2*h.',
        )
    radius_raw, radius_given = _resolve_leaf(
        [
            (raw, "filter_radius"),
            (raw, "radius"),
            (filter_raw, "radius"),
            (filter_raw, "filter_radius"),
        ],
        "filter.radius",
        None,
    )
    hx = Lx / nx
    hy = Ly / ny
    h_ref = max(hx, hy)
    if radius_given:
        radius = _require_number(radius_raw, "filter.radius", minimum=0.0, min_open=True)
        auto_radius = False
        ratio = radius / h_ref
        if ratio < MIN_FILTER_RATIO - 1e-12:
            raise TopOptError(
                "FILTER_TOO_SMALL",
                f"filter.radius={radius:g} is only {ratio:.2f}x the reference element size "
                f"h=max(Lx/nx, Ly/ny)={h_ref:.6g}; below {MIN_FILTER_RATIO:g}x h the mesh-scale "
                "checkerboard mode is not suppressed (the prototype's 60x30, rmin=1h case produced "
                "checkerboards and a non-manifold STL)",
                f"Use radius >= {MIN_FILTER_RATIO:g}*h = {MIN_FILTER_RATIO * h_ref:.6g}, ideally the "
                f"default 2*h = {DEFAULT_FILTER_RATIO * h_ref:.6g}; omit filter.radius to use the default.",
            )
    else:
        radius = DEFAULT_FILTER_RATIO * h_ref
        auto_radius = True
        ratio = DEFAULT_FILTER_RATIO
    filt = Filter2D(
        type="density", radius=radius, radius_over_h=ratio, auto_radius=auto_radius
    )

    # ---- supports and loads -------------------------------------------------
    supports = _normalize_supports(
        raw.get("supports", [{"edge": "left", "dofs": ["ux", "uy"]}])
    )
    loads = _normalize_loads(
        raw.get("loads", [{"at": [Lx, Ly / 2.0], "force": [0.0, -1.0]}]), Lx, Ly
    )

    # ---- STL extraction settings -------------------------------------------
    stl_threshold = _require_number(
        raw.get("stl_threshold", 0.5),
        "stl_threshold",
        minimum=0.0,
        maximum=1.0,
        min_open=True,
        max_open=True,
    )
    keep_largest_component = raw.get("keep_largest_component", True)
    if not isinstance(keep_largest_component, bool):
        raise TopOptError(
            "INVALID_SPEC",
            f"keep_largest_component must be a boolean, got {keep_largest_component!r}",
            "Set keep_largest_component to true or false (default true).",
        )

    return Spec2D(
        name=name,
        domain=domain,
        nx=nx,
        ny=ny,
        material=material,
        supports=supports,
        loads=loads,
        volume_fraction=volume_fraction,
        filter=filt,
        optimizer=optimizer,
        stl_threshold=stl_threshold,
        keep_largest_component=keep_largest_component,
    )

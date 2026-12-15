#!/usr/bin/env python3
"""2-D SIMP topology optimisation core for dsh-topopt.

Model
-----
* Rectangular plane-stress domain, structured Q4 mesh (nx columns x ny rows).
  Density arrays are ``(ny, nx)``: row 0 is y = 0 (bottom), column 0 is x = 0.
* Isotropic material: E_e = Emin + rho_e**penalty * (E - Emin), 2x2 Gauss.
* Cone density filter: rho = D^-1 W x, with weights max(0, radius - distance)
  between element centroids.  The volume fraction is measured on rho.
* Objective: minimum compliance C = F^T u subject to K(rho) u = F and
  mean(rho) = volume_fraction.  Sensitivities are analytic (self-adjoint
  adjoint); the update is the classic optimality-criteria scheme with a
  bisection on the volume multiplier.
* Whole-edge supports (left/right/top/bottom, any non-empty subset of
  ux/uy) and point loads snapped to the nearest node.

Only NumPy + SciPy are required.  The solver uses SuperLU with the
``MMD_AT_PLUS_A`` fill-reducing ordering, which is about 2x faster than the
default COLAMD ordering on these regular SPD grid systems; COLAMD is kept as
a fallback.
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Any, Callable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from topopt_spec import Spec2D, TopOptError


# ---------------------------------------------------------------------------
# Finite elements
# ---------------------------------------------------------------------------


def q4_element_stiffness(hx: float, hy: float, thickness: float, nu: float) -> np.ndarray:
    """Plane-stress Q4 element stiffness for E = 1, integrated with 2x2 Gauss."""
    if not (0.0 <= nu < 0.5):
        raise ValueError("plane-stress Poisson ratio nu must be in [0, 0.5)")
    D = (1.0 / (1.0 - nu * nu)) * np.array(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]],
        dtype=float,
    )
    gp = 1.0 / math.sqrt(3.0)
    points = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]
    # Natural-coordinate derivatives at the 4 Gauss points, node order BL,BR,TR,TL.
    dN_dxi = np.array(
        [[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)] for xi, eta in points],
        dtype=float,
    ) * 0.25
    dN_deta = np.array(
        [[-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)] for xi, eta in points],
        dtype=float,
    ) * 0.25
    dN_dx = dN_dxi * (2.0 / hx)
    dN_dy = dN_deta * (2.0 / hy)
    detJ = hx * hy / 4.0  # constant for a rectangular Q4
    KE = np.zeros((8, 8), dtype=float)
    for q in range(4):
        B = np.zeros((3, 8), dtype=float)
        for i in range(4):
            B[0, 2 * i] = dN_dx[q, i]
            B[1, 2 * i + 1] = dN_dy[q, i]
            B[2, 2 * i] = dN_dy[q, i]
            B[2, 2 * i + 1] = dN_dx[q, i]
        KE += (B.T @ D @ B) * detJ * thickness
    return 0.5 * (KE + KE.T)


class Mesh2D:
    """Structured Q4 mesh: ny rows x nx columns of elements."""

    def __init__(self, domain, nx: int, ny: int):
        if nx < 2 or ny < 2:
            raise ValueError("nx and ny must each be at least 2")
        self.domain = domain
        self.nx, self.ny = int(nx), int(ny)
        self.hx = domain.Lx / self.nx
        self.hy = domain.Ly / self.ny
        self.n_elem = self.nx * self.ny
        self.nnode = (self.nx + 1) * (self.ny + 1)
        self.ndof = 2 * self.nnode
        self.element_area = self.hx * self.hy
        self.element_volume = self.element_area * domain.thickness
        self.total_volume = domain.Lx * domain.Ly * domain.thickness

        ex = np.arange(self.nx)[None, :]
        ey = np.arange(self.ny)[:, None]
        # Element order: row-major in y then x, matching a (ny, nx) density array.
        self.ex = np.broadcast_to(ex, (self.ny, self.nx)).ravel()
        self.ey = np.broadcast_to(ey, (self.ny, self.nx)).ravel()
        n0 = self.ey * (self.nx + 1) + self.ex
        n1 = n0 + 1
        n2 = (self.ey + 1) * (self.nx + 1) + self.ex + 1
        n3 = n2 - 1
        nodes = np.column_stack([n0, n1, n2, n3])  # BL, BR, TR, TL
        self.edof = np.empty((self.n_elem, 8), dtype=np.int64)
        self.edof[:, 0::2] = 2 * nodes
        self.edof[:, 1::2] = 2 * nodes + 1
        self.centers = np.column_stack(
            [(self.ex + 0.5) * self.hx, (self.ey + 0.5) * self.hy]
        )
        self.node_xy = np.column_stack(
            [
                np.broadcast_to(
                    np.arange(self.nx + 1) * self.hx, (self.ny + 1, self.nx + 1)
                ).ravel(),
                np.repeat(np.arange(self.ny + 1) * self.hy, self.nx + 1),
            ]
        )

    def nearest_node(self, xy: list[float] | np.ndarray) -> tuple[int, np.ndarray]:
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            raise TopOptError("INVALID_SPEC", "load position must be a finite [x, y] pair")
        d2 = np.sum((self.node_xy - xy) ** 2, axis=1)
        node = int(np.argmin(d2))
        return node, self.node_xy[node].copy()


def boundary_node_indices(mesh: Mesh2D, edge: str) -> np.ndarray:
    nx, ny = mesh.nx, mesh.ny
    if edge == "left":
        return np.arange(ny + 1) * (nx + 1)
    if edge == "right":
        return np.arange(ny + 1) * (nx + 1) + nx
    if edge == "bottom":
        return np.arange(nx + 1)
    if edge == "top":
        return ny * (nx + 1) + np.arange(nx + 1)
    raise TopOptError("INVALID_SPEC", f"unknown support edge {edge!r}")


def _solve_spd(Kff: sparse.csc_matrix, rhs: np.ndarray) -> np.ndarray:
    """Solve the free-free SPD system with SuperLU; retry COLAMD as a fallback.

    ``MMD_AT_PLUS_A`` was measured to halve the solve time on these regular
    grid stiffness matrices.  A solution is accepted only when it is finite
    and the unscaled relative residual is <= 1e-7.
    """
    n = rhs.size
    fnorm = float(np.linalg.norm(rhs))
    last_reason = "no attempt"
    for permc in ("MMD_AT_PLUS_A", "COLAMD"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                uf = spsolve(Kff, rhs, permc_spec=permc)
        except Exception as exc:  # singular factor, shape error, ...
            last_reason = f"{type(exc).__name__}: {exc}"
            continue
        uf = np.asarray(uf, dtype=float).ravel()
        if uf.size != n or not np.all(np.isfinite(uf)):
            last_reason = "non-finite displacement"
            continue
        rel = float(np.linalg.norm(rhs - Kff @ uf) / max(fnorm, 1e-300))
        if rel <= 1e-7:
            return uf
        last_reason = f"relative residual {rel:.3g}"
    raise TopOptError(
        "MODEL_SINGULAR",
        "the stiffness system could not be solved stably "
        f"({last_reason}); the supports likely leave a rigid-body motion (mechanism) "
        "or the model is otherwise ill-posed.",
        "Add supports that fix both ux and uy somewhere (a full left edge is the default), "
        "make sure the load acts on a part connected to the supports, and keep Emin_ratio > 0.",
    )


class FEM2D:
    """Plane-stress Q4 finite-element model with SIMP element moduli."""

    def __init__(self, spec: Spec2D, mesh: Mesh2D):
        self.spec = spec
        self.mesh = mesh
        m = spec.material
        self.Emin = m.E * m.Emin_ratio
        self.KE = q4_element_stiffness(mesh.hx, mesh.hy, spec.domain.thickness, m.nu)
        self.f = np.zeros(mesh.ndof, dtype=float)
        self.fixed = np.zeros(mesh.ndof, dtype=bool)

        for sup in spec.supports:
            nodes = boundary_node_indices(mesh, sup["edge"])
            for dof in sup["dofs"]:
                self.fixed[2 * nodes + (0 if dof == "ux" else 1)] = True

        snapped_loads: list[dict[str, Any]] = []
        for load in spec.loads:
            node, snapped = mesh.nearest_node(load["at"])
            force = np.asarray(load["force"], dtype=float)
            dofs = 2 * node + np.array([0, 1])
            blocked = self.fixed[dofs] & (np.abs(force) > 0)
            if np.any(blocked):
                names = [("ux", "uy")[int(k)] for k in np.flatnonzero(blocked)]
                i = int(node % (mesh.nx + 1))
                j = int(node // (mesh.nx + 1))
                raise TopOptError(
                    "LOAD_ON_FIXED_NODE",
                    f"load at {load['at']} snaps to node ({i},{j}) at "
                    f"({snapped[0]:.6g}, {snapped[1]:.6g}) whose {', '.join(names)} DOF is fixed; "
                    "that load component would go straight into the support and do no work",
                    "Move the load to a free node (e.g. the middle of the free right edge), "
                    "or remove that force component.",
                )
            self.f[dofs] += force
            snapped_loads.append(
                {
                    "at_requested": [float(load["at"][0]), float(load["at"][1])],
                    "at_snapped": [float(snapped[0]), float(snapped[1])],
                    "node": int(node),
                    "node_ij": [int(node % (mesh.nx + 1)), int(node // (mesh.nx + 1))],
                    "force": [float(force[0]), float(force[1])],
                }
            )
        self.snapped_loads = snapped_loads

        if not np.any(np.abs(self.f) > 0):
            raise TopOptError(
                "NO_LOAD",
                "the net load vector is zero (all applied point loads cancel)",
                "Apply a nonzero resultant point load, e.g. force [0, -1].",
            )
        self.free = np.flatnonzero(~self.fixed)
        if self.free.size == 0:
            raise TopOptError(
                "INVALID_SPEC",
                "all DOFs are fixed; there is nothing to optimise",
                "Leave at least one free DOF and place the load on the free region.",
            )

    def assemble(self, E_e: np.ndarray) -> sparse.csc_matrix:
        mesh = self.mesh
        rows = np.repeat(mesh.edof, 8, axis=1).ravel()
        cols = np.tile(mesh.edof, (1, 8)).ravel()
        vals = (E_e[:, None, None] * self.KE[None, :, :]).ravel()
        return sparse.coo_matrix(
            (vals, (rows, cols)), shape=(mesh.ndof, mesh.ndof)
        ).tocsc()

    def solve_E(self, E_e: np.ndarray) -> dict[str, Any]:
        """Solve one linear-elastic problem for element moduli E_e; return energies."""
        mesh = self.mesh
        E_e = np.asarray(E_e, dtype=float).ravel()
        if E_e.size != mesh.n_elem:
            raise TopOptError(
                "INTERNAL_ERROR",
                f"E_e has {E_e.size} values; mesh has {mesh.n_elem} elements",
            )
        if not np.all(np.isfinite(E_e)) or np.any(E_e <= 0):
            raise TopOptError(
                "NUMERICAL_ERROR",
                "element moduli must be finite and positive",
            )
        K = self.assemble(E_e)
        Kff = K[self.free, :][:, self.free].tocsc()
        rhs = self.f[self.free]
        uf = _solve_spd(Kff, rhs)
        u = np.zeros(mesh.ndof, dtype=float)
        u[self.free] = uf
        r = rhs - Kff @ uf
        f_norm = float(np.linalg.norm(rhs))
        residual_rel = float(np.linalg.norm(r) / max(f_norm, 1e-300))
        compliance = float(self.f @ u)
        strain_energy = float(0.5 * (uf @ (Kff @ uf)))
        energy_rel = float(
            abs(strain_energy - 0.5 * compliance) / max(abs(0.5 * compliance), 1e-300)
        )
        ue = u[mesh.edof]
        ce = np.einsum("ni,ij,nj->n", ue, self.KE, ue)
        reactions = K @ u - self.f
        reaction_sum = float(np.sum(reactions) + np.sum(self.f))
        return {
            "u": u,
            "E_e": E_e,
            "ce": ce,
            "compliance": compliance,
            "strain_energy": strain_energy,
            "residual_rel": residual_rel,
            "energy_rel": energy_rel,
            "reaction_sum": reaction_sum,
        }

    def solve_density(self, rho_flat: np.ndarray) -> dict[str, Any]:
        """Solve the SIMP model for one filtered density field (flattened)."""
        mesh = self.mesh
        m = self.spec.material
        rho = np.clip(np.asarray(rho_flat, dtype=float).ravel(), 0.0, 1.0)
        if rho.size != mesh.n_elem:
            raise TopOptError(
                "INTERNAL_ERROR",
                f"density has {rho.size} values; mesh has {mesh.n_elem} elements",
            )
        E_e = self.Emin + np.power(rho, m.penalty) * (m.E - self.Emin)
        out = self.solve_E(E_e)
        out["rho"] = rho
        return out

    def compliance_only(self, rho_flat: np.ndarray) -> float:
        return float(self.solve_density(rho_flat)["compliance"])


# ---------------------------------------------------------------------------
# Filter and sensitivities
# ---------------------------------------------------------------------------


class DensityFilter2D:
    """Row-normalised cone density filter on element centroids."""

    def __init__(self, mesh: Mesh2D, radius: float):
        if not (radius > 0 and math.isfinite(radius)):
            raise ValueError("filter.radius must be positive and finite")
        self.mesh = mesh
        self.radius = float(radius)
        n = mesh.n_elem
        tree = cKDTree(mesh.centers)
        pairs = tree.query_pairs(radius, output_type="ndarray")
        if pairs.size:
            i = pairs[:, 0]
            j = pairs[:, 1]
            dist = np.linalg.norm(mesh.centers[i] - mesh.centers[j], axis=1)
            w = radius - dist
        else:
            i = np.empty(0, dtype=int)
            j = np.empty(0, dtype=int)
            w = np.empty(0, dtype=float)
        self_idx = np.arange(n)
        self_w = np.full(n, radius, dtype=float)  # w_ee = r - 0
        rows = np.concatenate([i, j, self_idx])
        cols = np.concatenate([j, i, self_idx])
        vals = np.concatenate([w, w, self_w])
        W = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        row_sum = np.asarray(W.sum(axis=1)).ravel()
        if np.any(row_sum <= 0):
            raise ValueError("density filter has an empty row")
        self.W = W
        self.row_sum = row_sum
        self.inv_row_sum = 1.0 / row_sum
        self.neighbor_min = int(np.min(np.diff(W.indptr)))
        self.neighbor_max = int(np.max(np.diff(W.indptr)))
        self.neighbor_mean = float(W.nnz / n)

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.inv_row_sum * (self.W @ np.asarray(x, dtype=float))

    def apply_transpose(self, y: np.ndarray) -> np.ndarray:
        """Apply D^-1 W^T; i.e. H^T in the usual filtered-density notation."""
        return self.W.T @ (self.inv_row_sum * np.asarray(y, dtype=float))


def element_energy_derivative(fem: FEM2D, rho_flat: np.ndarray, ce: np.ndarray) -> np.ndarray:
    """d(compliance)/d(rho_e) at fixed displacement (adjoint result for self-adjoint FEA)."""
    m = fem.spec.material
    rho = np.clip(rho_flat, 0.0, 1.0)
    return -m.penalty * np.power(rho, m.penalty - 1.0) * (m.E - fem.Emin) * ce


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------


def _oc_update(
    x: np.ndarray,
    dc_dx: np.ndarray,
    dv_dx: np.ndarray,
    volume_fraction: float,
    filter_obj: DensityFilter2D,
    opt,
) -> tuple[np.ndarray, float, float]:
    """Classic OC update with bisection on the volume multiplier."""
    n = x.size
    target_sum = volume_fraction * n
    xmin = float(opt.x_min)
    xmax = float(opt.x_max)
    lo = 1e-16
    hi = 1e16
    lam = 1.0
    xnew = x.copy()
    for _ in range(opt.bisection_steps):
        lam = math.sqrt(lo * hi)
        if not math.isfinite(lam) or lam <= 0:
            lam = 0.5 * (lo + hi)
        ratio_raw = np.maximum(-dc_dx, 0.0) / np.maximum(lam * dv_dx, 1e-300)
        ratio = np.sqrt(ratio_raw)
        lower = np.maximum(xmin, x - opt.move)
        upper = np.minimum(xmax, x + opt.move)
        xnew = np.clip(x * ratio, lower, upper)
        vol = float(filter_obj.apply(xnew).sum())
        if vol > target_sum:
            lo = lam
        else:
            hi = lam
    volfrac = float(filter_obj.apply(xnew).mean())
    return xnew, float(lam), volfrac


def _grayness(rho: np.ndarray) -> float:
    """0 for a fully black/white design, 1 for uniform 0.5."""
    return float(4.0 * np.mean(rho * (1.0 - rho)))


def optimize_2d(
    spec: Spec2D, log: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Run SIMP/OC for a validated Spec2D; return metrics, history and density arrays."""
    started = time.perf_counter()
    mesh = Mesh2D(spec.domain, spec.nx, spec.ny)
    fem = FEM2D(spec, mesh)
    filt = DensityFilter2D(mesh, spec.filter.radius)
    vf = float(spec.volume_fraction)
    opt = spec.optimizer
    n = mesh.n_elem
    x = np.full(n, vf, dtype=float)

    # Engineering baselines on the same mesh / boundary conditions.
    c_solid = float(fem.solve_E(np.full(n, spec.material.E))["compliance"])
    # Equal-volume uniform real material with modulus E * vf.  This is a more
    # meaningful comparison than the penalised gray initial design x = vf.
    c_uniform_vf = float(fem.solve_E(np.full(n, spec.material.E * vf))["compliance"])

    history: list[dict[str, Any]] = []
    best_c = float("inf")
    best_x: np.ndarray | None = None
    best_iter = 0
    stopped_by = "max_iter"
    last_change = float("nan")
    lam = float("nan")
    stall = 0
    loop_started = time.perf_counter()

    for it in range(opt.max_iter + 1):
        rho = np.clip(filt.apply(x), 0.0, 1.0)
        sol = fem.solve_density(rho)
        c = sol["compliance"]
        dc_drho = element_energy_derivative(fem, rho, sol["ce"])
        dc_dx = filt.apply_transpose(dc_drho)
        # d(mean(rho))/dx = (1/n) * D^-1 W^T 1
        dv_dx = filt.apply_transpose(np.ones(n)) / n
        volfrac_now = float(rho.mean())
        gray = _grayness(rho)
        if c < best_c:
            best_c, best_x, best_iter = c, x.copy(), it
        row = {
            "iter": it,
            "compliance": c,
            "volume_fraction": volfrac_now,
            "grayness": gray,
            "max_change": last_change if it > 0 else float("nan"),
            "lambda": lam if it > 0 else float("nan"),
            "residual_rel": sol["residual_rel"],
            "energy_rel": sol["energy_rel"],
            "reaction_sum": sol["reaction_sum"],
        }
        history.append(row)
        if log and (it == 0 or it % 10 == 0 or it == opt.max_iter):
            log(
                f"iter={it:3d} C={c:.6g} vf={volfrac_now:.6f} "
                f"gray={gray:.4f} change={last_change:.4g} res={sol['residual_rel']:.2e}"
            )

        # Plateau diagnostic: over the last `plateau_window` evaluated designs
        # the compliance improved by no more than `plateau_rtol`, and the
        # volume is feasible.  This is a diagnostic, not a KKT certificate.
        if opt.plateau_window > 0 and it >= opt.plateau_window:
            c_before = float(history[it - opt.plateau_window]["compliance"])
            rel = (c_before - c) / c if c > 0 else float("nan")
            if rel <= opt.plateau_rtol and abs(volfrac_now - vf) <= 1e-5:
                stopped_by = "plateau"
                break
        if it == opt.max_iter:
            stopped_by = "max_iter"
            break

        xnew, lam_new, _ = _oc_update(x, dc_dx, dv_dx, vf, filt, opt)
        change = float(np.max(np.abs(xnew - x)))
        lam = lam_new
        x = xnew
        last_change = change
        if change < opt.tol:
            stall += 1
        else:
            stall = 0
        if stall >= opt.patience:
            stopped_by = "change_tol"
            break

    # Return the lowest-compliance evaluated design (usually the last iterate).
    assert best_x is not None
    rho_final = np.clip(filt.apply(best_x), 0.0, 1.0).reshape(mesh.ny, mesh.nx)
    x_final = best_x.reshape(mesh.ny, mesh.nx)
    final_sol = fem.solve_density(rho_final.ravel())
    c_final = float(final_sol["compliance"])
    final_res = float(final_sol["residual_rel"])
    vol_check = float(rho_final.mean())
    if final_res > 1e-6:
        raise TopOptError(
            "NUMERICAL_ERROR",
            f"final FE relative residual is too large: {final_res:.3g}",
        )

    elapsed = time.perf_counter() - started
    # Objective-plateau diagnostic on the returned design.
    plateau_window = int(opt.plateau_window)
    plateau_rel = float("nan")
    plateau_met = stopped_by == "plateau"
    if plateau_window > 0 and len(history) > plateau_window:
        c_before = float(history[-plateau_window - 1]["compliance"])
        plateau_rel = (c_before - c_final) / c_final
        if plateau_rel <= opt.plateau_rtol and abs(vol_check - vf) <= 1e-5:
            plateau_met = True
    if stopped_by == "change_tol":
        termination = "change_tol"
    elif plateau_met:
        termination = "plateau"
    else:
        termination = "max_iter"
    converged = bool(termination in ("plateau", "change_tol"))
    # If the loop stopped on the plateau criterion, keep its label even if the
    # returned earlier best happens to look marginally different.
    if stopped_by == "plateau":
        termination = "plateau"
        converged = True

    gray_fraction = float(np.mean((rho_final > 0.05) & (rho_final < 0.95)))
    near_binary_fraction = float(np.mean((rho_final <= 0.05) | (rho_final >= 0.95)))
    iterations = int(history[-1]["iter"])

    metrics: dict[str, Any] = {
        "initial_compliance": float(history[0]["compliance"]),
        "final_compliance": c_final,
        "best_compliance": float(best_c),
        "best_iter": int(best_iter),
        "iterations": iterations,
        "evaluations": len(history),
        "compliance_reduction_pct": 100.0
        * (1.0 - c_final / float(history[0]["compliance"])),
        "compliance_ratio_to_initial": c_final / float(history[0]["compliance"]),
        "compliance_ratio_to_solid": c_final / c_solid,
        "compliance_ratio_to_uniform_vf": c_final / c_uniform_vf,
        "volume_fraction": vol_check,
        "volume_target": vf,
        "volume_abs_error": abs(vol_check - vf),
        "grayness": _grayness(rho_final.ravel()),
        "gray_fraction_0.05_0.95": gray_fraction,
        "near_binary_fraction": near_binary_fraction,
        "residual_rel": final_res,
        "energy_rel": float(final_sol["energy_rel"]),
        "reaction_sum": float(final_sol["reaction_sum"]),
        "termination": termination,
        "converged": converged,
        "last_max_change": float(last_change),
        "plateau_window": plateau_window,
        "plateau_rtol": float(opt.plateau_rtol),
        "plateau_rel_change": plateau_rel if math.isfinite(plateau_rel) else None,
        "plateau_met": bool(plateau_met),
        "elapsed_s": elapsed,
        "optimization_loop_s": time.perf_counter() - loop_started,
    }
    mesh_info = {
        "nx": mesh.nx,
        "ny": mesh.ny,
        "n_elem": mesh.n_elem,
        "n_nodes": mesh.nnode,
        "ndof": mesh.ndof,
        "n_free_dof": int(mesh.ndof - int(fem.fixed.sum())),
        "hx": mesh.hx,
        "hy": mesh.hy,
        "h_ref": max(mesh.hx, mesh.hy),
        "element_area": mesh.element_area,
        "element_volume": mesh.element_volume,
        "total_volume": mesh.total_volume,
    }
    filter_info = {
        "type": "density_cone",
        "radius": filt.radius,
        "radius_over_h": filt.radius / max(mesh.hx, mesh.hy),
        "radius_over_hx": filt.radius / mesh.hx,
        "radius_over_hy": filt.radius / mesh.hy,
        "neighbors_min": filt.neighbor_min,
        "neighbors_max": filt.neighbor_max,
        "neighbors_mean": filt.neighbor_mean,
        "auto_radius": bool(spec.filter.auto_radius),
    }
    return {
        "spec": spec.to_dict(),
        "mesh": mesh_info,
        "filter": filter_info,
        "snapped_loads": fem.snapped_loads,
        "baselines": {
            "solid_compliance": c_solid,
            "uniform_vf_compliance": c_uniform_vf,
        },
        "metrics": metrics,
        "history": history,
        "density": rho_final,
        "design_variables": x_final,
    }

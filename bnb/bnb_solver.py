import jax
import jax.numpy as jnp
import numpy as np
from typing import NamedTuple, Any, Optional
from enum import IntEnum
from dataclasses import dataclass
import time

from bnb_structs import ProblemData, ADMMProblemSpec
from admm_wrapper import build_batched_admm_kernel, build_batched_adaptive_admm_kernel
from primal_dual_ilqr.admm_tvlqr import (
    ADMMConfig,
    admm_solve_box_adaptive,
    admm_solve_with_cached_factors,
    precompute_factors,
)


class QPStatus(IntEnum):
    CONVERGED = 0
    MAXITER = 1
    INFEASIBLE_DETECTED = 2
    NUMERIC_FAIL = 3


class QPResult(NamedTuple):
    obj: jnp.ndarray
    status: jnp.ndarray
    primal_res: jnp.ndarray
    dual_res: jnp.ndarray
    sol: jnp.ndarray
    y_opt: jnp.ndarray
    num_iters: jnp.ndarray
    max_constraint_violation: jnp.ndarray
    max_violation_index: jnp.ndarray
    active_mask: jnp.ndarray

class SolverProfile(NamedTuple):
    used_admm: bool
    solver_mode: str
    solve_call_index: int
    jit_cache_warm: bool
    compile_and_run_s: float
    input_prep_s: float
    core_solve_s: float
    postprocess_s: float
    debug_emit_s: float
    mean_core_s_per_active_node: float
    active_nodes: int
    mean_num_iters: float
    max_num_iters: int
    num_converged: int
    num_maxiter: int
    num_infeasible: int
    num_numeric_fail: int


class FixedADMMResult(NamedTuple):
    obj: float
    status: int
    primal_res: float
    dual_res: float
    branch: jnp.ndarray
    x: jnp.ndarray
    u: jnp.ndarray
    v: jnp.ndarray
    w: jnp.ndarray
    y: jnp.ndarray
    rho: jnp.ndarray
    mu: jnp.ndarray
    converged: bool
    num_iters: int


def _stage_objective(Q, q, R, r, M, x, u):
    x_cost = 0.5 * jnp.einsum("ti,tij,tj->t", x, Q, x) + jnp.einsum("ti,ti->t", q, x)
    u_cost = 0.5 * jnp.einsum("ti,tij,tj->t", u, R, u) + jnp.einsum("ti,ti->t", r, u)
    xu_cost = jnp.einsum("ti,tij,tj->t", x, M, u)
    return x_cost + u_cost + xu_cost


def _evaluate_objective(problem_data: Any, x: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
    if problem_data.admm is not None:
        spec = problem_data.admm
        Q = jnp.asarray(spec.Q)
        q = jnp.asarray(spec.q)
        R = jnp.asarray(spec.R)
        r = jnp.asarray(spec.r)
        M = jnp.asarray(spec.M)
        terminal = 0.5 * x[-1] @ Q[-1] @ x[-1] + q[-1] @ x[-1]
        running = _stage_objective(Q[:-1], q[:-1], R, r, M, x[:-1], u)
        return jnp.sum(running) + terminal

    z = x.reshape(-1)
    return 0.5 * z @ jnp.asarray(problem_data.Q) @ z + jnp.asarray(problem_data.q) @ z


def _extract_branch_values(problem_data: Any, w_traj: jnp.ndarray) -> jnp.ndarray:
    if problem_data.admm is None:
        return w_traj

    mapping = jnp.asarray(problem_data.admm.fixing_mask)

    def one_var(mask_k):
        masked_vals = jnp.where(mask_k, w_traj, 0.0)
        denom = jnp.sum(mask_k.astype(w_traj.dtype))
        return jnp.sum(masked_vals) / denom

    return jax.vmap(one_var, in_axes=2, out_axes=0)(mapping)


def _compute_constraint_violations(problem_data: Any, x: jnp.ndarray, u: jnp.ndarray,
                                   lb: jnp.ndarray, ub: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    spec = problem_data.admm
    u_pad = jnp.pad(u, ((0, 1), (0, 0)))
    z = (
        jnp.einsum("tmi,ti->tm", jnp.asarray(spec.C), x) +
        jnp.einsum("tmi,ti->tm", jnp.asarray(spec.D), u_pad)
    )
    upper = jnp.maximum(z - lb, 0.0) * 0.0  # placeholder to preserve dtype
    upper = jnp.maximum(z - ub, 0.0)
    lower = jnp.maximum(lb - z, 0.0)
    violation = jnp.maximum(upper, lower)
    flat = violation.reshape(-1)
    return jnp.max(flat), jnp.argmax(flat)


def _finite_or_none(value: float) -> Optional[float]:
    return value if np.isfinite(value) else None


def _top_constraint_violations(problem_data: Any,
                               x: np.ndarray,
                               u: np.ndarray,
                               lb: np.ndarray,
                               ub: np.ndarray,
                               top_k: int = 3) -> list[dict[str, Any]]:
    spec = problem_data.admm
    if spec is None or top_k <= 0:
        return []

    u_pad = np.pad(np.asarray(u), ((0, 1), (0, 0)))
    z = (
        np.einsum("tmi,ti->tm", np.asarray(spec.C), np.asarray(x)) +
        np.einsum("tmi,ti->tm", np.asarray(spec.D), u_pad)
    )
    upper = np.maximum(z - np.asarray(ub), 0.0)
    lower = np.maximum(np.asarray(lb) - z, 0.0)
    violation = np.maximum(upper, lower)
    flat = violation.reshape(-1)
    if flat.size == 0:
        return []

    order = np.argsort(flat)[::-1]
    nc = z.shape[1]
    details: list[dict[str, Any]] = []
    for flat_idx in order[:top_k]:
        viol = float(flat[flat_idx])
        if not np.isfinite(viol) or viol <= 0.0:
            continue
        t = int(flat_idx // nc)
        row = int(flat_idx % nc)
        details.append(
            {
                "slot": f"t={t}:{problem_data.admm.constraint_labels[row] if problem_data.admm.constraint_labels is not None and row < len(problem_data.admm.constraint_labels) else f'row_{row}'}",
                "value": float(z[t, row]),
                "lb": _finite_or_none(float(np.asarray(lb)[t, row])),
                "ub": _finite_or_none(float(np.asarray(ub)[t, row])),
                "lower_violation": float(lower[t, row]),
                "upper_violation": float(upper[t, row]),
                "violation": viol,
            }
        )
    return details


def _constraint_trajectory(problem_data: Any, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    spec = problem_data.admm
    if spec is None:
        return np.zeros((0, 0), dtype=np.float64)

    u_pad = np.pad(np.asarray(u), ((0, 1), (0, 0)))
    return (
        np.einsum("tmi,ti->tm", np.asarray(spec.C), np.asarray(x)) +
        np.einsum("tmi,ti->tm", np.asarray(spec.D), u_pad)
    )


def _constraint_violation_components(z: np.ndarray,
                                     lb: np.ndarray,
                                     ub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    upper = np.maximum(z - np.asarray(ub), 0.0)
    lower = np.maximum(np.asarray(lb) - z, 0.0)
    return lower, upper, np.maximum(lower, upper)


def _objective_breakdown(problem_data: Any, x: np.ndarray, u: np.ndarray) -> dict[str, Any]:
    if problem_data.admm is None:
        z = np.asarray(x).reshape(-1)
        total = 0.5 * z @ np.asarray(problem_data.Q) @ z + np.asarray(problem_data.q) @ z
        return {
            "running_stage_costs": [],
            "terminal_cost": 0.0,
            "total": float(total),
        }

    spec = problem_data.admm
    x_arr = np.asarray(x)
    u_arr = np.asarray(u)
    q = np.asarray(spec.q)
    Q = np.asarray(spec.Q)
    R = np.asarray(spec.R)
    r = np.asarray(spec.r)
    M = np.asarray(spec.M)
    running = (
        0.5 * np.einsum("ti,tij,tj->t", x_arr[:-1], Q[:-1], x_arr[:-1]) +
        np.einsum("ti,ti->t", q[:-1], x_arr[:-1]) +
        0.5 * np.einsum("ti,tij,tj->t", u_arr, R, u_arr) +
        np.einsum("ti,ti->t", r, u_arr) +
        np.einsum("ti,tij,tj->t", x_arr[:-1], M, u_arr)
    )
    terminal = 0.5 * x_arr[-1] @ Q[-1] @ x_arr[-1] + q[-1] @ x_arr[-1]
    return {
        "running_stage_costs": np.asarray(running).tolist(),
        "terminal_cost": float(terminal),
        "total": float(np.sum(running) + terminal),
    }


class SolverAdapter:
    def __init__(self, problem_data: Any, batch_size: int, debug_recorder: Any = None):
        self.prob = problem_data
        self.B = batch_size
        self.n_total = self.prob.n + self.prob.D
        self.use_admm_kernel = problem_data.admm is not None
        self.admm_solver_mode = "none"
        self.last_profile: Optional[SolverProfile] = None
        self.debug_recorder = debug_recorder
        self._solve_call_index = 0
        self._adaptive_batched_kernel = None
        self._last_timing_breakdown = {
            "input_prep_s": 0.0,
            "core_solve_s": 0.0,
            "postprocess_s": 0.0,
            "debug_emit_s": 0.0,
        }
        self._fallback_budget_total = 2
        self._fallback_budget_used = 0
        self._fallback_primal_trigger = 5e-1
        self._fallback_integrality_tol = 5e-2

        if self.use_admm_kernel:
            spec: ADMMProblemSpec = problem_data.admm
            self.cfg = spec.config
            self.admm_solver_mode = spec.solver_mode
            rho0 = spec.rho0
            if self.admm_solver_mode in {"hybrid", "fixed"}:
                self.cached_factors = precompute_factors(
                    jnp.asarray(spec.Q),
                    jnp.asarray(spec.q),
                    jnp.asarray(spec.R),
                    jnp.asarray(spec.r),
                    jnp.asarray(spec.M),
                    jnp.asarray(spec.A),
                    jnp.asarray(spec.B),
                    jnp.asarray(spec.c),
                    jnp.asarray(spec.C),
                    jnp.asarray(spec.D),
                    jnp.asarray(rho0),
                )
                self.nc = int(self.cached_factors.C.shape[1])
                self._batched_kernel = build_batched_admm_kernel(self.cfg)
                self._adaptive_batched_kernel = None
            else:
                self.cached_factors = None
                self.nc = int(np.asarray(spec.C).shape[1])
                self._batched_kernel = None
                self._adaptive_batched_kernel = build_batched_adaptive_admm_kernel(
                    self.cfg,
                    jnp.asarray(spec.Q),
                    jnp.asarray(spec.q),
                    jnp.asarray(spec.R),
                    jnp.asarray(spec.r),
                    jnp.asarray(spec.M),
                    jnp.asarray(spec.A),
                    jnp.asarray(spec.B),
                    jnp.asarray(spec.c),
                    jnp.asarray(spec.C),
                    jnp.asarray(spec.D),
                    jnp.asarray(spec.rho0),
                )
        else:
            self.cached_factors = None
            self.cfg = None
            self.nc = getattr(problem_data, "D", 0)
            self._mock_kernel = jax.jit(self._mock_solver_kernel)

    def _num_fixed_binary_vars(self, lb_node: np.ndarray, ub_node: np.ndarray) -> int:
        if self.prob.admm is None:
            return int(np.sum(np.isclose(lb_node, ub_node)))

        mapping = np.asarray(self.prob.admm.fixing_mask, dtype=bool)
        fixed = 0
        for k in range(self.prob.D):
            slot_mask = mapping[:, :, k]
            if not np.any(slot_mask):
                continue
            lb_vals = lb_node[slot_mask]
            ub_vals = ub_node[slot_mask]
            if np.allclose(lb_vals, ub_vals, atol=1e-8) and np.allclose(lb_vals, lb_vals[0], atol=1e-8):
                fixed += 1
        return fixed

    def _mock_solver_kernel(self, lb_w, ub_w, active_mask):
        w_sol = (lb_w + ub_w) / 2.0
        z_sol = jnp.zeros((lb_w.shape[0], self.prob.n))
        sol = jnp.concatenate([z_sol, w_sol], axis=1)

        obj = jnp.sum(w_sol, axis=1)
        primal_res = jnp.zeros((lb_w.shape[0],), dtype=lb_w.dtype)
        dual_res = jnp.zeros((lb_w.shape[0],), dtype=lb_w.dtype)

        status = jnp.full((lb_w.shape[0],), QPStatus.CONVERGED, dtype=jnp.int32)
        status = jnp.where(jnp.any(lb_w > ub_w, axis=1), QPStatus.INFEASIBLE_DETECTED, status)
        status = jnp.where(active_mask, status, QPStatus.MAXITER)

        return QPResult(
            obj=jnp.where(active_mask, obj, jnp.nan),
            status=status,
            primal_res=jnp.where(active_mask, primal_res, jnp.nan),
            dual_res=jnp.where(active_mask, dual_res, jnp.nan),
            sol=jnp.where(active_mask[:, None], sol, jnp.nan),
            y_opt=jnp.where(active_mask[:, None, None], jnp.zeros((lb_w.shape[0], 1, self.nc), dtype=lb_w.dtype), jnp.nan),
            num_iters=jnp.where(active_mask, jnp.ones((lb_w.shape[0],), dtype=jnp.int32), jnp.zeros((lb_w.shape[0],), dtype=jnp.int32)),
            max_constraint_violation=jnp.where(active_mask, jnp.zeros((lb_w.shape[0],), dtype=lb_w.dtype), jnp.nan),
            max_violation_index=jnp.where(active_mask, jnp.zeros((lb_w.shape[0],), dtype=jnp.int32), -jnp.ones((lb_w.shape[0],), dtype=jnp.int32)),
            active_mask=active_mask,
        )

    def _run_one_adaptive_admm(self, lb_w, ub_w, y_init, w_init):
        spec: ADMMProblemSpec = self.prob.admm
        return admm_solve_box_adaptive(
            self.cfg,
            spec.Q,
            spec.q,
            spec.R,
            spec.r,
            spec.M,
            spec.A,
            spec.B,
            spec.c,
            spec.C,
            spec.D,
            lb_w,
            ub_w,
            y_init,
            w_init,
            spec.rho0,
        )

    def _run_one_fixed_admm(self, lb_w, ub_w, y_init, w_init):
        if self.cached_factors is None:
            raise ValueError("Fixed-rho ADMM requires cached factors.")
        return admm_solve_with_cached_factors(
            self.cfg,
            self.cached_factors,
            lb_w,
            ub_w,
            y_init,
            w_init,
        )

    def _solve_adaptive_batch(self, d_lb, d_ub, d_mask, batch_y0=None) -> QPResult:
        input_prep_start = time.perf_counter()
        spec: ADMMProblemSpec = self.prob.admm
        solve_dtype = np.asarray(spec.Q).dtype
        d_lb = jnp.asarray(d_lb, dtype=solve_dtype)
        d_ub = jnp.asarray(d_ub, dtype=solve_dtype)
        if batch_y0 is None:
            batch_y0 = jnp.zeros((self.B, d_lb.shape[1], d_lb.shape[2]), dtype=solve_dtype)
        else:
            batch_y0 = jnp.asarray(batch_y0, dtype=solve_dtype)
        batch_w0 = jnp.clip(jnp.zeros_like(batch_y0), d_lb, d_ub)
        input_prep_s = time.perf_counter() - input_prep_start

        core_start = time.perf_counter()
        raw = self._adaptive_batched_kernel(d_lb, d_ub, batch_y0, batch_w0, d_mask)
        raw = jax.block_until_ready(raw)
        core_solve_s = time.perf_counter() - core_start

        postprocess_start = time.perf_counter()
        objs = jax.vmap(lambda x, u: _evaluate_objective(self.prob, x, u))(raw.x, raw.u)
        branch_vals = jax.vmap(lambda w: _extract_branch_values(self.prob, w))(raw.w)
        sol = jnp.concatenate([raw.x[:, -1, :], branch_vals], axis=1)
        viol = jax.vmap(lambda x, u, lb, ub: _compute_constraint_violations(self.prob, x, u, lb, ub))(raw.x, raw.u, d_lb, d_ub)
        max_violation = viol[0]
        max_violation_index = viol[1]

        is_infeas = jnp.any(d_lb > d_ub, axis=(1, 2))
        is_nan = (
            jnp.isnan(objs) |
            jnp.isnan(raw.primal_res) |
            jnp.isnan(raw.dual_res)
        )

        status = jnp.full((self.B,), QPStatus.MAXITER, dtype=jnp.int32)
        status = jnp.where(raw.converged, QPStatus.CONVERGED, status)
        status = jnp.where(raw.infeasible, QPStatus.INFEASIBLE_DETECTED, status)
        status = jnp.where(is_infeas, QPStatus.INFEASIBLE_DETECTED, status)
        status = jnp.where(is_nan, QPStatus.NUMERIC_FAIL, status)
        status = jnp.where(d_mask, status, QPStatus.MAXITER)
        result = QPResult(
            obj=jnp.where(d_mask, objs, jnp.nan),
            status=status,
            primal_res=jnp.where(d_mask, raw.primal_res, jnp.nan),
            dual_res=jnp.where(d_mask, raw.dual_res, jnp.nan),
            sol=jnp.where(d_mask[:, None], sol, jnp.nan),
            y_opt=jnp.where(d_mask[:, None, None], raw.y, jnp.nan),
            num_iters=jnp.where(d_mask, raw.num_iters, jnp.zeros((self.B,), dtype=raw.num_iters.dtype)),
            max_constraint_violation=jnp.where(d_mask, max_violation, jnp.nan),
            max_violation_index=jnp.where(d_mask, max_violation_index, -jnp.ones((self.B,), dtype=jnp.int32)),
            active_mask=d_mask,
        )
        result = jax.block_until_ready(result)
        postprocess_s = time.perf_counter() - postprocess_start

        self._last_timing_breakdown = {
            "input_prep_s": input_prep_s,
            "core_solve_s": core_solve_s,
            "postprocess_s": postprocess_s,
            "debug_emit_s": 0.0,
        }
        debug_emit_start = time.perf_counter()
        self._emit_admm_terminal_events(
            result,
            d_lb,
            d_ub,
            source="adaptive",
            x_batch=np.asarray(raw.x),
            u_batch=np.asarray(raw.u),
            w_batch=np.asarray(raw.w),
            y_batch=np.asarray(raw.y),
            rho_batch=np.asarray(raw.rho),
        )
        self._last_timing_breakdown["debug_emit_s"] = time.perf_counter() - debug_emit_start
        return result

    def _solve_admm_batch(self, d_lb, d_ub, d_mask, batch_y0=None) -> QPResult:
        input_prep_start = time.perf_counter()
        solve_dtype = self.cached_factors.Q.dtype
        d_lb = jnp.asarray(d_lb, dtype=solve_dtype)
        d_ub = jnp.asarray(d_ub, dtype=solve_dtype)
        if batch_y0 is None:
            batch_y0 = jnp.zeros((self.B, d_lb.shape[1], d_lb.shape[2]), dtype=solve_dtype)
        else:
            batch_y0 = jnp.asarray(batch_y0, dtype=solve_dtype)
        batch_w0 = jnp.clip(jnp.zeros_like(batch_y0), d_lb, d_ub)
        input_prep_s = time.perf_counter() - input_prep_start

        core_start = time.perf_counter()
        raw = self._batched_kernel(self.cached_factors, d_lb, d_ub, batch_y0, batch_w0, d_mask)
        raw = jax.block_until_ready(raw)
        core_solve_s = time.perf_counter() - core_start

        postprocess_start = time.perf_counter()
        debug_x = np.array(raw.x, copy=True)
        debug_u = np.array(raw.u, copy=True)
        debug_w = np.array(raw.w, copy=True)
        debug_y = np.array(raw.y, copy=True)
        debug_rho = np.array(raw.rho, copy=True)
        objs = jax.vmap(lambda x, u: _evaluate_objective(self.prob, x, u))(raw.x, raw.u)
        branch_vals = jax.vmap(lambda w: _extract_branch_values(self.prob, w))(raw.w)
        sol = jnp.concatenate([raw.x[:, -1, :], branch_vals], axis=1)
        viol = jax.vmap(lambda x, u, lb, ub: _compute_constraint_violations(self.prob, x, u, lb, ub))(raw.x, raw.u, d_lb, d_ub)
        max_violation = viol[0]
        max_violation_index = viol[1]

        is_infeas = jnp.any(d_lb > d_ub, axis=(1, 2))
        is_nan = (
            jnp.isnan(objs) |
            jnp.isnan(raw.primal_res) |
            jnp.isnan(raw.dual_res)
        )

        status = jnp.full((self.B,), QPStatus.MAXITER, dtype=jnp.int32)
        status = jnp.where(raw.converged, QPStatus.CONVERGED, status)
        status = jnp.where(raw.infeasible, QPStatus.INFEASIBLE_DETECTED, status)
        status = jnp.where(is_infeas, QPStatus.INFEASIBLE_DETECTED, status)
        status = jnp.where(is_nan, QPStatus.NUMERIC_FAIL, status)
        status = jnp.where(d_mask, status, QPStatus.MAXITER)
        result = QPResult(
            obj=jnp.where(d_mask, objs, jnp.nan),
            status=status,
            primal_res=jnp.where(d_mask, raw.primal_res, jnp.nan),
            dual_res=jnp.where(d_mask, raw.dual_res, jnp.nan),
            sol=jnp.where(d_mask[:, None], sol, jnp.nan),
            y_opt=jnp.where(d_mask[:, None, None], raw.y, jnp.nan),
            num_iters=jnp.where(d_mask, raw.num_iters, jnp.zeros((self.B,), dtype=raw.num_iters.dtype)),
            max_constraint_violation=jnp.where(d_mask, max_violation, jnp.nan),
            max_violation_index=jnp.where(d_mask, max_violation_index, -jnp.ones((self.B,), dtype=jnp.int32)),
            active_mask=d_mask,
        )
        if self.admm_solver_mode == "hybrid":
            result, debug_x, debug_u, debug_w, debug_y, debug_rho = self._retry_hard_admm_nodes(
                d_lb,
                d_ub,
                d_mask,
                batch_y0,
                batch_w0,
                result,
                debug_x,
                debug_u,
                debug_w,
                debug_y,
                debug_rho,
            )
        result = jax.block_until_ready(result)
        postprocess_s = time.perf_counter() - postprocess_start
        self._last_timing_breakdown = {
            "input_prep_s": input_prep_s,
            "core_solve_s": core_solve_s,
            "postprocess_s": postprocess_s,
            "debug_emit_s": 0.0,
        }
        debug_emit_start = time.perf_counter()
        self._emit_admm_terminal_events(
            result,
            d_lb,
            d_ub,
            source="batched",
            x_batch=debug_x,
            u_batch=debug_u,
            w_batch=debug_w,
            y_batch=debug_y,
            rho_batch=debug_rho,
        )
        self._last_timing_breakdown["debug_emit_s"] = time.perf_counter() - debug_emit_start
        return result

    def _retry_hard_admm_nodes(self,
                               d_lb,
                               d_ub,
                               d_mask,
                               batch_y0,
                               batch_w0,
                               result: QPResult,
                               debug_x: np.ndarray,
                               debug_u: np.ndarray,
                               debug_w: np.ndarray,
                               debug_y: np.ndarray,
                               debug_rho: np.ndarray) -> tuple[QPResult, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        remaining_budget = self._fallback_budget_total - self._fallback_budget_used
        if remaining_budget <= 0:
            return result, debug_x, debug_u, debug_w, debug_y, debug_rho

        statuses = np.array(result.status)
        active = np.array(result.active_mask)
        primal_res = np.array(result.primal_res)
        sol = np.array(result.sol)
        branch = sol[:, self.prob.n:]
        dist_to_int = np.max(np.minimum(np.abs(branch), np.abs(branch - 1.0)), axis=1)

        candidate_indices = []
        near_leaf_threshold = max(1, self.prob.D - 2)
        np_lb = np.array(d_lb)
        np_ub = np.array(d_ub)
        for idx in range(self.B):
            if not active[idx] or statuses[idx] != QPStatus.MAXITER:
                continue
            high_primal = np.isfinite(primal_res[idx]) and float(primal_res[idx]) >= self._fallback_primal_trigger
            near_integer = np.isfinite(dist_to_int[idx]) and float(dist_to_int[idx]) <= self._fallback_integrality_tol
            near_leaf = self._num_fixed_binary_vars(np_lb[idx], np_ub[idx]) >= near_leaf_threshold
            if high_primal or near_integer or near_leaf:
                candidate_indices.append(idx)

        candidate_indices.sort(key=lambda idx: float(np.nan_to_num(primal_res[idx], nan=-np.inf)), reverse=True)
        retry_indices = candidate_indices[:remaining_budget]
        if not retry_indices:
            return result, debug_x, debug_u, debug_w, debug_y, debug_rho

        obj = np.array(result.obj)
        dual_res = np.array(result.dual_res)
        y_opt = np.array(result.y_opt)
        num_iters = np.array(result.num_iters)
        max_violation = np.array(result.max_constraint_violation)
        max_violation_index = np.array(result.max_violation_index)

        spec: ADMMProblemSpec = self.prob.admm
        fallback_cfg = ADMMConfig(
            rho_update_frequency=max(1, min(self.cfg.rho_update_frequency, 25)),
            # Keep fallback bounded so BnB can continue exploring instead of
            # spending the full node budget on a few difficult relaxations.
            max_iterations=min(self.cfg.max_iterations, 200),
            eps_abs=self.cfg.eps_abs,
            eps_rel=self.cfg.eps_rel,
            condense_block_size=self.cfg.condense_block_size,
            rho_max=self.cfg.rho_max,
        )
        for idx in retry_indices:
            x, u, _v, w, y, rho, _mu, converged, infeasible, niters, rp_last, rd_last = admm_solve_box_adaptive(
                fallback_cfg,
                spec.Q,
                spec.q,
                spec.R,
                spec.r,
                spec.M,
                spec.A,
                spec.B,
                spec.c,
                spec.C,
                spec.D,
                d_lb[idx],
                d_ub[idx],
                batch_y0[idx],
                batch_w0[idx],
                spec.rho0,
            )
            x = np.array(x)
            u = np.array(u)
            w = np.array(w)
            y = np.array(y)
            rho_val = float(np.array(rho))
            rp = float(np.array(rp_last))
            rd = float(np.array(rd_last))
            converged_bool = bool(np.array(converged))
            infeasible_bool = bool(np.array(infeasible))
            obj[idx] = float(np.array(_evaluate_objective(self.prob, jnp.asarray(x), jnp.asarray(u))))
            branch_vals = np.array(_extract_branch_values(self.prob, jnp.asarray(w)))
            sol[idx, :] = np.concatenate([x[-1], branch_vals], axis=0)
            max_v, max_idx = _compute_constraint_violations(self.prob, jnp.asarray(x), jnp.asarray(u), d_lb[idx], d_ub[idx])
            y_opt[idx, :, :] = y
            debug_x[idx, :, :] = x
            debug_u[idx, :, :] = u
            debug_w[idx, :, :] = w
            debug_y[idx, :, :] = y
            debug_rho[idx] = rho_val
            primal_res[idx] = rp
            dual_res[idx] = rd
            num_iters[idx] = int(np.array(niters))
            max_violation[idx] = float(np.array(max_v))
            max_violation_index[idx] = int(np.array(max_idx))
            if converged_bool:
                statuses[idx] = int(QPStatus.CONVERGED)
            elif infeasible_bool:
                statuses[idx] = int(QPStatus.INFEASIBLE_DETECTED)
            else:
                statuses[idx] = int(QPStatus.MAXITER)
            self._fallback_budget_used += 1

        return (
            QPResult(
                obj=jnp.asarray(obj),
                status=jnp.asarray(statuses, dtype=jnp.int32),
                primal_res=jnp.asarray(primal_res),
                dual_res=jnp.asarray(dual_res),
                sol=jnp.asarray(sol),
                y_opt=jnp.asarray(y_opt),
                num_iters=jnp.asarray(num_iters),
                max_constraint_violation=jnp.asarray(max_violation),
                max_violation_index=jnp.asarray(max_violation_index, dtype=jnp.int32),
                active_mask=result.active_mask,
            ),
            debug_x,
            debug_u,
            debug_w,
            debug_y,
            debug_rho,
        )

    def _record_profile(self, started_at: float, result: QPResult) -> None:
        statuses = np.array(result.status)
        active = np.array(result.active_mask)
        num_iters = np.array(result.num_iters)
        active_num_iters = num_iters[active]
        timing = self._last_timing_breakdown
        active_nodes = int(np.sum(active))
        self.last_profile = SolverProfile(
            used_admm=self.use_admm_kernel,
            solver_mode=self.admm_solver_mode,
            solve_call_index=self._solve_call_index,
            jit_cache_warm=bool(self.use_admm_kernel and self._solve_call_index > 1),
            compile_and_run_s=time.perf_counter() - started_at,
            input_prep_s=float(timing.get("input_prep_s", 0.0)),
            core_solve_s=float(timing.get("core_solve_s", 0.0)),
            postprocess_s=float(timing.get("postprocess_s", 0.0)),
            debug_emit_s=float(timing.get("debug_emit_s", 0.0)),
            mean_core_s_per_active_node=(float(timing.get("core_solve_s", 0.0)) / active_nodes) if active_nodes else 0.0,
            active_nodes=active_nodes,
            mean_num_iters=float(np.mean(active_num_iters)) if active_num_iters.size else 0.0,
            max_num_iters=int(np.max(active_num_iters)) if active_num_iters.size else 0,
            num_converged=int(np.sum((statuses == QPStatus.CONVERGED) & active)),
            num_maxiter=int(np.sum((statuses == QPStatus.MAXITER) & active)),
            num_infeasible=int(np.sum((statuses == QPStatus.INFEASIBLE_DETECTED) & active)),
            num_numeric_fail=int(np.sum((statuses == QPStatus.NUMERIC_FAIL) & active)),
        )

    def _constraint_slot_label(self, flat_idx: int) -> str:
        if flat_idx < 0 or self.prob.admm is None:
            return "none"
        nc = self.prob.admm.base_lb.shape[1]
        t = int(flat_idx // nc)
        row = int(flat_idx % nc)
        labels = self.prob.admm.constraint_labels
        label = labels[row] if labels is not None and row < len(labels) else f"row_{row}"
        return f"t={t}:{label}"

    def _emit_admm_terminal_events(self,
                                   result: QPResult,
                                   d_lb: jnp.ndarray,
                                   d_ub: jnp.ndarray,
                                   source: str,
                                   x_batch: Optional[np.ndarray] = None,
                                   u_batch: Optional[np.ndarray] = None,
                                   w_batch: Optional[np.ndarray] = None,
                                   y_batch: Optional[np.ndarray] = None,
                                   rho_batch: Optional[np.ndarray] = None,
                                   node_solve_times: Optional[np.ndarray] = None) -> None:
        if self.debug_recorder is None:
            return
        statuses = np.array(result.status)
        active = np.array(result.active_mask)
        sols = np.array(result.sol)
        objs = np.array(result.obj)
        primal_res = np.array(result.primal_res)
        dual_res = np.array(result.dual_res)
        num_iters = np.array(result.num_iters)
        max_violation = np.array(result.max_constraint_violation)
        max_violation_index = np.array(result.max_violation_index)
        d_lb_np = np.array(d_lb)
        d_ub_np = np.array(d_ub)
        active_count = int(np.sum(active))
        batch_core_s = float(self._last_timing_breakdown.get("core_solve_s", 0.0))
        snapshot_indices: set[int] = set()
        config = self.debug_recorder.config
        if config is not None and int(config.snapshot_max_per_solve) > 0:
            candidates: list[tuple[float, int]] = []
            filters = tuple(config.snapshot_slot_filters)
            for idx in range(self.B):
                if not active[idx]:
                    continue
                viol = float(max_violation[idx])
                if not np.isfinite(viol) or viol < float(config.snapshot_min_violation):
                    continue
                slot_label = self._constraint_slot_label(int(max_violation_index[idx]))
                if filters and not any(token in slot_label for token in filters):
                    continue
                candidates.append((viol, idx))
            candidates.sort(key=lambda item: item[0], reverse=True)
            snapshot_indices = {idx for _, idx in candidates[: int(config.snapshot_max_per_solve)]}
        for idx in range(self.B):
            if not active[idx]:
                continue
            branch = sols[idx, self.prob.n:]
            dist_to_int = np.minimum(np.abs(branch), np.abs(branch - 1.0))
            top_violations = []
            if x_batch is not None and u_batch is not None and idx < len(x_batch) and idx < len(u_batch):
                top_violations = _top_constraint_violations(
                    self.prob,
                    x_batch[idx],
                    u_batch[idx],
                    d_lb_np[idx],
                    d_ub_np[idx],
                )
            payload = {
                "batch_index": idx,
                "source": source,
                "status": QPStatus(int(statuses[idx])).name,
                "objective": float(objs[idx]),
                "primal_res": float(primal_res[idx]),
                "dual_res": float(dual_res[idx]),
                "num_iters": int(num_iters[idx]),
                "branch": np.asarray(branch).tolist(),
                "max_integrality_gap": float(np.max(dist_to_int)) if dist_to_int.size else float("nan"),
                "x_terminal": np.asarray(sols[idx, :self.prob.n]).tolist(),
                "max_constraint_violation": float(max_violation[idx]),
                "max_violation_slot": self._constraint_slot_label(int(max_violation_index[idx])),
                "lb_finite_count": int(np.isfinite(d_lb_np[idx]).sum()),
                "ub_finite_count": int(np.isfinite(d_ub_np[idx]).sum()),
                "top_violations": top_violations,
            }
            if node_solve_times is not None and np.isfinite(node_solve_times[idx]):
                payload["solve_core_s"] = float(node_solve_times[idx])
            elif active_count > 0 and batch_core_s > 0.0:
                payload["solve_core_s_estimate"] = batch_core_s / active_count
            message = (
                f"ADMM[{source}] b={idx} status={payload['status']} obj={payload['objective']:.5f} "
                f"rp={payload['primal_res']:.5f} rd={payload['dual_res']:.5f} "
                f"iters={payload['num_iters']} gap={payload['max_integrality_gap']:.5f} "
                f"viol={payload['max_constraint_violation']:.5f}@{payload['max_violation_slot']}"
            )
            self.debug_recorder.emit("admm-final", "admm_terminate", payload, message)
            if idx not in snapshot_indices:
                continue
            if (
                x_batch is None or u_batch is None or w_batch is None or y_batch is None or rho_batch is None or
                idx >= len(x_batch) or idx >= len(u_batch) or idx >= len(w_batch) or idx >= len(y_batch) or idx >= len(rho_batch)
            ):
                continue
            z = _constraint_trajectory(self.prob, x_batch[idx], u_batch[idx])
            lower, upper, violation = _constraint_violation_components(z, d_lb_np[idx], d_ub_np[idx])
            snapshot_payload = {
                **payload,
                "rho_final": float(np.asarray(rho_batch[idx])),
                "objective_breakdown": _objective_breakdown(self.prob, x_batch[idx], u_batch[idx]),
                "x_traj": np.asarray(x_batch[idx]).tolist(),
                "u_traj": np.asarray(u_batch[idx]).tolist(),
                "w_traj": np.asarray(w_batch[idx]).tolist(),
                "y_traj": np.asarray(y_batch[idx]).tolist(),
                "z_traj": np.asarray(z).tolist(),
                "lower_violation_traj": np.asarray(lower).tolist(),
                "upper_violation_traj": np.asarray(upper).tolist(),
                "max_violation_per_stage": np.max(violation, axis=1).tolist() if violation.size else [],
                "lb_traj": np.asarray(d_lb_np[idx]).tolist(),
                "ub_traj": np.asarray(d_ub_np[idx]).tolist(),
                "constraint_labels": list(self.prob.admm.constraint_labels) if self.prob.admm.constraint_labels is not None else None,
            }
            snapshot_message = (
                f"ADMM[{source}] snapshot b={idx} status={payload['status']} "
                f"viol={payload['max_constraint_violation']:.5f}@{payload['max_violation_slot']}"
            )
            self.debug_recorder.emit("admm-full", "admm_node_snapshot", snapshot_payload, snapshot_message)

    def solve_fixed_admm(self,
                         lb_w: np.ndarray,
                         ub_w: np.ndarray,
                         y_init: np.ndarray | None = None,
                         w_init: np.ndarray | None = None) -> FixedADMMResult:
        if not self.use_admm_kernel:
            raise ValueError("solve_fixed_admm is only available for ADMM-backed problems.")

        if self.admm_solver_mode in {"hybrid", "fixed"}:
            solve_dtype = self.cached_factors.Q.dtype
        else:
            solve_dtype = np.asarray(self.prob.admm.Q).dtype
        lb_w = jnp.asarray(lb_w, dtype=solve_dtype)
        ub_w = jnp.asarray(ub_w, dtype=solve_dtype)

        if y_init is None:
            y_init = jnp.zeros_like(lb_w)
        else:
            y_init = jnp.asarray(y_init, dtype=solve_dtype)

        if w_init is None:
            w_init = jnp.clip(jnp.zeros_like(lb_w), lb_w, ub_w)
        else:
            w_init = jnp.clip(jnp.asarray(w_init, dtype=solve_dtype), lb_w, ub_w)

        if self.admm_solver_mode == "fixed":
            x, u, v, w, y, rho, mu, converged, infeasible, niters, rp_last, rd_last = self._run_one_fixed_admm(
                lb_w,
                ub_w,
                y_init,
                w_init,
            )
        else:
            x, u, v, w, y, rho, mu, converged, infeasible, niters, rp_last, rd_last = self._run_one_adaptive_admm(
                lb_w,
                ub_w,
                y_init,
                w_init,
            )

        obj = float(np.array(_evaluate_objective(self.prob, x, u)))
        branch_vals = _extract_branch_values(self.prob, w)
        rp = float(np.array(rp_last))
        rd = float(np.array(rd_last))
        converged_bool = bool(np.array(converged))
        infeasible_bool = bool(np.array(infeasible))

        if np.any(np.array(lb_w) > np.array(ub_w)):
            status = int(QPStatus.INFEASIBLE_DETECTED)
        elif converged_bool:
            status = int(QPStatus.CONVERGED)
        elif infeasible_bool:
            status = int(QPStatus.INFEASIBLE_DETECTED)
        else:
            status = int(QPStatus.MAXITER)

        return FixedADMMResult(
            obj=obj,
            status=status,
            primal_res=rp,
            dual_res=rd,
            branch=branch_vals,
            x=x,
            u=u,
            v=v,
            w=w,
            y=y,
            rho=rho,
            mu=mu,
            converged=converged_bool,
            num_iters=int(np.array(niters)),
        )

    def solve_batch(self, batch_lb: np.ndarray, batch_ub: np.ndarray, active_mask: np.ndarray, batch_y_init: np.ndarray | None = None) -> QPResult:
        assert batch_lb.shape[0] == self.B
        assert batch_ub.shape[0] == self.B

        d_mask = jnp.asarray(active_mask)
        started_at = time.perf_counter()
        self._solve_call_index += 1
        # Retry budget is scoped to one batched solve, not the entire BnB search.
        self._fallback_budget_used = 0

        if self.use_admm_kernel:
            assert batch_lb.ndim == 3, f"ADMM bounds must be rank-3 [B, T+1, nc], got {batch_lb.shape}"
            assert batch_ub.ndim == 3, f"ADMM bounds must be rank-3 [B, T+1, nc], got {batch_ub.shape}"
            assert batch_lb.shape[1:] == self.prob.admm.base_lb.shape, (
                f"ADMM LB shape must match explicit fixing space {self.prob.admm.base_lb.shape}, got {batch_lb.shape[1:]}"
            )
            assert batch_ub.shape[1:] == self.prob.admm.base_ub.shape, (
                f"ADMM UB shape must match explicit fixing space {self.prob.admm.base_ub.shape}, got {batch_ub.shape[1:]}"
            )
            d_lb = jnp.asarray(batch_lb)
            d_ub = jnp.asarray(batch_ub)
            if self.admm_solver_mode == "adaptive":
                result = self._solve_adaptive_batch(d_lb, d_ub, d_mask, batch_y_init)
            else:
                result = self._solve_admm_batch(d_lb, d_ub, d_mask, batch_y_init)
            self._record_profile(started_at, result)
            return result

        assert batch_lb.shape == (self.B, self.prob.D)
        assert batch_ub.shape == (self.B, self.prob.D)
        d_lb = jnp.asarray(batch_lb)
        d_ub = jnp.asarray(batch_ub)
        result = self._mock_kernel(d_lb, d_ub, d_mask)
        self._record_profile(started_at, result)
        return result


if __name__ == "__main__":
    @dataclass
    class MockProblemData:
        n: int = 5
        D: int = 3
        admm: Optional[ADMMProblemSpec] = None

    prob = MockProblemData()
    adapter = SolverAdapter(prob, batch_size=4)

    lb = np.zeros((4, prob.D), dtype=np.float32)
    ub = np.ones((4, prob.D), dtype=np.float32)
    lb[3, :] = 1.0
    ub[3, :] = 0.0
    mask = np.ones(4, dtype=bool)

    res = adapter.solve_batch(lb, ub, mask)
    print(np.array(res.status))

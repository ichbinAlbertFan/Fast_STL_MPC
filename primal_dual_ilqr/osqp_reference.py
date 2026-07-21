from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .maps_rss import BaseQP, MapsResult, MapsStatus, NodeRows


@dataclass(frozen=True)
class OsqpNodeTiming:
    setup_ms: float
    solve_ms: float
    status_val: int = 0
    status_text: str = "unknown"


def _assemble_problem(base: BaseQP, rows: NodeRows):
    try:
        import scipy.sparse as sparse
    except ImportError as error:  # pragma: no cover - exercised by optional installs
        raise RuntimeError("the OSQP reference requires scipy") from error

    Q = np.asarray(base.Q, dtype=np.float64)
    q_state = np.asarray(base.q, dtype=np.float64)
    R = np.asarray(base.R, dtype=np.float64)
    r_control = np.asarray(base.r, dtype=np.float64)
    M = np.asarray(base.M, dtype=np.float64)
    A_dynamics = np.asarray(base.A, dtype=np.float64)
    B_dynamics = np.asarray(base.B, dtype=np.float64)
    affine = np.asarray(base.c, dtype=np.float64)
    C = np.asarray(rows.C, dtype=np.float64)
    D = np.asarray(rows.D, dtype=np.float64)
    active = np.asarray(rows.active, dtype=bool)
    lower = np.asarray(rows.lb, dtype=np.float64)
    upper = np.asarray(rows.ub, dtype=np.float64)

    T, nx, nu = A_dynamics.shape[0], Q.shape[-1], R.shape[-1]
    state_size = (T + 1) * nx
    variable_count = state_size + T * nu

    P = sparse.lil_matrix((variable_count, variable_count), dtype=np.float64)
    linear = np.zeros(variable_count, dtype=np.float64)
    for stage in range(T + 1):
        x_slice = slice(stage * nx, (stage + 1) * nx)
        P[x_slice, x_slice] = Q[stage]
        linear[x_slice] = q_state[stage]
    for stage in range(T):
        x_slice = slice(stage * nx, (stage + 1) * nx)
        u_slice = slice(
            state_size + stage * nu,
            state_size + (stage + 1) * nu,
        )
        P[u_slice, u_slice] = R[stage]
        P[x_slice, u_slice] = M[stage]
        P[u_slice, x_slice] = M[stage].T
        linear[u_slice] = r_control[stage]

    active_rows = [
        (stage, row)
        for stage in range(T + 1)
        for row in np.flatnonzero(active[stage])
    ]
    equality_count = (T + 1) * nx
    constraint_count = equality_count + len(active_rows)
    constraint = sparse.lil_matrix(
        (constraint_count, variable_count), dtype=np.float64
    )
    constraint_lower = np.empty(constraint_count, dtype=np.float64)
    constraint_upper = np.empty(constraint_count, dtype=np.float64)

    constraint[:nx, :nx] = np.eye(nx)
    constraint_lower[:nx] = affine[0]
    constraint_upper[:nx] = affine[0]
    for stage in range(T):
        row_slice = slice((stage + 1) * nx, (stage + 2) * nx)
        x_slice = slice(stage * nx, (stage + 1) * nx)
        next_x_slice = slice((stage + 1) * nx, (stage + 2) * nx)
        u_slice = slice(
            state_size + stage * nu,
            state_size + (stage + 1) * nu,
        )
        constraint[row_slice, x_slice] = -A_dynamics[stage]
        constraint[row_slice, next_x_slice] = np.eye(nx)
        constraint[row_slice, u_slice] = -B_dynamics[stage]
        constraint_lower[row_slice] = affine[stage + 1]
        constraint_upper[row_slice] = affine[stage + 1]

    for offset, (stage, row) in enumerate(active_rows, start=equality_count):
        x_slice = slice(stage * nx, (stage + 1) * nx)
        constraint[offset, x_slice] = C[stage, row]
        if stage < T:
            u_slice = slice(
                state_size + stage * nu,
                state_size + (stage + 1) * nu,
            )
            constraint[offset, u_slice] = D[stage, row]
        elif np.any(np.abs(D[stage, row]) > 0.0):
            raise ValueError("terminal inequality rows cannot depend on control")
        constraint_lower[offset] = lower[stage, row]
        constraint_upper[offset] = upper[stage, row]

    return (
        sparse.triu(P.tocsc(), format="csc"),
        linear,
        constraint.tocsc(),
        constraint_lower,
        constraint_upper,
    )


def solve_osqp_node(
    base: BaseQP,
    rows: NodeRows,
    *,
    eps_abs: float = 1e-7,
    eps_rel: float = 1e-7,
    max_iterations: int = 100_000,
    polishing: bool = True,
) -> tuple[MapsResult, OsqpNodeTiming]:
    """Solve one active-row MPC QP with independent sparse OSQP."""
    try:
        import osqp
    except ImportError as error:  # pragma: no cover - exercised by optional installs
        raise RuntimeError("the OSQP reference requires osqp") from error

    setup_started = time.perf_counter()
    P, linear, constraint, lower, upper = _assemble_problem(base, rows)
    solver = osqp.OSQP()
    solver.setup(
        P=P,
        q=linear,
        A=constraint,
        l=lower,
        u=upper,
        eps_abs=eps_abs,
        eps_rel=eps_rel,
        max_iter=max_iterations,
        polishing=polishing,
        verbose=False,
    )
    setup_ms = 1e3 * (time.perf_counter() - setup_started)
    solve_started = time.perf_counter()
    solved = solver.solve(raise_error=False)
    solve_ms = 1e3 * (time.perf_counter() - solve_started)

    T = base.A.shape[0]
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    state_size = (T + 1) * nx
    accepted = solved.info.status_val in (1, 2) and solved.x is not None
    if accepted:
        vector = np.asarray(solved.x, dtype=np.float64)
        state = vector[:state_size].reshape(T + 1, nx)
        stage_control = vector[state_size:].reshape(T, nu)
        control = np.vstack((stage_control, np.zeros((1, nu))))
        objective = float(solved.info.obj_val)
        status = MapsStatus.QP_CONVERGED
    else:
        state = np.full((T + 1, nx), np.nan)
        control = np.full((T + 1, nu), np.nan)
        objective = np.inf
        status = (
            MapsStatus.QP_INFEASIBLE
            if solved.info.status_val == 3
            else MapsStatus.UNKNOWN_NUMERICAL
        )

    C = np.asarray(rows.C, dtype=np.float64)
    D = np.asarray(rows.D, dtype=np.float64)
    active = np.asarray(rows.active, dtype=bool)
    values = np.einsum("tmn,tn->tm", C, state) + np.einsum(
        "tmu,tu->tm", D, control
    )
    projected = np.clip(values, np.asarray(rows.lb), np.asarray(rows.ub))
    auxiliary = np.where(active, projected, 0.0)
    return (
        MapsResult(
            x=state,
            u=control,
            w=auxiliary,
            y=np.zeros_like(auxiliary),
            iterations=np.asarray(solved.info.iter, dtype=np.int32),
            primal_residual=np.asarray(solved.info.prim_res, dtype=np.float64),
            dual_residual=np.asarray(solved.info.dual_res, dtype=np.float64),
            status=np.asarray(status, dtype=np.int32),
            objective=np.asarray(objective, dtype=np.float64),
        ),
        OsqpNodeTiming(
            setup_ms=setup_ms,
            solve_ms=solve_ms,
            status_val=int(solved.info.status_val),
            status_text=str(solved.info.status),
        ),
    )

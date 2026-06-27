from pathlib import Path
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BNB_ROOT = ROOT / "bnb"
if str(BNB_ROOT) not in sys.path:
    sys.path.insert(0, str(BNB_ROOT))

from bnb_solver import SolverAdapter, QPStatus
from bnb_main import solve as bnb_solve
from bnb_structs import ADMMProblemSpec, ProblemData
from primal_dual_ilqr.admm_tvlqr import ADMMConfig
from scp_miqp_model import SCPMIQPConfig, build_scp_miqp_subproblem


def build_stage_row_labels():
    labels = []
    for axis in ("vx", "vy"):
        labels.append(f"{axis}_upper")
        labels.append(f"{axis}_lower")
    for axis in ("ax", "ay"):
        labels.append(f"{axis}_upper")
        labels.append(f"{axis}_lower")
    labels += [
        "logic_u3_upper",
        "logic_u3_lower",
        "target_px_upper_bigM",
        "target_px_lower_bigM",
        "target_py_upper_bigM",
        "target_py_lower_bigM",
        "obstacle_halfspace",
        "trust_px_upper",
        "trust_px_lower",
        "trust_py_upper",
        "trust_py_lower",
        "trust_vx_upper",
        "trust_vx_lower",
        "trust_vy_upper",
        "trust_vy_lower",
    ]
    return labels


def describe_constraint_slot(model_data, idx):
    t, row = idx
    stage_labels = build_stage_row_labels()
    stage_ineq = len(stage_labels)
    terminal_labels = ["terminal_obstacle"] + [
        "terminal_trust_px_upper",
        "terminal_trust_px_lower",
        "terminal_trust_py_upper",
        "terminal_trust_py_lower",
        "terminal_trust_vx_upper",
        "terminal_trust_vx_lower",
        "terminal_trust_vy_upper",
        "terminal_trust_vy_lower",
    ]
    term_logic_count = int(np.asarray(model_data["Glogic_T"]).shape[0])

    if t < int(model_data["T"]):
        if row < stage_ineq:
            return f"stage[{t}].{stage_labels[row]}"
        if row == stage_ineq:
            return f"stage[{t}].logic_branch_input"
        return f"stage[{t}].extra_row_{row}"

    terminal_row = row - (stage_ineq + 1)
    if 0 <= terminal_row < len(terminal_labels):
        return f"terminal.{terminal_labels[terminal_row]}"
    if terminal_row < len(terminal_labels) + term_logic_count:
        offset = terminal_row - len(terminal_labels)
        return f"terminal.logic_{offset}"
    return f"terminal.extra_row_{row}"


def convert_to_problem_data(model_data, rho0: float = 0.1, max_iterations: int = 800):
    T = int(model_data["T"])
    A = np.asarray(model_data["A"])
    B = np.asarray(model_data["B"])
    Q_stage = np.asarray(model_data["Q"])
    R_stage = np.asarray(model_data["R"])
    P_term = np.asarray(model_data["P_term"])
    q_stage = np.asarray(model_data["q"])
    q_T = np.asarray(model_data["q_T"])
    r_stage = np.asarray(model_data["r"])
    x0 = np.asarray(model_data["x0"])
    G = np.asarray(model_data["G"])
    W = np.asarray(model_data["W"])
    h = np.asarray(model_data["h"])
    G_T = np.asarray(model_data["G_T"])
    h_T = np.asarray(model_data["h_T"])
    Glogic_T = np.asarray(model_data["Glogic_T"])
    hlogic_T = np.asarray(model_data["hlogic_T"])

    nx = A.shape[0]
    nu = B.shape[1]
    stage_ineq = G.shape[1]
    term_ineq = G_T.shape[0] + Glogic_T.shape[0]
    logic_row = stage_ineq
    terminal_start = stage_ineq + 1
    nc = stage_ineq + 1 + term_ineq
    D_bin = T

    A_tv = np.broadcast_to(A[None, :, :], (T, nx, nx)).copy()
    B_tv = np.broadcast_to(B[None, :, :], (T, nx, nu)).copy()
    Q_tv = np.zeros((T + 1, nx, nx), dtype=np.float64)
    Q_tv[:-1] = Q_stage
    Q_tv[-1] = P_term
    q_tv = np.zeros((T + 1, nx), dtype=np.float64)
    q_tv[:-1] = q_stage
    q_tv[-1] = q_T
    R_tv = R_stage.copy()
    r_tv = r_stage.copy()
    M_tv = np.zeros((T, nx, nu), dtype=np.float64)
    c_tv = np.zeros((T + 1, nx), dtype=np.float64)
    c_tv[0] = x0

    C_tv = np.zeros((T + 1, nc, nx), dtype=np.float64)
    D_tv = np.zeros((T + 1, nc, nu), dtype=np.float64)
    base_lb = np.full((T + 1, nc), -np.inf, dtype=np.float64)
    base_ub = np.full((T + 1, nc), np.inf, dtype=np.float64)
    fixing_mask = np.zeros((T + 1, nc, D_bin), dtype=bool)

    for t in range(T):
        C_tv[t, :stage_ineq, :] = G[t]
        D_tv[t, :stage_ineq, :] = W[t]
        base_ub[t, :stage_ineq] = h[t]

        D_tv[t, logic_row, 2] = 1.0
        base_lb[t, logic_row] = 0.0
        base_ub[t, logic_row] = 1.0
        fixing_mask[t, logic_row, t] = True

    cursor = terminal_start
    if G_T.shape[0] > 0:
        C_tv[T, cursor:cursor + G_T.shape[0], :] = G_T
        base_ub[T, cursor:cursor + G_T.shape[0]] = h_T
        cursor += G_T.shape[0]
    if Glogic_T.shape[0] > 0:
        C_tv[T, cursor:cursor + Glogic_T.shape[0], :] = Glogic_T
        base_ub[T, cursor:cursor + Glogic_T.shape[0]] = hlogic_T

    admm = ADMMProblemSpec(
        Q=Q_tv,
        q=q_tv,
        R=R_tv,
        r=r_tv,
        M=M_tv,
        A=A_tv,
        B=B_tv,
        c=c_tv,
        C=C_tv,
        D=D_tv,
        base_lb=base_lb,
        base_ub=base_ub,
        fixing_mask=fixing_mask,
        config=ADMMConfig(max_iterations=max_iterations, rho_update_frequency=10_000, eps_abs=1e-3, eps_rel=1e-3, rho_max=1e6),
        rho0=rho0,
    )

    return ProblemData(
        Q=np.eye(nx),
        q=np.zeros(nx),
        A=np.zeros((1, nx)),
        B=np.zeros((1, D_bin)),
        b=np.zeros(1),
        C=np.zeros((0, nx)),
        D_mat=np.zeros((0, D_bin)),
        d=np.zeros(0),
        D=D_bin,
        admm=admm,
    )


def diagnose_case(
    T: int = 30,
    big_m: float = 5.0,
    rho0: float = 0.1,
    max_iterations: int = 800,
    pos_tr_radius: float = 0.75,
    vel_tr_radius: float = 3.0,
    trust_region_start: int = 1,
):
    cfg = SCPMIQPConfig(
        T=T,
        dt=0.2,
        big_m=big_m,
        logic_mode="eventually",
        pos_tr_radius=pos_tr_radius,
        vel_tr_radius=vel_tr_radius,
        trust_region_start=trust_region_start,
    )
    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    model_data = build_scp_miqp_subproblem(x0, cfg, x_bar=None, nominal_side=+1.0)
    prob = convert_to_problem_data(model_data, rho0=rho0, max_iterations=max_iterations)
    adapter = SolverAdapter(prob, batch_size=1)

    lb = prob.admm.base_lb[None, :, :]
    ub = prob.admm.base_ub[None, :, :]
    result = adapter.solve_batch(lb, ub, np.array([True], dtype=bool))

    status = QPStatus(int(np.array(result.status)[0])).name
    obj = float(np.array(result.obj)[0])
    rp = float(np.array(result.primal_res)[0])
    rd = float(np.array(result.dual_res)[0])
    num_iters = int(np.array(result.num_iters)[0])
    branch_z = np.array(result.sol)[0, prob.n:]

    print(
        "case: "
        f"T={T}, M={big_m}, rho0={rho0}, max_iterations={max_iterations}, "
        f"pos_tr_radius={pos_tr_radius}, vel_tr_radius={vel_tr_radius}, "
        f"trust_region_start={trust_region_start}"
    )
    print(f"status={status} obj={obj:.6f} rp={rp:.6f} rd={rd:.6f} num_iters={num_iters}")
    print(f"profile={adapter.last_profile}")
    print(f"branch_z_mean={branch_z.mean():.6f}")
    print(f"branch_z={branch_z}")

    raw = adapter._batched_kernel(
        adapter.cached_factors,
        jax.numpy.asarray(lb),
        jax.numpy.asarray(ub),
        jax.numpy.zeros_like(jax.numpy.asarray(lb)),
        jax.numpy.clip(jax.numpy.zeros_like(jax.numpy.asarray(lb)), jax.numpy.asarray(lb), jax.numpy.asarray(ub)),
        jax.numpy.array([True]),
    )
    x = np.array(raw.x[0])
    u = np.array(raw.u[0])
    w = np.array(raw.w[0])
    y = np.array(raw.y[0])

    logic_row = model_data["G"].shape[1]
    terminal_row = prob.admm.C.shape[1] - 1
    z_logic = w[:-1, logic_row]
    x4_terminal = x[-1, 4]
    z_terminal = -x4_terminal
    w_terminal = w[-1, terminal_row]
    terminal_residual = z_terminal - w_terminal

    print(f"x4_terminal={x4_terminal:.6f}")
    print(f"z_terminal_row={z_terminal:.6f}")
    print(f"w_terminal_row={w_terminal:.6f}")
    print(f"terminal_residual={terminal_residual:.6f}")
    print(f"logic_row_w={z_logic}")
    print(f"logic_input_u3={u[:, 2]}")

    z_full = np.einsum("tmi,ti->tm", prob.admm.C, x) + np.einsum("tmi,ti->tm", prob.admm.D, np.pad(u, ((0, 1), (0, 0))))
    residual = z_full - w
    max_idx = np.unravel_index(np.argmax(np.abs(residual)), residual.shape)
    print(f"max_residual_idx={max_idx} value={residual[max_idx]:.6f}")
    print(f"max_residual_name={describe_constraint_slot(model_data, max_idx)}")
    print(f"max_residual_row_lb={prob.admm.base_lb[max_idx]:.6f} ub={prob.admm.base_ub[max_idx]:.6f}")
    print(f"max_residual_row_z={z_full[max_idx]:.6f} w={w[max_idx]:.6f} y={y[max_idx]:.6f}")


def run_bnb_case(
    T: int = 30,
    big_m: float = 5.0,
    rho0: float = 0.1,
    max_iterations: int = 800,
    pos_tr_radius: float = 0.75,
    vel_tr_radius: float = 3.0,
    trust_region_start: int = 1,
    Np: int = 1,
    Ns: int = 1,
    bnb_max_iter: int = 32,
    time_limit: float = 600.0,
):
    cfg = SCPMIQPConfig(
        T=T,
        dt=0.2,
        big_m=big_m,
        logic_mode="eventually",
        pos_tr_radius=pos_tr_radius,
        vel_tr_radius=vel_tr_radius,
        trust_region_start=trust_region_start,
    )
    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    model_data = build_scp_miqp_subproblem(x0, cfg, x_bar=None, nominal_side=+1.0)
    prob = convert_to_problem_data(model_data, rho0=rho0, max_iterations=max_iterations)

    print(
        "bnb_case: "
        f"T={T}, M={big_m}, rho0={rho0}, max_iterations={max_iterations}, "
        f"pos_tr_radius={pos_tr_radius}, vel_tr_radius={vel_tr_radius}, "
        f"trust_region_start={trust_region_start}, Np={Np}, Ns={Ns}, "
        f"bnb_max_iter={bnb_max_iter}, time_limit={time_limit}"
    )
    incumbent = bnb_solve(prob, Np=Np, Ns=Ns, max_iter=bnb_max_iter, time_limit=time_limit)

    print(f"bnb_incumbent_obj={incumbent.obj}")
    if incumbent.solution is None:
        print("bnb_incumbent_found=False")
        return incumbent

    x_term, branch_z = incumbent.solution
    branch_z = np.asarray(branch_z)
    print("bnb_incumbent_found=True")
    print(f"bnb_incumbent_branch_mean={branch_z.mean():.6f}")
    print(f"bnb_incumbent_branch={branch_z}")
    print(f"bnb_incumbent_terminal_state={np.asarray(x_term)}")
    return incumbent


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    diagnose_case()
    run_bnb_case()

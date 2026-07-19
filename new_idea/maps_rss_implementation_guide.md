# MAPS-RSS 最小实验工程实现指南

本文档把 [selected_stl_solver_idea_v2.md](selected_stl_solver_idea_v2.md) 转成一条可以直接编码、测试和反复修改的实现路径。目标是尽快回答核心假设是否成立，不是一次写出完整、通用、可部署的 STL-MPC 系统。

## 1. 第一阶段到底要交付什么

第一阶段只交付一个 FP64 实验原型：

- 底层连续求解仍使用 RSS 论文代码中的 dynamics-constrained LQR/PAS 与 ADMM 路径；
- 一批 schedule 可以有不同的 active \(C_b,D_b,\ell_b,u_b\)；
- 同一 factor family 使用共同 envelope \(E\) 和共同 PAS numerical factor；
- 实现单节点 semi-proximal ADMM、简单 batch 路径、family-level modified Ruiz、PSD 检查和 exact top-\(K\) polishing；
- 用二维 double integrator、圆形/box 障碍、eventually/dwell/ordered visits 验证数值等价、速度和最终轨迹质量；
- 输出一张简洁结果表，不先建设数据库、日志服务或复杂配置系统。

Definition of done：

1. 单 QP MAPS 收敛到与 exact-Gram ADMM 相同的解；
2. 所有测试 family 都通过 \(E-G_b^\top G_b\succeq0\) 检查；
3. 病态缩放案例不出现 NaN，unscale 后残差正确；
4. batch 中至少存在一个实际 crossover，且统计包含 factor/envelope 时间；
5. 圆形障碍经过多次 SCP 和原始几何验证后得到有效轨迹；
6. 若未达到这些条件，实验能明确显示失败在迭代膨胀、cohort 太小、factor 开销还是 SCP 质量，而不是只返回“慢”。

## 2. 保持文件数量很少

建议第一轮只新增三个文件，并对一个现有文件做小修改：

| 文件 | 内容 |
|---|---|
| primal_dual_ilqr/maps_rss.py | dataclass、envelope、semi-proximal step、family scaling、简单 batch、polish |
| experiments/maps_rss_mvp.py | 生成问题、运行 ablation、打印/保存一张结果表 |
| tests/test_maps_rss.py | 数值等价、PSD、缩放 round-trip、circle SCP 测试 |
| primal_dual_ilqr/admm_tvlqr.py | 暴露“由显式 metric blocks 预计算 PAS factor”的低层入口 |

先不要新建 scheduler、database、CUDA extension、general formula compiler 或几十个 utility 文件。一个 maps_rss.py 在 MVP 阶段较长是可以接受的；算法成立后再按 envelope、scaling、panel 分拆。

可直接复用的现有代码：

- primal_dual_ilqr/admm_tvlqr.py：generate_leaf、associative scan cache、rollout、projection/residual 结构；
- primal_dual_ilqr/optimizers.py：outer SQP、merit line search 和最终 nonlinear 检查入口；
- primal_dual_ilqr/fast_sls.py：完整 RSS/SLS refinement；
- primal_dual_ilqr/stl/geometry.py：Circle、AxisAlignedBox；
- primal_dual_ilqr/stl/rss_adapter.py：stagewise row 表示；
- primal_dual_ilqr/stl/validation.py：最终语义和障碍验证；
- D:\Glen\arch\primal_dual_ilqr\primal_dual_ilqr\admm_tvlqr copy.py：modified Ruiz 的参考实现。它不是当前生产路径的一部分，只移植必要函数并重新测试。

## 3. 固定第一批问题规格

先固定以下规格，不做过早泛化：

- dynamics：二维 double integrator，state 为 \([p_x,p_y,v_x,v_y]\)，control 为 \([a_x,a_y]\)；
- horizon：\(T\in\{32,64\}\)，固定 \(\Delta t\)；
- cost：quadratic tracking + control effort，\(R\succ0\)；
- constraints：每个 stage 最多 \(m_{\rm cap}=16\) 行，缺少行用 mask，不做动态 shape；
- obstacle：2--8 个 circles，另加 box/polytope 作为线性精确对照；
- schedules：CPU 预先生成 Python list，不先接完整 anytime search；
- dtype：JAX x64；
- batch：\(B\in\{1,8,32,128\}\)；
- SCP：最多 8 轮，top-\(K=4\) 做 exact polish/full RSS refine。

MVP 令 projection metric \(W=I\)。若以后需要 diagonal \(W\)，先把 \(W^{1/2}\) 吸收到 active rows 和 bounds 中，再构造 Gram/envelope；不要在 factor、projection 和 PSD verifier 中各自保留一套不一致的 \(W\) 约定。

第一轮公式只需支持：

- \(\mathbf G_{[0,T]}\,\text{safe}\)；
- \(\mathbf F_{[a,b]}\,\text{goal}\)；
- \(\mathbf F_{[a,b-d+1]}\mathbf G_{[0,d-1]}\,\text{goal}\)；
- 两到三个 ordered visits；
- target alternative 与 obstacle separating-side alternative；
- 上述任务的 conjunction。

schedule 可以直接包含 witness times、target choice、每个 obstacle/time 的 corridor 或 face choice。此阶段不需要 binary variable，也不需要 BnB lower bound。

## 4. 最小数据结构

在 maps_rss.py 中先定义以下数据。字段以现有 admm_tvlqr.py 的 shape 为准：

~~~python
from dataclasses import dataclass
from typing import NamedTuple
import jax.numpy as jnp

Array = jnp.ndarray

@dataclass(frozen=True)
class MapsConfig:
    rho_ladder: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
    max_iterations: int = 200
    quantum: int = 8
    eps_abs: float = 1e-5
    eps_rel: float = 1e-5
    psd_tol: float = 1e-9
    jitter_max: float = 1e-6
    ruiz_iterations: int = 5
    screen_iterations: int = 16
    family_iterations: int = 100
    polish_iterations: int = 400

@dataclass(frozen=True)
class BaseQP:
    Q: Array      # [T+1, nx, nx]
    q: Array      # [T+1, nx]
    R: Array      # [T, nu, nu]
    r: Array      # [T, nu]
    M: Array      # [T, nx, nu]
    A: Array      # [T, nx, nx]
    B: Array      # [T, nx, nu]
    c: Array      # [T+1, nx], c[0] stores x0 in current RSS convention

@dataclass(frozen=True)
class NodeRows:
    C: Array      # [T+1, m_cap, nx]
    D: Array      # [T+1, m_cap, nu]
    lb: Array     # [T+1, m_cap]
    ub: Array     # [T+1, m_cap]
    active: Array # [T+1, m_cap], bool
    schedule_id: int

@dataclass(frozen=True)
class MetricBlocks:
    Exx: Array    # [T+1, nx, nx]
    Euu: Array    # [T+1, nu, nu], terminal block is zero
    Exu: Array    # [T+1, nx, nu], terminal block is zero

@dataclass(frozen=True)
class FamilyScaling:
    Sx: Array
    Su: Array
    row_scale: Array
    objective_scale: Array

class MapsResult(NamedTuple):
    x: Array
    u: Array
    w: Array
    y: Array
    iterations: Array
    primal_residual: Array
    dual_residual: Array
    status: Array
    objective: Array
~~~

MVP 可让同一 family 的 row_scale 具有固定 \(m_{\rm cap}\) shape。不同 node 的 inactive slots 仍为零 row、无限 bounds，但 inactive slots 不参与 Gram 构造、residual max 或迭代统计。等算法成立后再换 compact row packing。

## 5. 对现有 RSS 代码做的唯一必要低层改动

当前 precompute_factors 内部由 \(C,D\) 计算 \(C^\top C,D^\top D,C^\top D\)。MAPS 需要直接传入共同 metric blocks：

\[
\widetilde Q=Q+\rho E_{xx},\qquad
\widetilde R=R+\rho E_{uu},\qquad
\widetilde M=M+\rho E_{xu}.
\]

在 admm_tvlqr.py 中新增：

~~~python
def precompute_metric_factors(
    Q, q, R, r, M, A, B, c,
    Exx, Euu, Exu, rho,
):
    ...
~~~

实现只需复制 precompute_factors 的后半段：

1. 用 _pad_admm_inputs 补 terminal control block；
2. 直接构造 tilde_Q、tilde_R、tilde_M；
3. 调 generate_leaf；
4. 调 associative_scan_cache_acp_jax；
5. 生成 \(P,K\)；
6. 返回新的 MetricFactor。

不要把某个虚构的 universal \(C,D\) 塞回 precompute_factors 来间接得到 \(E\)。这会重新引入无用 projection rows，并模糊“metric 与 active operator 分离”的实验。

同时把 get_k/get_K 中使用的

\[
G_t=\widetilde R_t+B_t^\top P_{t+1}B_t
\]

Cholesky factor 放入 MetricFactor。\(K\) 在 factor build 时计算一次；每次迭代的 \(k\) 只做 multi-RHS triangular solve。若暂时改动太大，Phase A 可继续调用当前 get_k，先验证正确性；性能实验前必须缓存。

## 6. 单节点 semi-proximal ADMM 的精确实现

令当前迭代为 \(x^k,u^k,w^k,y^k\)，并记

\[
g^k=C_bx^k+D_bu^k,\qquad
s^k=g^k+y^k-w^k.
\]

共同 metric 分块为

\[
E=
\begin{bmatrix}
E_{xx} & E_{xu}\\
E_{xu}^\top & E_{uu}
\end{bmatrix}.
\]

传入 shared-factor LQR/PAS 的线性项必须是

\[
\begin{aligned}
\widetilde q^k
&=q+\rho C_b^\top s^k
-\rho(E_{xx}x^k+E_{xu}u^k),\\
\widetilde r^k
&=r+\rho D_b^\top s^k
-\rho(E_{xu}^\top x^k+E_{uu}u^k).
\end{aligned}
\]

随后：

~~~python
def maps_iteration(base, rows, metric_factor, state):
    x_prev, u_prev, w_prev, y_prev = state

    g_prev = apply_rows(rows.C, rows.D, x_prev, u_prev)
    s_prev = g_prev + y_prev - w_prev

    q_bar = (
        base.q
        + rho * row_adjoint_x(rows.C, s_prev)
        - rho * metric_adjoint_x(metric, x_prev, u_prev)
    )
    r_bar = (
        pad_terminal(base.r)
        + rho * row_adjoint_u(rows.D, s_prev)
        - rho * metric_adjoint_u(metric, x_prev, u_prev)
    )

    x_new, u_new = solve_affine_with_cached_metric(
        metric_factor, q_bar, r_bar, base.c
    )

    g_new = apply_rows(rows.C, rows.D, x_new, u_new)
    w_new = clip_active(g_new + y_prev, rows.lb, rows.ub, rows.active)
    y_new = y_prev + masked(g_new - w_new, rows.active)
    return x_new, u_new, w_new, y_new
~~~

最容易写错的是符号。单元测试应直接比较该 primal subproblem 的梯度与显式 dense KKT solve，而不是只看最后 objective 相近。

初始化保持简单：

1. 用 unconstrained LQR 或上一条 trajectory 得到满足 affine dynamics 的 \(x^0,u^0\)；
2. \(w^0=\Pi_{[\ell,u]}(C_bx^0+D_bu^0)\)；
3. \(y^0=0\)；
4. family/\(\rho\) 迁移时保留 \(x,u,w\)，并按 scaled-dual 约定缩放 \(y\)。

## 7. 残差和停止条件

不要只沿用当前 row-space 的 \(\rho\|w^k-w^{k-1}\|_\infty\) 作为唯一 dual residual。对约束 \(G\xi-w=0\)，primal residual 是：

\[
r_{\rm pri}=\|G\xi-w\|_\infty.
\]

MAPS 还必须把 semi-proximal 变化计入 dual/stationarity residual。令

\[
\Pi_b=\rho(E-G_b^\top G_b),
\]

则可使用

\[
r_{\rm dual}^{\rm MAPS}
=\left\|
\rho G_b^\top(w^k-w^{k-1})
+\Pi_b(\xi^k-\xi^{k-1})
\right\|_\infty.
\]

当 \(E=G_b^\top G_b\) 时，第二项为零，退化为普通 ADMM dual residual。实现时不必显式形成整条 trajectory 的 \(\Pi_b\)；分别计算 \(E\Delta\xi\) 与 \(G_b^\top(G_b\Delta\xi)\) 即可。若忽略这一项，越松的 envelope 越可能在 \(\xi\) 仍明显移动时被错误判定为收敛。

另外在测试/最终 polish 计算完整 stationarity residual：

\[
r_{\rm stat}
=\left\|H\xi+h+G^\top\mu+\mathcal D^\top\nu\right\|_\infty,
\]

其中 \(\mathcal D\xi=d\) 表示 dynamics。若不方便显式形成 dynamics multiplier，可先利用 LQR costate 恢复 \(\nu\)，或用 dense reference 只在小测试中计算。

停止条件同时要求：

- normalized primal residual 过阈值；
- dual 或 stationarity residual 过阈值；
- 当前迭代全部 finite；
- unscale 后原始 constraint violation 小于 original tolerance。

screen 阶段可提前停止并返回 SCREENED，但不能返回 QP_CONVERGED。

## 8. MVP envelope：只实现三种

### 8.1 Exact Gram baseline

对每个 node 单独使用

\[
E_b=G_b^\top G_b.
\]

这是最快收敛但不共享 numerical factor 的参照。所有 MAPS 结果最终都要与它或 high-accuracy dense/reference solver 比较。

### 8.2 Finite-family Gershgorin diagonal envelope

对一个 disjunctive group 的每个 alternative \(a\)，先形成 stage-local

\[
H_a=J_a^\top J_a,\qquad J_a=[C_a\;D_a].
\]

定义

\[
e_i=\max_a\left((H_a)_{ii}+\sum_{j\ne i}|(H_a)_{ij}|\right),
\qquad E_g=\operatorname{diag}(e).
\]

则每个 \(E_g-H_a\) 都是对称、对角占优且对角非负，因此为 PSD。对同一 stage 同时必须成立的 groups 求和：

\[
E_t=H_{\rm mandatory,t}+\sum_g E_{g,t}.
\]

这不需要 SDP dependency，代码短，适合作为第一种可验证 envelope。它可能较松，所以必须同时报告 trace ratio 和迭代膨胀。

### 8.3 Circle/方向组解析 envelope

圆障碍线性化的一行只作用于 position：

\[
n^\top p\ge r+n^\top c,\qquad \|n\|_2=1.
\]

若一个 group 在该 stage 至多选择一个方向，则

\[
E_g=S_p^\top I_2S_p
\succeq S_p^\top nn^\top S_p.
\]

若同一 stage 最多同时激活 \(K\) 个独立 obstacle groups，使用

\[
E_t=K\,S_p^\top I_2S_p
\]

作为简单解析 envelope。为了避免 \(K\) 跨 batch 变化太大，按 active obstacle count 分成例如 1--2、3--4、5--8 三个 family。

MVP 不实现 scene-specific SDP。若 Gershgorin/解析 envelope 已经完全不可用，可在离线 notebook 中用 SDP 估计“最紧共同 envelope 的理论上限”；只有这个上限明显有效，才值得以后增加 SDP builder。

## 9. PSD verifier 是硬门，不是 debug print

实现：

~~~python
def verify_envelope(metric, nodes, tol):
    worst = float("inf")
    worst_id = -1
    for node in nodes:
        for t in range(T + 1):
            J = concatenate_active(node.C[t], node.D[t])
            E = assemble_metric(metric, t)
            lam_min = eigvalsh(symmetrize(E - J.T @ J))[0]
            if lam_min < worst:
                worst, worst_id = lam_min, node.schedule_id
    return worst >= -tol, worst, worst_id
~~~

构建 family 后立即在 CPU/FP64 检查全部 MVP nodes。性能版可只在 family build 时检查 unique alternatives，但第一阶段不需要省这点时间。

如果 \(-10^{-12}\) 级小负值来自舍入，增加

\[
\delta_E=\max(0,-\lambda_{\min})+10^{-10}\|E\|_2.
\]

如果明显违反，不允许自动加一个巨大 identity 继续跑；直接返回 INVALID_ENVELOPE，修正 group coverage 或构造公式。

## 10. family-level modified Ruiz

### 10.1 为什么不能逐 node 缩放

变量变换取

\[
x=S_x\hat x,\qquad u=S_u\hat u,
\]

row scaling 取

\[
\hat g=R_g(Cx+Du).
\]

如果每个 node 使用不同 \(S_x,S_u\)，共同 Hessian 会变成不同的

\[
\hat H_b+\rho\hat E_b,
\]

从而失去共享 numerical factor。因此 scaling 是 family 数据，而不是 node 数据。

### 10.2 最小移植方法

从旧架构副本移植 RuizScaling、ruiz_equilibrate_mpc、apply_ruiz_scaling_to_problem 的核心，但做三点简化：

1. 只支持固定 \(S_x,S_u\) 和 \(m_{\rm cap}\) row slots；
2. 以 family 中所有 unique active rows 的 union/maximum magnitude 计算 row norm，不用每 node 单独计算；
3. 先关闭 objective scalar scaling；变量/行 round-trip 通过后，再打开一个 family-common scalar \(\gamma\)。

正确顺序：

~~~text
collect family rows
-> compute one Sx, Su and row scaling
-> scale base QP and all family rows/bounds
-> build envelope from scaled rows
-> verify PSD in scaled coordinates
-> build factors for every rho bucket
-> scale warm starts and solve
-> unscale result and validate
~~~

必须测试：

- scale -> unscale 恢复 \(x,u,w\)；
- scaled dynamics 与 original dynamics 等价；
- scaled row value与 scaled bounds 等价；
- scaled objective 与 original objective 只差统一正比例；
- dual unscale 后 stationarity residual 正确；
- family 内所有 nodes 的 factor signature 完全相同。

## 11. 简单 batch 实现

第一版不写 panel PAS。先做：

~~~python
solve_one = jax.jit(solve_maps_node)
solve_batch = jax.jit(jax.vmap(
    solve_one,
    in_axes=(None, 0, None, 0),
))
~~~

其中 base 和 metric_factor 共享，rows 与 warm start 沿 batch 变化。为避免不同 lane 的 while-loop 导致全部被最慢 lane 拖住，MVP 可以固定执行 quantum 次迭代并在 Python 外层重排：

1. 一个 compiled kernel 固定执行 8 次；
2. 返回每个 lane 的 residual/status；
3. CPU 仅在实验版做 completed/hard 分组；
4. 下一 quantum 再调用对应 family/\(\rho\) kernel。

这已经足够验证 sharing 与 iteration inflation。只有 vmap 版证明算法值得继续，才实现 device compaction 与 blocked panel PAS。

## 12. 简单 rho ladder

factor build 时为 \(\rho=(0.1,1,10,100)\) 各建一个 MetricFactor。每个 quantum 后：

- 若 \(r_{\rm pri}>10r_{\rm dual}\)，迁移到更大相邻 \(\rho\)；
- 若 \(r_{\rm dual}>10r_{\rm pri}\)，迁移到更小相邻 \(\rho\)；
- 否则保持；
- 每 lane 最多迁移两次；
- scaled dual 按 \(y_{\rm new}=(\rho_{\rm old}/\rho_{\rm new})y_{\rm old}\) 重缩放。

不要在 MVP 实现任意连续 \(\rho\)、每次迁移即时 factorization 或复杂学习式策略。

## 13. 从 screen 到有效解的三层路径

### 13.1 Wide screen

- 使用较宽 family；
- 固定 16 iterations；
- 输出 residual、constraint violation、近似 objective、最小 clearance；
- 只做排序，不声明可行。

### 13.2 Tight-family solve

- 取前 25% 或固定前 16 个；
- 根据 active-count/normal-sector 进入 2--4 个更紧 families；
- 最多 100 iterations；
- 收敛者进入候选集。

### 13.3 Exact top-\(K\) polish

- 取 \(K=4\)；
- 为每个 node 使用 exact active Gram 单独 factor；
- warm-start 后以严格 tolerance 求解；
- unscale，计算 original objective；
- 通过原 dynamics、geometry、inter-sample 和 STL validator；
- 只从 VALIDATED_FEASIBLE 中选择 incumbent。

这一步不是多余补丁。它把“共享 metric 快筛”和“最后足够好的可信轨迹”分开，并能测出 screen 排序是否真的有效。

## 14. 圆形障碍物与多次 SCP

### 14.1 生成线性化 row

对 anchor \(\bar p_t\)、圆心 \(c_j\)、膨胀半径 \(R_j=r_j+r_{\rm robot}+m\)：

\[
n_{jt}=\frac{\bar p_t-c_j}{\|\bar p_t-c_j\|},
\qquad
n_{jt}^\top p_t\ge R_j+n_{jt}^\top c_j.
\]

若分母小于 \(10^{-6}\)：

1. 优先使用上一轮同 obstacle/time 的 normal；
2. 否则使用 corridor seed 指定的 left/right normal；
3. 仍没有则结束这个 initialization，状态为 UNKNOWN_SCP。

### 14.2 最小 SCP loop

~~~python
anchors = make_corridor_seeds(problem, count=3)
solutions = []

for anchor in anchors:
    trust_radius = initial_trust_radius
    for scp_iter in range(8):
        rows = linearize_circles(anchor, trust_radius)
        families = build_families(rows)
        candidate = screen_solve_polish(families, warm_start=anchor)

        if not candidate.has_qp_solution:
            trust_radius *= 0.5
            continue

        accepted = merit_line_search_on_original_problem(anchor, candidate)
        if not accepted:
            trust_radius *= 0.5
            continue

        anchor = accepted.trajectory
        if original_violation(anchor) < tol:
            solutions.append(anchor)
            break
~~~

先只实现 position trust region 和一个非负 slack penalty。不要第一轮同时加入复杂 filter-SQP、elastic mode 状态机或二阶障碍模型。

### 14.3 原始几何验证

每个 knot 检查

\[
\|p_t-c_j\|_2-R_j\ge-\epsilon_{\rm geom}.
\]

对从 \(p_t\) 到 \(p_{t+1}\) 的线段，解析计算圆心到 segment 的最小距离；若系统 rollout 在 step 内不是线段，则用原 dynamics dense rollout 或自适应细分。validator 不通过就不产生 incumbent，而是把违反 obstacle/time 加入下一轮 active set。

## 15. 预生成多场景 schedule

为避免 general compiler 干扰数值实验，在 experiments/maps_rss_mvp.py 直接生成以下 schedule：

1. Eventually：枚举 witness \(\tau\in[a,b]\)；
2. Dwell：枚举 start \(\tau\)，激活 \(\tau,\ldots,\tau+d-1\) 的 goal rows；
3. Ordered visits：只生成满足 \(\tau_1+d_1\le\tau_2\) 的 pairs；
4. Target alternatives：每个 event 选择一个 target region；
5. Box obstacles：每个相关 obstacle/time 选择 left/right/top/bottom face；
6. Circle obstacles：由 3--5 个 corridor seeds 给出初始 side，之后由 SCP normal 更新；
7. 多任务组合：对合法 witness/target/side choices 做 bounded Cartesian product，达到 batch 上限后使用固定随机 seed 采样。

实验只要求 schedule 完整、互异并可重现，不要求首版 producer 最优。保留一个小规模 exhaustive set，用来检查 heuristic schedule subset 是否漏掉已知好解。

## 16. 测试按这个顺序写

### Test 1：primal RHS 符号

用 \(T=3,n_x=2,n_u=1\) 的随机强凸问题，显式形成 semi-proximal primal subproblem，比较 dense KKT 解与一次 cached PAS 解。绝对误差目标 \(10^{-9}\)。

### Test 2：fixed-point equivalence

同一 active-row QP 比较：

- exact-Gram ADMM；
- scalar/diagonal envelope MAPS；
- Gershgorin group envelope MAPS。

收敛后 \(x,u\)、objective 和 constraint violation 一致；允许 iteration count 不同。

### Test 3：PSD coverage

随机生成互斥 row groups，对全部 alternatives 检查最小特征值。故意放入 family coverage 外 row，必须返回 INVALID_ENVELOPE。

### Test 4：Ruiz round-trip

把 state、control、cost 和 rows 分别乘 \(10^{-6}\) 到 \(10^6\) 的尺度，检查：

- 无 NaN；
- scale/unscale 等价；
- 原坐标 residual 正确；
- family 内 factor 不随 node 变化。

### Test 5：rho migration

迁移前后比较 unscaled multiplier；相同 \(x,w\) 下 KKT quantities 不应跳变。每 lane 的迁移次数和 bucket id 可追踪。

### Test 6：batch isolation

人工让一个 lane 的输入包含 NaN。该 lane 返回 UNKNOWN_NUMERICAL，其他 lanes 的结果与单独 solve 一致。

### Test 7：circle SCP

二维 start-goal 直线穿过圆障碍。至少三个 seeds 中应有一个产生绕行轨迹；最终 knot 与 segment clearance 都通过。

### Test 8：top-\(K\) polish

构造 screen objective 排序不完全准确的 batch，检查只有 exact-polish + validator 后的候选才会成为 incumbent。

## 17. 实验脚本只打印这些列

结果表每个 method/scene 一行：

| 列 | 含义 |
|---|---|
| method | exact、global、family、family+polish |
| scene | simple、ill_scaled、narrow、circle_scp |
| T、B、family_count | 基本规模 |
| median_family_size | 实际共享规模 |
| envelope_build_ms | 构造与 PSD 检查 |
| factor_ms | 所有 factors 总时间 |
| iteration_ms | steady-state solve |
| median/p95_iterations | 迭代膨胀 |
| time_first_valid_ms | 首条原问题有效轨迹 |
| valid_rate | fixed budget 成功率 |
| objective | 最终原始 objective |
| min_clearance | 原始几何最小 margin |
| status_counts | converged/max_iter/numerical/invalid |

可以同时保存一份 CSV 和一个包含 trajectories 的 NPZ；不需要 schema version、数据库或复杂 artifact manager。

首次运行的 JIT compile time 单独打印，不和 steady-state 混合。MPC 实验同时报告 cold first step 和 warm subsequent steps。

## 18. 建议的实现顺序

### Phase A：两天，证明公式

1. 新增 MetricBlocks；
2. 新增 precompute_metric_factors；
3. 写单节点 maps_iteration；
4. 完成 Test 1--2；
5. 若 fixed-point 不等价，停止其他开发，先修公式。

### Phase B：两天，证明 envelope

1. exact、Gershgorin、circle analytic builders；
2. PSD verifier；
3. family signature：先只用 active-count bucket；
4. 完成 Test 3；
5. 画 trace ratio 与 iteration inflation 散点图。

### Phase C：两天，补数值稳定

1. 移植最小 family-level Ruiz；
2. 对称化、有界 jitter、finite checks；
3. \(\rho\) ladder；
4. 完成 Test 4--6。

### Phase D：两天，做真实 batch

1. JAX vmap + fixed quantum；
2. exact/global/family ablation；
3. 缓存 control Schur Cholesky；
4. 测 \(B=1,8,32,128\) crossover；
5. 若没有任何 crossover，先分析 factor/iteration/gather 时间，不写 panel kernel。

### Phase E：三天，做质量闭环

1. 圆形障碍 row 和 3 个 corridor seeds；
2. 最小 SCP trust region/line search；
3. top-\(K\) exact polish；
4. 原始 geometry/STL validator；
5. 完成 Test 7--8 与 time-to-first-valid 表。

### Phase F：通过门槛后

只有前五阶段同时通过，才继续：

- blocked panel PAS；
- GPU device compaction；
- 真实 anytime schedule producer；
- 完整 RSS/SLS top-\(K\) refinement；
- moving obstacles 与更广 STL fragment；
- 论文规模 benchmark。

## 19. 何时修改 idea，何时停止

继续 MAPS 主线需要看到：

- family envelope 的 median iteration inflation 最好小于 2.5 倍；
- 实际 median family size 至少 16；
- 包含 build/factor/polish 后仍改善 time-to-first-valid；
- exact polish 后 objective 与 high-accuracy reference 一致；
- circle/SCP 场景有稳定的 validated success rate。

若 global envelope 失败而 family envelope 成功，就把论文主版本固定为“自动 small factor families”，global 仅为 baseline。若最紧可实现 family 仍导致超过 3 倍迭代、真实 cohort 很小、或 exact polish 抵消全部收益，应停止 shared-metric 主线。

不要用以下方式把失败包装成成功：

- 对每张地图手工调 family；
- 忽略 envelope/factor/JIT 时间；
- 把 screen 中间点当最终 QP 解；
- 把 MAX_ITER/SCP failure 当 infeasible；
- 只报告 QP/s 而不报告 time-to-first-valid；
- 只在简单宽阔场景报告平均值；
- 在算法未成立前用大量 scheduler/CUDA 工程掩盖核心瓶颈。

## 20. 最小伪代码总览

~~~python
base, nodes = make_experiment(seed)
families = partition_nodes(nodes, simple_signature)

all_screened = []
for family in families:
    scaling = build_family_ruiz(base, family)
    base_s, nodes_s = apply_family_scaling(base, family, scaling)

    metric = build_group_envelope(nodes_s)
    assert verify_envelope(metric, nodes_s, cfg.psd_tol)

    factor_ladder = {
        rho: precompute_metric_factors(base_s, metric, rho)
        for rho in cfg.rho_ladder
    }
    screened = solve_quantized_vmap(
        base_s, nodes_s, metric, factor_ladder, cfg.screen_iterations
    )
    all_screened.extend(unscale_results(screened, scaling))

tight_candidates = select_for_tight_families(all_screened)
tight_results = solve_tight_families(tight_candidates)

polished = []
for candidate in top_k(tight_results, k=4):
    exact = solve_exact_gram(candidate, warm_start=candidate)
    if validate_original_problem(exact):
        polished.append(exact)

incumbent = min(polished, key=original_objective)
print_result_table()
~~~

这条主线足够小，可以快速定位 idea 是否成立；又保留了后续替换 envelope、加入 panel PAS、扩展 STL 场景和接回完整 RSS/SLS 的清晰接口。

# MAPS-RSS：面向 GPU STL-MPC 的共享度量半近端 RSS 求解器

**结论状态：GATED GO——先做两周数值 MVP；通过门槛后才建设完整 STL-MPC 系统。**  
**复审版本：v2.1（2026-07-19）。本次新增数值稳定性、效率、解质量和环境信息依赖的失败模式审计，并给出可直接落地的最小实现边界。**  
**本说明取代此前将 universal row bank 或 CTW certificate learning 作为首要贡献的判断，但保留旧说明作为研究记录。**

## 1. 最终选择

重新从 RSS 数值路径、STL 组合结构和截至 2026-07 的近邻论文出发，最值得押注的单一版本是：

> **MAPS-RSS（Mask-Agnostic Proximal Splitting for RSS）**：把每个 STL witness、目标 alternative 和障碍物安全面产生的可选约束组织成互斥逻辑组；为每组构造一个紧的 Gram 上包络；在 RSS 的 ADMM primal step 中加入精确的半近端补偿，使一批具有不同激活约束矩阵的 QP 仍共享同一个数值 Riccati/PAS 因子；随后用 multi-RHS、分块 PAS 和固定迭代 quantum 的 GPU page 执行这些 QP。

这不是 BnB 论文。逻辑层用 event/witness DAG、时间窗传播和 anytime schedule producer 生成完整而互异的候选；它可以是 beam、LCG 或公平枚举，不需要从松弛解分支，也不使用未经认证的 objective bound。论文的主贡献是 **disjunctive Gram envelope + exact shared-metric semi-proximal ADMM + panel PAS**，而不是搜索树本身。

第一篇不把 CTW/Farkas conflict learning 设为必要条件。它是数值内核通过后很有价值的第二阶段：证书可以减少 QP 数，但不是证明 GPU 内核成立所必需的第二个高风险假设。所有求解失败在首版都只返回 `UNKNOWN`；只有原问题 validator 通过的轨迹才报告为可行。

## 2. 为什么结论改变

### 2.1 当前 RSS 的真实不变量

活跃路径仍是 `optimizers.py::mpc -> compute_search_direction -> fast_sls.py -> admm_tvlqr.py`。RSS 论文中的核心是 SQP、GPU QP、parallel associative scan（PAS）、ADMM factor caching 和 SLS robust tightening；本方案保留这些组件及相邻时间动力学。

在 [`admm_tvlqr.py`](../primal_dual_ilqr/admm_tvlqr.py) 的 `precompute_factors` 中，标准 ADMM 构造

\[
\widetilde Q=Q+\rho C^\top C,\qquad
\widetilde R=R+\rho D^\top D,\qquad
\widetilde M=M+\rho C^\top D.
\]

因此：

- 真正决定 PAS 二次因子的量是 \(Q,R,M,A,B,C,D,\rho\)；
- \(q,r,c\) 只进入 affine/RHS pass，本来就应与结构因子分离；
- 把未激活的 universal rows 设为 \([-\infty,+\infty]\) 只改变 projection，不会从 \(C^\top C\) 中删除这些行；
- 当前原型的 universal row bank 在固定点上可以正确，却可能因 union-Gram、projection memory 和 iteration inflation 丧失吞吐优势；
- 当前仓库还没有真正的 STL GPU `solve_batch` 实现，只有协议和 mock 测试，所以不能把现有 16 个语义测试误当成 GPU 加速证据。

### 2.2 2026 年 GPU MPC 论文已经改变 novelty 边界

RSS 原论文已经提出 SQP + ADMM + PAS + adaptive caching 的 GPU-SLS 求解器，并报告大规模鲁棒非线性 MPC 的显著加速：[GPU-SLS/RSS](https://arxiv.org/abs/2604.07644)。

更重要的是，2026-07-13 发布的 [WarpMPC](https://arxiv.org/abs/2607.11603) 已经直接占据“大 batch、固定 sparsity、unrolled LDL、GPU SQP/ADMM”这一泛化故事；[TurboMPC](https://arxiv.org/abs/2606.24039) 也已覆盖全 GPU、可微 SQP+ADMM 和长 horizon。因而以下主张已经不够：

- 把 RSS `vmap` 一下；
- 固定 sparsity 后批量 factorize；
- 做 async queue、padding reduction 或 compaction；
- 泛称 GPU STL-MPC；
- 泛称 GPU BnB。

MAPS-RSS 必须证明的区别是：**不同 QP 不仅 RHS/bounds 不同，激活的数值约束矩阵 \(G_b\) 也不同，但经过精确半近端补偿后仍共享同一个数值因子。** WarpMPC 共享的是结构并优化每个实例的 factorization；MAPS-RSS 要共享的是实际 numerical factor。

## 3. 候选淘汰结果

| 候选 | 实际提速可能性 | GPU solver 论文契合度 | 主要问题 | 决策 |
|---|---:|---:|---|---|
| Universal-row MORSE-RSS | 中 | 中低 | free row 仍进入 union-Gram；memory 和迭代可能随所有 alternatives 增长 | 淘汰为主线；保留 baseline |
| CTW / certified witness conflicts | 中高但强依赖冲突密度 | 中 | SMC、STL-Benders、conflict learning 相邻工作很多；更像逻辑/规划论文，exact certificate pipeline 昂贵 | 数值门槛后作为第二阶段 |
| Generic GPU BnB | 中 | 低 | mixed-binary MPC 的 GPU-aware batched BnB 已有；frontier divergence 仍在 | 淘汰 |
| Smooth/exact STL + GPU SQP | 中高 | 低中 | 2025--26 exact-smooth、SCvx、STLCG++ 已很拥挤；仍有 nonconvex local minima | 只作 warm-start baseline |
| Low-rank Riccati/PAS updates | 高但工程风险高 | 中 | 低秩 Riccati 修改已有明确先验；完整 GPU persistent tree 难 | 后续优化，不作主贡献 |
| Logic-group envelope + semi-proximal ADMM + panel PAS | **高** | **高** | 最大风险是 envelope 太松；需最早证伪 | **唯一主推** |

如果研究目标改成“可认证的 STL planning/SMC 论文”，CTW/SMC 可能是更好的选择；但在明确要求 **GPU 求解器类论文** 的条件下，MAPS-RSS 的论文定位更清楚，也更直接利用 RSS 的独特数值结构。

## 4. 第一版问题类

第一版采用 sampled-time、bounded、positive-normal-form 的 **event-graph STL fragment**。物理模型先限定为 affine LTI/LTV，代价为 convex quadratic，原子谓词为凸多面体或有限个凸 mode：

\[
x_{t+1}=A_tx_t+B_tu_t+c_t,
\qquad t=0,\ldots,T-1.
\]

支持的模板为：

1. sampled safety：\(\mathbf G_{[0,T]}s\)；
2. bounded eventually：\(\mathbf F_{[a,b]}p\)；
3. dwell：\(\mathbf F_{[a,b-d+1]}\mathbf G_{[0,d-1]}p\)；
4. target/corridor alternatives：\(p_1\vee\cdots\vee p_k\)；
5. ordered 或 partially ordered visits；
6. atomic guard 到 atomic target 的 bounded strong-until；
7. 上述任务的 conjunction、有限 DAG 和有限 OR 组合；
8. 多个静态或已知时变多面体障碍物的 outside-set disjunction。

首篇明确不支持：semantic exactly-once、一般 trigger-response、任意复合 until、无界 temporal operators、任意 negation、任意深度的 general STL。Exactly-once 不能由“只选一个 witness”得到；trigger-response 可能在每个 endogenous trigger 处产生新 obligation。把这些算子塞进首版只会放大逻辑搜索和 envelope，而不会更好地验证数值贡献。

### 4.1 Witness/event 分解

对每个 bounded \(F\) 或 dwell 事件设置 witness start \(\tau_e\)，对每个 target/corridor disjunction 设置 categorical choice \(q_e\)。对 precedence edge \(i\to j\) 保持 CPU 侧 difference constraint：

\[
\tau_j\ge \tau_i+d_i+\underline T(q_i,q_j).
\]

一个完整 schedule \(b=(\tau,q,\text{faces})\) 只在选定 stage 加入局部 predicate rows；物理 dynamics 仍只连接 \(t,t+1\)。对 bounded strong-until，schedule 选择终止时刻，并在之前的 stages 激活 atomic guard rows。

对这个 fragment 可用结构归纳证明：

\[
x\models\varphi
\quad\Longleftrightarrow\quad
\exists b\in\mathcal B_\varphi:\ x\in\mathcal P_b,
\]

其中每个 \(\mathcal P_b\) 是 dynamics 加 stage-local convex predicates 的轨迹 QP feasible set。

### 4.2 多障碍物与多场景

对二维 box/polytope 障碍物，outside-set 是各 separating face halfspace 的 OR。每个 `(obstacle, stage/segment)` 是一个逻辑组，schedule 至多选择一个安全面；移动障碍物允许 bounds 随时间变化。目标区域 alternatives、多个到访顺序和 dwell 可以与这些组共同存在。

为避免“整段必须属于一个安全面”在拐角处过度保守：

- knot-level scout 用安全面组快速产生候选；
- segment validator 使用 Bernstein/control-point 或解析 clearance；
- 若一段在拐角附近需要换面，只细分该段并新增两个局部 face groups；
- circle/一般 smooth obstacle 由 RSS SQP 线性化和原始 signed-distance validator 处理，但其失败不能产生全局 no-good。

这覆盖与 fewer-binary STL 工作相似的多区域、多障碍、多时间 disjunction 场景，但不是把它重新编码成 monolithic MILP。[Kurtz--Lin](https://arxiv.org/abs/2204.06367) 已经说明 conjunction 无需 binary、disjunction 可用对数 binary；这里 categorical event choices 的作用是直接生成相关凸 QP batch。

## 5. 核心数值算法

### 5.1 Schedule-specific QP

把一条满足 dynamics 的 state-control trajectory 记为 \(\xi\)。schedule \(b\) 激活的 stage-local constraints 写成

\[
\ell_b\le G_b\xi\le u_b.
\]

RSS 标准 scaled ADMM 的 primal Hessian 含 \(H+\rho G_b^\top W G_b\)，所以 \(G_b\) 一变，数值因子就变。

### 5.2 Disjunctive Gram envelope

把必选物理约束记为 group 0，把每组逻辑 alternatives 记为 \(g=1,\ldots,m\)。在每个 stage 构造

\[
E_t=G_{0,t}^{\top}WG_{0,t}+\sum_g E_{g,t},
\]

并要求

\[
E_{g,t}\succeq G_{g,a,t}^{\top}WG_{g,a,t},
\qquad \forall a\in\mathcal A_{g,t}.
\]

则对这个 factor family 中的所有 schedule 都有

\[
E-G_b^\top WG_b\succeq0.
\]

关键点是按“每组至多选一个”取上包络，而不是把所有 alternatives 的 Gram 求和。envelope 必须在 family-common Ruiz 缩放后的坐标中构造。主版本的优先级修正为：

1. 对 circle directions、box/axis-aligned faces 使用与地图参数无关的解析 envelope；
2. 对当前 horizon 的有限 alternatives 使用可证明 PSD 的 spectral/Gershgorin diagonal envelope；
3. 若 active count、时间位置或法向分布差异大，按自动、可重复的 signature 建 2--4 个 families，而不是一个 mega family；
4. 小规模 scene-specific SDP 仅用作 tightness upper-bound ablation，不作为主方法成立的前提。

### 5.3 Exact shared-metric semi-proximal ADMM

在 schedule \(b\) 的 primal update 中加入

\[
\Pi_b=\rho(E-G_b^\top WG_b)\succeq0
\]

对应的 proximal term：

\[
\frac12\|\xi-\xi^k\|_{\Pi_b}^2.
\]

于是 augmented Hessian 与 proximal Hessian 相加后精确成为

\[
H+\rho G_b^\top WG_b+\Pi_b=H+\rho E,
\]

与 schedule 无关。节点差异只进入 linear RHS：

\[
h_b-\rho E\xi_b^k
+\rho G_b^\top W(G_b\xi_b^k+y_b^k-z_b^k).
\]

随后仍执行 RSS 的 dynamics-constrained LQR/PAS solve、box projection 和 scaled-dual update。

这比 universal row bank 强在：

- 未激活 rows 不放入 projection buffer；
- alternative normals 可以不同，不要求同一个 \(C,D\) row bank；
- full-union Gram 是一个很松的可行 envelope，而不是唯一选择；
- shared factor 仍由 RSS 的 \(Q/R/M/A/B\) 和 stagewise envelope 承载。

### 5.4 正确性命题

**命题 1（因子不变且固定点精确）。** 假设 schedule QP 为 proper closed convex，dynamics affine，\(H\succeq0\)，存在 primal-dual solution，且 \(E-G_b^\top WG_b\succeq0\)。对每个 \(b\) 运行上述 two-block semi-proximal ADMM，则：

1. 所有 schedule 的 primal linear system 具有相同 Hessian \(H+\rho E\)；
2. proximal term 在 fixed point 的一阶条件中消失；
3. 在标准 semi-proximal ADMM 条件下，极限点是原 schedule QP 的 primal-dual solution，而不是 relaxation 或近似 QP 的解。

**证明要点。** 第一条来自 Hessian 恒等式。对收敛序列有 \(\xi^{k+1}-\xi^k\to0\)，所以 \(\Pi_b(\xi^{k+1}-\xi^k)\to0\)；其余 KKT 条件就是原问题的 stationarity、dynamics equality、projection feasibility 与 dual feasibility。全局收敛可调用 two-block semi-proximal ADMM 的标准结果；论文需按本问题记号完整重写假设。Semi-proximal ADMM 本身不是新算法，已有明确理论，例如 [Li--Sun--Toh](https://arxiv.org/abs/1409.2679)；新颖性假设是 STL disjunctive groups 所诱导的紧 envelope、numerical-factor invariance 及其 GPU panel execution。

**不保证的内容。** 固定 iteration budget 不证明 infeasible；非线性 SQP 的 local failure 不证明原问题 infeasible；deadline 下未遍历全部 schedules 不证明 UNSAT 或 global optimality。

## 6. 失败模式审计与补充设计

这一节不是给 MAPS-RSS 增加一层“万能托底”，而是明确它在哪些条件下会坏、首版必须实现哪些防护，以及什么现象意味着核心假设应被放弃。要首先区分三个经常被都称为“loose”的概念：

1. **metric loose**：\(E-G_b^\top WG_b\) 很大，semi-proximal ADMM 收敛变慢；只要最终收敛，QP 极限解不变；
2. **optimization loose**：在固定迭代预算下残差仍大，却把中间点当成 QP 解；这会直接损害可行性和目标值；
3. **model/local loose**：SCP 只使用局部线性化、障碍物只在 knots 检查、schedule 集合未充分搜索；即使每个 QP 解得很准，也不代表原非线性 STL 问题全局最优或连续时间安全。

因此，MAPS-RSS 的核心风险不是“envelope 会把原约束放松”。它没有放松约束；真正风险是 envelope 太大导致有限时间内不收敛，或者后续误把未收敛点、局部 SCP 点当成最终答案。

### 6.1 数值异常：来源、处理顺序与状态语义

#### 6.1.1 主要异常来源

- \(Q,R,M\)、共享 envelope 和 Schur complement 在有限精度下失去对称性或正定性，导致 Cholesky/PAS 出现 NaN；
- \(E-G_b^\top WG_b\succeq0\) 在原坐标成立，但缩放、行权重或 FP32 舍入后不再成立；
- state、control、predicate row 的量纲差异过大，造成 primal/dual residual 失衡，adaptive \(\rho\) 反复迁移；
- MPC shift、SCP 重线性化、family 或 \(\rho\) 迁移后，旧的 \(z,y\) 仍按旧缩放解释；
- circle SCP 的 anchor 恰好位于圆心附近，signed-distance gradient 接近零，产生无意义法向量；
- mixed-difficulty panel 中一个 lane 的非有限值污染 batch reduction；
- 把 `MAX_ITER`、线性化失败或未验证的 ADMM infeasibility heuristic 错当作 `INFEASIBLE`，进而错误剪枝。

#### 6.1.2 必须按以下顺序建立数值路径

1. **先统一物理量级。** 场景输入先固定米、秒、弧度等单位，并给 state/control/cost 合理的 nominal scale；不能期望 Ruiz 自动修复任意病态建模。
2. **每个 factor family 只做一次 dynamics-aware modified Ruiz。** 缩放应同时考虑 \(Q,R,M,A,B,C,D\) 和目标尺度，而不是只缩 inequality rows。当前生产路径已有 residual normalization、有限幅 adaptive \(\rho\) 和小正则；`D:\Glen\arch\primal_dual_ilqr\primal_dual_ilqr\admm_tvlqr copy.py` 中还有较完整的 modified Ruiz 参考实现，移植时必须补单元测试，不能直接假定其已在当前 STL 求解路径生效。
3. **在缩放坐标中构造并验证 envelope。** 正确顺序是 `family scaling -> scaled rows -> envelope -> factorization`。若先在原坐标构造 \(E\) 再独立缩放每个 node，PSD domination 和 numerical-factor sharing 都可能失效。
4. **缩放签名属于 factor key。** 同一 family 的所有 lane 必须共享 \(S_x,S_u\)、row scaling convention 和 objective scale。逐 node Ruiz 虽可能更均衡，却会让 \(H+\rho E\) 再次随 node 变化，因此不属于 MAPS 的共享因子路径。
5. **显式对称化和 PSD margin。** 构造后执行 \(E\leftarrow(E+E^\top)/2\)，对代表性或全部 family members 检查
   
   \[
   \lambda_{\min}(E-G_b^\top WG_b)\ge-\epsilon_{\rm psd}.
   \]
   
   MVP 使用 FP64 eigensolver 检查；若最小特征值只因舍入略为负，可加统一的 \(\delta_E I\)。明显违反时返回 `INVALID_ENVELOPE`，不得静默增加很大 jitter 后继续。
6. **代价与 Schur 正定化。** 对 \(Q,R,M\) 和 PAS 中间矩阵先对称化；对 control Schur 采用 Cholesky，并允许有上限的 jitter escalation，例如相对谱尺度 \(10^{-10},10^{-9},\ldots,10^{-6}\)。仍失败则该 lane/family 为 `UNKNOWN_NUMERICAL`，不能产生 pruning cut。
7. **有限 \(\rho\) ladder，而非每 lane 连续调参。** 保留 4--6 个预因子化 bucket；只在固定 quantum 边界依据 normalized primal/dual residual 迁移到相邻 bucket，并按 scaled-dual 约定重缩放 \(y\)。MAPS 的 dual/stationarity residual 必须包含 \(\Pi_b(\xi^k-\xi^{k-1})\)，不能只复用普通 ADMM 的 \(\rho G_b^\top(w^k-w^{k-1})\)，否则 loose metric 会导致过早停止。限制迁移次数，防止 factor thrashing。首版可测试 \(\alpha\in[1.2,1.6]\) 的 over-relaxation，但必须作为 ablation，不把它和正确性绑定。
8. **warm start 必须随坐标变换。** MPC horizon shift、SCP anchor 更新、family 迁移和 \(\rho\) 迁移时，\(x,u,z,y\) 要经过明确的 scale/unscale、row remap 和 dual rescale；新增/删除 row 的 \(z\) 用当前 \(G\xi\) 投影初始化，\(y\) 置零，而不是复用错位 slot。
9. **panel 内做 lane-local finite check。** 每个 quantum 检查 objective、trajectory、residual 和 dual 是否有限；异常 lane 被隔离并标成 `UNKNOWN_NUMERICAL`，其他 lanes 继续。batch reduction 必须先 mask invalid lanes。
10. **最终在原始单位验证。** 收敛判据可以在缩放坐标计算以控制数值行为，但候选还必须 unscale 后检查原 dynamics、原 constraints、原 circle distance、inter-sample safety 和 STL semantics。

首个 MVP 只强制实现：family-level modified Ruiz、对称化与有界 jitter、PSD verifier、finite lane status、有限 \(\rho\) ladder、原坐标 validator。Anderson acceleration、mixed precision、iterative refinement、indefinite proximal metric 等只在基线稳定后做独立 ablation；不要在 MVP 同时引入多个难以归因的数值机制。

#### 6.1.3 状态机必须保守

首版求解状态最少包含：

- `QP_CONVERGED`：scaled 和 original-unit residual 都过阈值，但尚未代表原非线性问题可行；
- `VALIDATED_FEASIBLE`：通过原 dynamics/geometry/STL validator，可进入 incumbent；
- `MAX_ITER`：预算耗尽，只能重新排队或放弃当前候选；
- `UNKNOWN_NUMERICAL`：NaN、factor failure、SCP degeneracy 等；
- `INVALID_ENVELOPE`：family coverage 或 PSD domination 不成立；
- `MODEL_INVALID`：输入 shape、bound 或公式编译错误。

在没有独立可靠 infeasibility certificate 前，`MAX_ITER`、`UNKNOWN_NUMERICAL` 和 `INVALID_ENVELOPE` 都绝不能转成 `INFEASIBLE`。当前 `admm_tvlqr.py` 中的 infeasibility check 已因 affine offset 不完整而默认关闭；MAPS 路径应保持这一保守语义。

### 6.2 效率过慢：先优化总时间，而非只优化 QP/s

端到端时间应分解为

\[
t_{\rm total}=t_{\rm compile}+t_{\rm scale/env/factor}
+N_{\rm iter}t_{\rm panel\ iter}+t_{\rm compact}
+t_{\rm validate/refine}.
\]

MAPS 只有在“少建因子和 panel 复用”的节省大于 envelope 造成的迭代膨胀、family 切分和数据整理时才成立。不能只报告 factorization 数或 kernel QP/s。

#### 6.2.1 envelope/family 的正确折中

单个全局、地图无关 envelope 最容易共享，但通常最松；为每个 schedule 建专用 envelope 最紧，却退化为逐 QP factorization。主版本采用**当前 horizon batch 自动形成的少量通用 factor families**：

- family signature 只来自可重复的结构特征，例如 `linearization_id`、时间桶、同时激活约束数桶、障碍面法向 sector、row-scale bucket；
- 不允许人为为某张地图手调一个特殊 envelope 作为主结果；
- family 数设小上限，先从 2--4 个开始，并把 envelope build/factor time 计入总时间；
- 一个新 row 若不在 family coverage 内，必须迁移、重建或走 exact factor，不能继续使用不合法 envelope；
- scene-specific SDP envelope 只作为“可达到的紧度上限”ablation，不作为主方法成立所需条件。

最简单的在线选择准则是比较预测代价：

\[
\widehat t(F)=t_{\rm build/factor}(F)
+\sum_{b\in F}\widehat N_b(E_F)t_{\rm iter}(|F|).
\]

只有拆分后预测总时间下降才增加 family。MVP 不需要训练复杂模型；用上一批的迭代中位数、active-row 数和实际 cohort size 做滑动估计即可。

#### 6.2.2 首版最有价值的效率措施

1. **结构/RHS 彻底分离。** `MetricFactor` 只持有共享 \(A,B,H,E,\rho\) 和 PAS factors；node 只持有 active \(G_b\)、bounds、linear terms 和 iterates。
2. **缓存 control Schur Cholesky。** 当前 `get_k/get_K` 路径中重复的小矩阵 `solve` 应变成每 factor 一次 Cholesky、多 RHS 的 TRSM。
3. **只存 active rows。** 使用固定实验内的 `m_cap` 加 mask 即可；不要把全部地图 alternatives 放进 universal projection bank。超过 `m_cap` 的场景在实验生成时排除或拆 batch，不必先做复杂动态内存系统。
4. **先 `vmap` 证明算法，再写 panel PAS。** 单 QP semi-proximal equivalence 未通过前，不写自定义 kernel；通过后再把 `[time, dim, batch]` 的 affine pass 合并为 GEMM/TRSM，并把当前近 \(O(T\log T)\) 的完整 scan cache 改成 blocked compact PAS。
5. **固定 quantum 与 difficulty buckets。** 每 8 或 16 次迭代检查一次；按 residual ratio/历史迭代数粗分 easy/hard，完成 lane 只在 quantum 边界 compaction，避免每步同步。
6. **利用三类 warm start。** MPC 上一时刻 shift、同一 schedule 的上一次 SCP 解、相邻 witness/face schedule 的 trajectory/dual；所有 warm start 先投影到新 bounds。
7. **层级预算。** 全局或较宽 family 只做 8--16 次 screen；有希望的节点进入更紧 family 做 50--100 次；top-\(K\) 用 exact active Gram 高精度 polish，再进入完整 RSS/SLS。宽层的中间 objective 只用于排序，不声明可行。
8. **lazy obstacle rows。** 初始只加入 anchor trajectory 附近或已违反的障碍组；原 geometry validator 发现新违反项后加入并重解。这是约束生成，不是错误剪枝。
9. **小 cohort 不强行共享。** 若实际 family size 长期小于 8--16，或一次共享 factor 的预计节省小于迭代膨胀，应直接对 top candidates 使用 exact factor。这个退化路径本身简单，而且能防止 MAPS 为了维持叙事反而变慢。

实验必须分别报告 JIT/compile、scaling/envelope、factorization、steady-state iteration、compaction、validation/refinement 时间，以及真实 family-size histogram。预热后的 kernel 数字不能代替 MPC latency。

### 6.3 解质量：从“快筛”到“足够好的已验证轨迹”

#### 6.3.1 QP 层不以近似点冒充解

semi-proximal envelope 在收敛时不会改变 schedule QP 的最优解；但 screen 阶段通常未收敛。处理方式是：

- screen score 可结合 scaled residual、约束违反、预测 objective 和 STL margin，只用于资源排序；
- 只有同时通过 primal residual、dual/stationarity residual 和 original-unit constraint tolerance 的 lane 才标 `QP_CONVERGED`；
- top-\(K\) 必须切换到该 schedule 的 exact \(G_b^\top WG_b\) factor，沿用 warm start 做高精度 ADMM polishing；这一步去除 envelope iteration inflation，也是确认 MAPS 中间结果是否可信的最简单参照；
- final rank 使用 polish 后的原始 objective 和 robustness/safety margin，不使用 screen 阶段的近似 objective；
- 对每个测试分布报告 MAPS-polish 与 high-accuracy reference 的 objective gap、constraint violation 和错误排序率。

如果“宽 family screen + 紧 family solve + exact top-\(K\) polish”的总时间仍不优于直接 exact batch，那么共享 metric 的核心工程价值不成立，不应继续靠更多 heuristic 修补。

#### 6.3.2 逻辑搜索层保证 anytime，而非全局最优

完整 schedule 对应离散逻辑选择，因此不是把 binary variable 松弛成连续变量。质量来自 anytime 覆盖：

- 首批包含 MPC-shifted schedule、短 travel-time schedule、不同 corridor/obstacle-face 的 diversity seeds；
- 得到首个 valid incumbent 后，在 witness time 的 \(\tau\pm\{1,2\}\) 和相邻 obstacle faces 上做 local neighborhood batches；
- 保留一部分公平枚举预算，避免 beam score 永久饿死不相似 schedule；
- 报告 best validated objective versus wall-clock，而不是只报告最终一次运行值。

这给出“尽快有解并持续变好”的 MPC 语义，但不宣称 deadline 内全局最优。若论文需要 optimality gap，必须另接可靠 lower bound/reference solver；当前 ADMM 不应承担 BnB 剪枝下界。

#### 6.3.3 circle 与多次 SCP 的质量控制

圆形障碍物可以做，但属于 outer SCP/RSS 层，而不是一次 convex QP 就精确解决。对圆心 \(c\)、半径 \(r\) 和 anchor \(\bar p\)，外侧约束的局部线性化为

\[
n^\top(p-c)\ge r+m,
\qquad
n=\frac{\bar p-c}{\|\bar p-c\|},
\]

其中 \(m\) 是 safety/backoff margin。建议：

1. 使用 2--5 个不同 corridor/绕行侧 warm starts，而不是只从一条穿圆的直线开始；
2. 若 \(\|\bar p-c\|<\epsilon\)，用上一轮法向或由 corridor seed 给出的确定性法向；仍无合法法向则标 `UNKNOWN_SCP`；
3. 加 state/control trust region、slack penalty 和 merit line search，拒绝使原 nonlinear violation 恶化的 full step；
4. 每轮 SCP 重新生成 active rows、family membership 和 envelope；只有共享同一 anchor linearization 的 schedules 才能共享 numerical factor；
5. top-\(K\) 在完整 `optimizers.py::mpc` / `fast_sls.py` 中做 RSS refinement；
6. 最终用原始 circle signed distance 检查所有 knots，并对 segments 做解析最小距离或自适应细分；只在 knots 安全不等于连续轨迹安全；
7. SCP 不收敛只代表这条 initialization 失败，不能产生全局 no-good 或 infeasibility 结论。

#### 6.3.4 可接受质量的硬门槛

第一篇应至少同时检查：

- `false feasible = 0`：所有报告解都通过原坐标 dynamics、geometry 和 STL validator；
- exact-polish 后相对 high-accuracy QP 的 median objective gap 小于实验声明容差，例如 \(10^{-3}\) relative，p95 单独报告；
- fixed wall-clock 下 success rate 不低于最强 baseline，且 best validated objective 的分布有统计改善或不显著退化；
- circle/SCP 场景报告最小原始 clearance、SCP 轮数、trust-region rejection 和 initialization success rate；
- 对窄通道、近不可行和尺度失衡案例单独报告，不用简单场景均值掩盖失败尾部。

### 6.4 全局环境信息依赖与论文 taste

任何 tight envelope 都会对它所覆盖的 rows 有所了解；关键不是“是否 aware”，而是 awareness 的形式是否通用、自动、在线成本是否被计入：

- **可以接受的主版本**：从当前 MPC horizon 中已知/感知的 predicate rows 自动形成 family，规则与地图无关；动态障碍更新后重建受影响 family，并计入延迟；
- **较弱但可作 baseline**：一个全局 map-agnostic envelope，完全不看当前障碍布局，但可能太松；
- **不宜作为主贡献成立条件**：为每张固定地图离线手调 partition 或求一个 scene-specific SDP，再忽略预处理时间；
- **不合法**：新障碍 row 超出 coverage 仍沿用旧 envelope，或把未来未知信息提前放入在线求解器。

STL-MPC 常见 setting 本来就允许当前 horizon 内的静态地图、已知任务区域和预测障碍轨迹；使用这些当前可用信息不会自动降低论文 taste。真正会降低说服力的是方法只在一张场地图上经人工特化才快。主实验应包含未见地图、障碍数/位置变化和 moving-obstacle 更新，并展示自动 family 构造时间与泛化结果。

### 6.5 最小必要设计与失败后的决策

为保持实验代码简洁，首轮不实现 general parser、certificate learning、异步 scheduler、自定义 CUDA、mixed precision 或 scene-specific SDP。按以下顺序证伪：

1. 单 QP FP64：semi-proximal fixed point 是否与 exact-Gram ADMM/reference 一致；
2. 小 batch：解析/Gershgorin envelope 是否满足 PSD 且迭代膨胀可控；
3. family-level Ruiz：病态例是否稳定且仍共享 factor；
4. `vmap` batch：共享 factor 是否已有 wall-clock 优势；
5. circle 多次 SCP + top-\(K\) exact polish：是否得到足够好的原问题有效轨迹；
6. 只有前五项通过，才建设 panel PAS、quantum compaction 和完整 STL producer。

若第一种全局 envelope 太松，优先修正为**少量自动 tight families + 分层求解 + top-\(K\) exact polish**。若这一组合仍无法带来 end-to-end 提速，说明问题不是缺少更多调参，而是 shared-metric 假设在真实 STL batch 上不经济，应停止 MAPS 主线；不要把 scene-specific 特化、错误 infeasibility pruning 或大量工程托底包装成成功。

## 7. GPU 执行架构

### 7.1 数据分离

当前 `ADMMSolveFactors` 混合了结构和 instance RHS。应拆为：

- `MetricFactor`：`A,B,H,E,rho_id,P,K`、control Schur Cholesky、compact PAS tree；
- `NodePanel`：`q,r,c,G_active,lb,ub,z,y,xi_prev`；
- `FactorKey`：`A/B/H/E/rho/dtype/T/n/u` 的可靠 digest，不能用近似 hash 共享不同 linearization。

panel 采用 `[time, state/control, batch]`，使同一小矩阵乘多个 RHS：

- state/RHS：`[T+1,n,B]`；
- control：`[T,u,B]`；
- active rows：`[T+1,m_cap,n+u,B]` 或 compact indices + values；
- factor matrix：`[T,n,n]`，只存一份，不沿 batch 复制。

每次 ADMM iteration 融合执行：

1. active-row residual 与 proximal RHS；
2. shared-factor affine PAS；
3. cached control Schur Cholesky 的 multi-RHS TRSM；
4. panel closed-loop rollout；
5. clip、dual update 和 residual reduction。

### 7.2 Work-efficient blocked panel PAS

当前 ACP cache 在每个 scan level 对完整 horizon 计算后再 mask，工作和存储接近 \(O(T\log T)\)，而 batch RHS 仍是单向量形状。首版 GPU kernel 应：

- horizon 分块，块内串行 Riccati/affine elimination；
- 只对 block summaries 做 parallel scan；
- affine pass 对 `[n,B]` panel 使用 GEMM/TRSM；
- 缓存只保留 affine replay 需要的 maps；
- autotune block size，分别报告 compile time 和 steady-state time。

这保留 PAS 的并行 span，同时把工作压到 \(O(T)\)，避免仅靠 naive `vmap` 产生大量小 solve。

### 7.3 rho ladder 与分歧控制

不能在每个 lane 内任意 adaptive-rho 并重建因子。采用有限的 4--6 档 \(\rho\) ladder：

- 每个 `(linearization, envelope_family, rho_id)` 预计算一个 factor；
- 每 4/8/16 次固定 quantum 后检查 residual；
- lane 只能迁移到相邻 rho bucket，并正确缩放 scaled dual；
- 每个 lane 的迁移次数有限，随后冻结 \(\rho\) 和 metric；收敛论证从最后一次迁移后的固定 semi-proximal ADMM 开始；
- quantum 边界做 device compaction，完成或耗尽预算的 lane 被替换；
- host schedule producer、H2D packing、GPU solve、D2H status 双缓冲。

这使无效 lane work 上界约为一个 quantum，而不是所有 lane 被最难 QP 拖到 400/800 iterations。

## 8. Logic/search 层的角色

首篇不再使用固定宽度 bathed BnB。CPU 侧维护 event/witness domains，执行：

- STL window、dwell 和 precedence/STN propagation；
- certified travel-time lower bounds；
- target/corridor support filtering；
- shifted MPC witness、trajectory 和 dual warm start；
- latency-first beam/diverse dives，生成完整 schedules；
- 找到 incumbent 后的 \(\tau_i\pm\{1,2\}\) temporal large-neighborhood batches。

首个可行解之前用较小 page 减少等待；之后增大 page 追求 throughput 和 objective improvement。所有 residual、iteration count、local obstacle margin 只影响优先级和预算，不删除 frontier。

### 8.1 为什么 certificate learning 不作为首版必要条件

两份独立逻辑审查都认为 verified Farkas core、conditional minimum-duration cut 和 MPC shift reuse 有很强潜力。这一判断保留，但它涉及另一套高风险条件：

- GPU/ADMM ray 必须经过独立 FP64 或 exact-rational 验证；
- 从 leaf core 提升为 relative duration cut 需要 time invariance、holdability 和 reachable-set monotonicity；
- nonlinear SQP failure 不能提升；
- 近邻已有 SMC、STL Benders 和 conflict-driven planning。

因此先用 MAPS-RSS 证明“同批相关 QP 能显著更快”。若通过，再加入 certificate sidecar，并把它作为 end-to-end solve-count reduction，而不是掩盖数值内核没有胜出的补丁。

## 9. 与完整 RSS/SLS 的关系

本方案不是换掉 RSS：

- SQP outer loop 保留；
- affine dynamics 与 adjacent-time LQR 保留；
- PAS/Riccati factorization 保留；
- SLS controller/reachable-set tightening 保留；
- 只修改 schedule-varying inequality block 在 ADMM primal step 中形成 metric 的方式，并增加真正的 multi-RHS batch path。

第一篇应区分两个层次：

1. **Exact theory benchmark**：LTI/LTV、convex polyhedral predicates。这里可完整验证 envelope、semi-proximal ADMM convergence 和 numerical equivalence。
2. **Nonlinear robust RSS application**：一批 scout schedules 在共享 anchor linearization 内运行 MAPS-RSS；top-\(K\) survivors 进入完整 per-candidate RSS SQP/SLS refinement。最终轨迹必须通过原 nonlinear dynamics、SLS backoff、obstacle geometry 和 STL validator。

非线性候选一旦产生不同 \(A,B,H\)，不得继续声称共享 numerical factor；应重分 cohort 或单独 refine。首篇实验必须报告 factor-family size histogram，不能只报告理论 batch size。

SLS 内部的 `get_controller/get_betas` 依赖 active \(C,D\)。实现时可用每 stage 的 `m_cap` slots，未使用 slots 的 rows 为零；这样 robust tightening 数值仍可 per lane 计算，但不会把所有 alternatives 的 Gram 放回 nominal ADMM Hessian。若 full-SLS batching成为主瓶颈，应作为第二个 kernel 工作包，不与 MAPS-RSS 的首个 go/no-go 混在一起。

## 10. 实现图

可直接按步骤编码的最小工程说明见 [maps_rss_implementation_guide.md](maps_rss_implementation_guide.md)。该指南有意把首轮限制为一个核心模块、一个实验脚本和一个测试文件。

### Milestone 1：算法证伪 MVP（约两周）

1. 在 `primal_dual_ilqr/admm_tvlqr.py` 只增加由显式 \(E_{xx},E_{uu},E_{xu}\) 构造 factor 的低层入口。
2. 新建单一 `primal_dual_ilqr/maps_rss.py`：semi-proximal step、analytic/Gershgorin envelope、PSD verifier、family-level Ruiz、简单 `vmap` batch 和 exact polish。
3. 新建 `tests/test_maps_rss.py`，先通过 dense primal-step、fixed-point equivalence、PSD coverage 和 scaling round-trip；不先做完整 GPU scheduler。
4. 新建 `experiments/maps_rss_mvp.py`，直接预生成 double-integrator 的 witness/face/circle schedules，避免 general compiler 干扰数值证伪。
5. 比较 high-accuracy reference、per-node exact-Gram、global envelope、automatic family envelope 和 family + exact top-\(K\) polish。

### Milestone 2：真正的 multi-RHS RSS kernel

1. 将 `ADMMSolveFactors` 拆成 `MetricFactor` 与 `NodePanel`。
2. 缓存 `get_k` 所用 control Schur factor，不在每次 iteration 重复 `solve`。
3. 新建 `primal_dual_ilqr/panel_pas.py`：blocked compact PAS、panel affine pass、panel rollout。
4. 在 `stl/rss_adapter.py` 增加真实 `solve_batch`，并用固定容量 page 替换变长 tuple batch。
5. 增加 rho ladder、quantum compaction 和 resume token。

### Milestone 3：end-to-end STL-MPC

1. 把 `stl/search.py` 的最宽 witness 区间二分改为 event-domain scheduler；保留公平 frontier。
2. 扩展 `stl/formula.py`：restricted until、target alternatives、partial order。
3. 扩展 `stl/geometry.py`：多 box/polytope、moving bounds、adaptive segment subdivision。
4. 强化 `stl/validation.py`：原 dynamics、bounds、sampled STL、dwell/order、原 obstacle/inter-sample safety。
5. top-\(K\) 接入完整 `optimizers.py::mpc` / `fast_sls.py` refine。

### 必要日志

每个 run 必须记录：factor signature、envelope family、实际 cohort size、active-row count、factor build/cache hit、ADMM iterations、rho migrations、invalid lane-iterations、QP residual、validator rejection reason、time-to-first-valid、objective-versus-time。

## 11. 实验计划

### 11.1 决定生死的算法实验

扫描：

- \(T=32,64,128,256,512\)；
- \(n=4,8,16,32\)，\(u=2,4,8\)；
- batch \(B=1,4,16,64,256,1024\)；
- universal/active row ratio 和 logic-group alternative count；
- well-scaled、ill-scaled、nearly infeasible、mixed difficulty。

比较：

1. per-schedule exact-Gram RSS ADMM；
2. current universal-row RSS ADMM；
3. spectral-envelope MAPS；
4. automatic-family analytic/Gershgorin-envelope MAPS；scene-specific SDP 只作可选 tightness upper bound。

报告 solution/objective agreement、min eigenvalue of \(E-G_b^\top WG_b\)、iteration distribution、factor time、node-iteration throughput、QP/s、DRAM traffic、occupancy、p50/p95/p99。

### 11.2 GPU kernel ablation

比较：

- serial Riccati；
- current cached PAS；
- naive `vmap`；
- blocked PAS；
- panel PAS + cached Schur TRSM；
- no compaction / active mask / quantum compaction；
- global adaptive rho / finite rho ladder。

### 11.3 STL 场景族

至少参数化：

1. independent eventualities；
2. target alternatives + dwell；
3. ordered/partial-order visits；
4. restricted until；
5. 多 box/polytope narrow passage；
6. moving obstacles；
7. 多任务、多障碍组合；
8. 50--200 步 receding-horizon closed loop。

逻辑 baselines：Gurobi/CPLEX 的 standard 与 fewer-binary MIP、Logic Network Flow（适用时）、现有 universal-row MORSE、CTW/no-good-only schedule search、smooth STL optimizer。GPU QP baselines：原 RSS、naive batch、可复现时的 WarpMPC/TurboMPC/cuOSQP/ReLU-QP。

核心指标：time-to-first **validated** feasible、fixed-budget success rate、best objective versus time、theory QP/s、factorizations、actual cohort size、GPU utilization、p95 MPC latency、deadline miss、original STL/safety margin。

## 12. Go/no-go 门槛

### 必须同时满足

1. **精确性**：MAPS 与 high-accuracy active-row QP 在声明 tolerance 内一致；随机小例 false-feasible/false-prune 均为 0。
2. **envelope 不过松**：group envelope 的 median iterations 不超过 per-node exact-Gram 的约 2.5 倍，且 p95 不出现系统性 stagnation。
3. **GPU crossover**：在真实相关 QP、实际 cohort \(B\ge32\) 时，panel MAPS 相对 serial RSS 至少 4x，相对 naive batched active-row solver 至少 2x。
4. **真实 cohort**：end-to-end 搜索中同一 factor family 的 median cohort 至少 16，目标为 32 以上；非线性 factor fragmentation 必须如实计入。
5. **端到端价值**：至少三类困难 STL 场景的 median time-to-first-valid 相对最强共同 compiler baseline 至少 2x，且 fixed-budget success 不下降。
6. **数值稳定**：ill-scaled、near-degenerate circle normal 和 mixed-difficulty batch 不出现跨 lane 污染；所有异常保守返回 `UNKNOWN_*`，family-level scaling 后 PSD coverage 仍成立。
7. **解质量**：top-\(K\) exact polish 后的 objective/constraint residual 与 high-accuracy reference 一致；最终报告轨迹全部通过原坐标 nonlinear geometry、inter-sample 和 STL validator。

### 任一出现即停止主线

- group envelope median iteration inflation 超过 3x；
- active-row gather/projection 比 factor/PAS 更贵；
- 实际 cohort 长期小于 16；
- panel kernel 只在 \(B>256\) 才赢，但在线 STL frontier 无法提供该 batch；
- nonlinear factor fragmentation 在一轮 SQP 后摧毁共享；
- WarpMPC 或其他近邻方法已覆盖“不同数值约束矩阵通过 proximal compensation 共享 factor”的同构机制；
- end-to-end 只有 QP/s 提升，却没有 time-to-first-valid 提升；
- 必须依赖逐地图手调 envelope 才能收敛，自动 families 在未见地图上失效；
- exact top-\(K\) polish 抵消全部提速，或 fixed-budget valid rate/objective 明显劣于 baseline。

若门槛失败，不应继续把工程调度包装成 GPU solver 论文。那时可以独立转向 CTW/SMC 的 certified conflict 论文，但这应被视为新项目，而不是给 MAPS-RSS 补叙事。

## 13. 最精确的论文定位

暂定标题：

> **MAPS-RSS: Shared-Metric Panel ADMM for GPU-Accelerated STL Model Predictive Control**

三项主贡献应收紧为：

1. **Automatic disjunctive Gram families**：利用 STL 互斥 predicate groups 和通用结构 signature，在线构造少量、远紧于 union-Gram 的共同 metrics；
2. **Exact shared-metric semi-proximal RSS**：在不改变各 schedule QP 解的前提下，使不同 active constraint operators 共用一个 numerical PAS factor；
3. **Work-efficient multi-RHS panel PAS**：共享 matrix、不复制 factor、固定 quantum compaction 的 GPU execution。

不要 claim：first GPU MPC、first GPU STL、first semi-proximal ADMM、first batched GPU QP、first STL witness scheduling、first GPU BnB。论文的新颖性必须表述为一个待继续审计和实验证实的组合机制：

> **据目前检索，尚未发现已有工作利用 STL disjunctive-group Gram envelopes，通过精确 semi-proximal compensation，使 active constraint matrices 不同的一批 structured MPC QPs 共用同一 numerical Riccati/PAS factor，并以 multi-RHS panel kernel 执行。**

[Logic Network Flow](https://arxiv.org/abs/2409.19168) 已占据 tighter STL MIP relaxation；[STL Benders](https://arxiv.org/abs/2508.13407) 已占据 schedule/master 与 continuous subproblem decomposition；[STLCG++](https://arxiv.org/abs/2501.04194) 及 2025--26 exact-smooth work 已占据 parallel differentiable robustness。MAPS-RSS 的论文必须围绕 numerical-factor invariance，而不能把这些已知方向重新命名。

## 14. 最终判断

**GATED GO。** 本次不沿用“单一全局 envelope 应该足够紧”的隐含假设。最值得实现的版本已经收紧为：**family-common Ruiz scaling -> 自动少量 tight factor families -> shared-metric screen/solve -> exact top-\(K\) polish -> 原问题 validator**。它不是直接 GO 到完整 solver，而只是 GO 到 Milestone 1 的两周证伪实验。

这个版本保留最可能形成 GPU solver 论文的核心——不同 active numerical operators 共用实际 PAS factor——同时把最终解质量交给 exact active-Gram polishing 和完整 RSS/SLS，而不是要求宽 envelope 的固定预算中间点同时承担“快”和“最终可信”两个互相冲突的角色。certificate-driven search 仍可作为数值内核通过后的第二阶段，但不用于挽救失败的共享 metric。

最重要的下一步不是继续扩展 STL operators，也不是先写异步 scheduler，而是回答一个可被快速证伪的问题：

\[
\boxed{
\text{group envelope 节省的 factorization、memory 和 panel work}
>
\text{iteration inflation + family build/compaction + exact polish overhead}
}
\]

若答案为是，剩余工作主要是内核工程、调度和 end-to-end 验证；若答案为否，这条 GPU solver 主张就不成立。

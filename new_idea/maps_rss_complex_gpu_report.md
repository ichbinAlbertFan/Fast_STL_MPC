# MAPS-RSS 复杂 STL GPU 实验报告

日期：2026-07-21

分支：`feature/maps-rss-mvp`

实验源码 revision：`746d1bed322febb4e702165152faf5b7ec9621de`

结论：**GATED HOLD / research prototype**

## 1. 执行结论

本轮已经把原先的简单 reach-avoid MVP 扩展为可执行、可复验的 bounded
event-graph STL 控制原型，并完成四类复杂场景的 GPU 实验。最重要的结果是：

- 12/12 个 `family+polish` quality run 和 120/120 个 warm measured repeat
  都返回至少一条独立认证轨迹；
- 相对同一 64-candidate pool 的高精度 OSQP reference，主方法最坏 absolute
  relative tracking-cost gap 为 `1.18e-5`；
- post-warmup、prebuilt-Scene 的当前配置工作流完成时间比串行方法快
  `1.66x--3.58x`；
- 但首条严格认证轨迹反而慢 `3.28x--7.26x`。

因此，当前数据支持“固定候选池上的 warm batch amortization”，但拒绝“低延迟
online STL control 已经加速”的核心主张。它也不支持 cold-start、从原始 STL
spec 到控制轨迹的 full-planner latency、全局最优或一般 STL 搜索完备性。

## 2. 实现和支持边界

新增的 `primal_dual_ilqr/stl_event_graph.py` 支持 sampled-time
positive-normal-form 的有限 event graph：

- bounded eventually event、固定 dwell 和有限 target alternatives；
- ordered 或 partially ordered event conjunction、precedence DAG 和 merge；
- sampled-time global convex safety；
- atomic guard-to-event strong-until；
- 静态 box 和 horizon 内已知的 moving axis-aligned boxes。

moving-box center 在相邻 knots 间按 piecewise-linear prediction 解释。障碍
corridor 对每个 integration segment 选择一个共同分离 face，并在两个端点施加
同一 halfspace；face 切换 knot 同时满足旧 face 和新 face。对 exact ZOH planar
double integrator 再加入 `a_max * dt^2 / 8` tightening，以覆盖段内二次位置相对
端点线性插值的最大偏移。最终结果还会通过独立的解析 quadratic-trajectory
versus moving-AABB continuous validator。模型或 control-bound contract
不匹配时 compiler fail closed。

候选生成器是有界 heuristic/best-first producer，而不是完整 assignment-space
搜索。当前不支持：

- general subformula OR、exactly-once 和一般 trigger-response；
- arbitrary nested 或 unbounded STL、任意 negation；
- 未知未来 obstacle prediction；
- 完整 event-assignment/obstacle-face enumeration；
- 全局 infeasibility certificate 或 global optimum。

只有显式标为 `VALIDATED_FEASIBLE` 且再次通过 original-unit QP、STL evaluator
和 continuous-safety validator 的 lane 才能成为 incumbent、写入结果或绘图。
`QP_CONVERGED` 本身不表示 STL 可行。

## 3. 复杂场景

| scene | logic/control content | exact event-assignment space | generated pool |
|---|---|---:|---:|
| `warehouse_dag` | 4 events, target OR, dwell, merge precedence DAG, 3 racks | 357,504 | 64 |
| `moving_until` | atomic strong-until, target OR, dwell, 2 moving obstacles | 616 | 64 |
| `multi_task_merge` | 3 independent obligations before finish, dwell, 3 obstacles | 503,808 | 64 |
| `weaving_patrol` | 5 ordered events, forced weave, strong-until, target OR, dwell, 3 obstacles | 35,014 | 64 |

`weaving_patrol` 强制轨迹上下交替访问五个 region 并穿过三个 corridor，使
event witness、dynamics、face switching 和 inter-sample safety 同时生效。四个
代表性结果图均明确标出 path、obstacle、safety boundary、target、agent start、
planned end、tracking objective、robustness、continuous clearance 和规划时间：

- [weaving_patrol trajectory](../example_outputs/maps_rss_complex/v3/trajectories/weaving_patrol_seed7_trajectories.png)
- [warehouse_dag trajectory](../example_outputs/maps_rss_complex/v3/trajectories/warehouse_dag_seed7_trajectories.png)
- [moving_until trajectory](../example_outputs/maps_rss_complex/v3/trajectories/moving_until_seed7_trajectories.png)
- [multi_task_merge trajectory](../example_outputs/maps_rss_complex/v3/trajectories/multi_task_merge_seed7_trajectories.png)

## 4. 方法和比较合同

- `family+polish`：自动形成 factor family，shared-family GPU screen 全部
  64 个候选，在 original units 中排序，再对 top-K 做 exact-Gram active-ADMM
  polish 和逐候选严格验证；达到 `min_valid` 后停止 polish。
- `serial-active-gram`：对相同 hashed pool 的全部 64 个候选逐节点执行
  exact-Gram active-ADMM 和严格验证。它是共同 compiler 下的内部串行基线，
  不是全局 exact STL solver。
- `osqp-pool-reference`：CPU OSQP 高精度求解相同 pool 的全部 64 个 QP，
  再按 objective 顺序验证，用于 pool 内 objective-quality reference。OSQP
  的 solved/primal-infeasible/unresolved 是 solver-reported classification，
  不是本项目独立证明的 infeasibility certificate。

OSQP reference 必须先处理整个 pool，不能被称为 online first-valid baseline。
另外，family 和 serial 的完成工作合同不同：serial polish/validate 全部
`B=64`，family screen 全部 B，但只 polish top-K 并可在 16 个 valid 后停止。
因此两者 total-wall ratio 只能称“当前配置工作流完成时间”，不能称
equal-work full-pool throughput。

## 5. 实验协议与 provenance

硬件和软件：

- NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB, driver 591.44；
- JAX 0.7.2, NumPy 2.4.1, SciPy 1.16.3, OSQP 1.0.4；
- JAX FP64 enabled；OSQP reference 在 CPU 上运行。

所有正式数据来自 clean source tree，revision 为
`746d1bed322febb4e702165152faf5b7ec9621de`。CSV 记录 schema、完整 solver
和 runtime config、source revision/dirty flag、backend、device、JAX version、
candidate-pool SHA-256 和 objective offset。analyzer 会拒绝 dirty source、
revision/config 不一致或同一 `(scene, seed)` 未配对的 pool。

固定 quality 配置：

- `T=48`, `B=64`, seeds `7, 8, 9`；
- one family，64 screen iterations；
- top-K 32，最多 800 polish iterations，目标 16 个 certified candidates；
- original validation tolerance `2e-4`；
- STL/obstacle compilation certification margin `2e-3`；
- OSQP `eps_abs=eps_rel=1e-7`，最多 100,000 iterations，polishing enabled。

quality suite 将每个 `(scene, seed, method)` 放在独立进程，共 36 个 run。
warm suite 将每个 `(scene, seed, method)` 放在独立进程，每个进程先完整执行
1 次不计时 warmup，再记录同一 runtime 中的 5 次 repeat，共 24 个 cohort、
120 个 measured repeat。

warm 的 `wall_ms` 从 method invocation 开始，直到 incumbent selection、
独立 validation 和完整 result pytree device completion。它包含 family
formation、host scaling/packing、GPU solver、device transfer、ranking 和
validation；`first_valid_ms` 是首次 validation 成功时的直接 wall-clock
打点，不是 phase sum。

该口径明确是 **post-warmup fixed-shape, prebuilt-Scene method latency**。
它不包含 `make_complex_scene`、STL assignment production、schedule/QP
compilation、pool hashing 或 cold JIT，也不是 trajectory warm-start。

## 6. Pool 内正确性和质量

下表仅报告主方法跨 3 seeds 的严格结果。objective gap 使用带 reference offset
的 tracking objective，并取相对 OSQP pool reference 的 absolute relative gap。

| scene | successful runs | certified/attempted | max abs. relative tracking gap | min STL robustness | min continuous clearance |
|---|---:|---:|---:|---:|---:|
| `moving_until` | 3/3 | 48/56 | 7.87e-6 | 1.9424e-3 | 0.022918 |
| `multi_task_merge` | 3/3 | 48/67 | 9.33e-6 | 1.9994e-3 | 0.128755 |
| `warehouse_dag` | 3/3 | 48/63 | 5.21e-6 | 2.0002e-3 | 0.146657 |
| `weaving_patrol` | 3/3 | 21/96 | 1.18e-5 | 1.9077e-3 | 0.026838 |

36/36 个 quality run 均找到严格认证轨迹，且
`validation_audit_failures=0`。12 个 OSQP pool 均得到 64/64
solver classifications。每个 `(scene, seed)` 的三种方法使用完全相同的
candidate-pool hash。

`weaving_patrol` 是当前明显的数值瓶颈：每个 seed 只认证 7/32 个 polish
候选，没有达到 `min_valid=16`；其余 lane 多数到达 `MAX_ITER`。最终
incumbent 仍严格可行，但这个现象不能被成功率掩盖。

Quality artifacts：

- [quality comparison](../example_outputs/maps_rss_complex/v3/comparison.png)
- [quality aggregate CSV](../example_outputs/maps_rss_complex/v3/aggregate.csv)
- [quality per-run CSV](../example_outputs/maps_rss_complex/v3/combined.csv)

## 7. Warm 方法时间

下表将 3 个 seed cohort 的 15 个 repeat 汇总；median 和 P95 使用 observed
order statistic（`method='higher'`）。同一 cohort 内的 5 次 repeat 共享进程
cache，不能当作 5 个独立统计样本。

| scene | family wall median / P95 ms | serial wall median / P95 ms | configured-workflow speedup | family first certified ms | serial first certified ms | family first-valid slowdown |
|---|---:|---:|---:|---:|---:|---:|
| `moving_until` | 3,910.0 / 4,255.2 | 12,408.0 / 12,867.1 | 3.17x | 599.2 | 164.4 | 3.65x |
| `multi_task_merge` | 5,453.5 / 6,005.9 | 15,943.2 / 16,300.5 | 2.92x | 615.7 | 187.6 | 3.28x |
| `warehouse_dag` | 4,829.2 / 4,938.0 | 17,277.1 / 18,238.5 | 3.58x | 625.6 | 183.7 | 3.41x |
| `weaving_patrol` | 9,445.1 / 9,781.8 | 15,661.2 / 16,046.7 | 1.66x | 1,225.9 | 168.8 | 7.26x |

120/120 个 repeat 都返回至少一个 certified incumbent。family 与 serial 的
median tracking objective absolute relative difference 在四个场景中均不超过
`1.48e-5`；独立的 OSQP quality suite 提供了更强的 pool-reference 质量检查。

总 wall time 表明当前配置可摊销 shared-family batch work，但 first-valid 是
更接近 online control 的停止事件，而它在 4/4 场景失败。当前 pipeline 必须先
完整 screen/rank 再 polish，这与观察到的延迟相符；在完成专门 profiling 前，
不能把它写成已经证实的唯一因果解释。

Warm artifacts：

- [warm comparison](../example_outputs/maps_rss_complex/warm_v1/comparison.png)
- [warm aggregate CSV](../example_outputs/maps_rss_complex/warm_v1/aggregate.csv)
- [warm per-repeat CSV](../example_outputs/maps_rss_complex/warm_v1/combined.csv)

## 8. 未采用的 cold/phase 数据

`v3` 的 isolated quality runs 同时保留了 phase-sum proxy 和进程内观测时间，
但后半段实验出现 GPU laptop 功耗状态变化，同配置 wall time 漂移超过一个
数量级。这些原始字段被保留用于诊断，不作为本文性能结论。

`precompiled_first_valid_ms` 和 `precompiled_pipeline_ms` 是阶段和，不是单个
enclosing stopwatch；`cold_start_estimate_ms` 是加法估计，不是实测 cold
request latency。当前报告不再引用旧的 `9x--15x` phase-sum speedup，也不对
cold-start 做 PASS 声明。

## 9. Gate 判断

| gate | status | evidence |
|---|---|---|
| original-unit/STL/continuous validation | **PASS** | 36/36 quality runs 和 120/120 warm repeats 成功；audit failures 为 0 |
| objective quality within generated pool | **PASS** | family worst absolute relative tracking gap 1.18e-5 < 1e-3 |
| configured warm workflow completion | **PASS as batch signal** | family total wall 快 1.66x--3.58x；不是 equal-work throughput |
| median time to first certified result | **FAIL** | family 在四个场景慢 3.28x--7.26x |
| cold/full-planner end-to-end latency | **NOT ESTABLISHED** | warm protocol 排除 Scene/compiler/JIT；quality timing 不稳定 |
| panel PAS/device compaction | **NOT ESTABLISHED** | 当前仍是 JAX `vmap`，没有 custom panel PAS 或 compaction baseline |
| search completeness/global optimality | **FAIL by design** | 64-candidate bounded heuristic producer |
| paper-grade statistics/generalization | **NOT ESTABLISHED** | 仅 3 个独立 seed cohort，固定设备和固定 shape |

综合决定仍为 **GATED HOLD / NO-GO for the low-latency paper claim**。当前实现
已经证明复杂 bounded STL 场景可以经过候选生成、结构化 QP 求解和连续安全
认证得到高质量轨迹，但还没有证明适用于 online control 的首解加速。

## 10. 下一阶段

1. 把候选生成、row compilation、screen 和 polish 改为 streaming pages；首个
   小 page 一旦出现可行 lane 就立即严格验证并 emit。
2. 增加“相同停止条件”和“相同 polish/validation 工作量”的 benchmark contract，
   将 online first-valid 与 offline batch throughput 分开。
3. 针对 `weaving_patrol` 的 `MAX_ITER` lanes 做 residual/rejection profiling，
   再决定 adaptive rho、scaling 或 polish budget 的修改。
4. 单独测量 cold request、STL compiler、candidate producer 和 persistent JIT
   cache，形成从 spec 到 certified control 的 enclosing stopwatch。
5. 增加随机地图、near-infeasible cases、障碍数量和 horizon sweep，使用至少
   20 个独立 seed/process，并报告按 seed 分层的置信区间。
6. 增加等语义的 MIP/MIQP、近期 GPU MPC/convex-batch baseline，并记录 GPU
   clocks、power、utilization 和并发负载。

下一里程碑必须让 first-certified latency 至少不劣于串行基线；否则论文主线应
改为离线批处理或多候选摊销，而不是实时 STL control。

## 11. 复现

单个 quality run：

```bash
conda run -n bnb python experiments/maps_rss_complex.py \
  --scene weaving_patrol --seeds 7 --method family+polish \
  --T 48 --batch-size 64 --max-families 1 \
  --screen-iterations 64 --top-k 32 --min-valid-polish 16 \
  --polish-iterations 800 \
  --output-csv /tmp/family_weaving_seed7.csv \
  --plot-dir /tmp/maps_rss_complex
```

将 `--method` 分别设为 `family+polish`、`serial-active-gram` 和
`osqp-pool-reference`，并让每个 scene/seed 单独启动进程。合并：

```bash
conda run -n bnb python experiments/analyze_maps_rss_complex.py \
  example_outputs/maps_rss_complex/v3/isolated \
  --combined-csv example_outputs/maps_rss_complex/v3/combined.csv \
  --aggregate-csv example_outputs/maps_rss_complex/v3/aggregate.csv \
  --plot example_outputs/maps_rss_complex/v3/comparison.png
```

单个 warm cohort：

```bash
conda run -n bnb python experiments/run_maps_rss_warm.py \
  --scene weaving_patrol --seed 7 --method family+polish \
  --T 48 --batch-size 64 --screen-iterations 64 \
  --top-k 32 --min-valid 16 --polish-iterations 800 \
  --warmups 1 --repeats 5 \
  --output-csv /tmp/family_weaving_seed7_warm.csv
```

将两个方法、四个 scene 和三个 seed 分别放入独立进程后合并：

```bash
conda run -n bnb python experiments/analyze_maps_rss_warm.py \
  example_outputs/maps_rss_complex/warm_v1/isolated \
  --combined-csv example_outputs/maps_rss_complex/warm_v1/combined.csv \
  --aggregate-csv example_outputs/maps_rss_complex/warm_v1/aggregate.csv \
  --plot example_outputs/maps_rss_complex/warm_v1/comparison.png
```

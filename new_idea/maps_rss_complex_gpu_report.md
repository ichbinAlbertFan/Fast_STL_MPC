# MAPS-RSS 复杂 STL GPU 实验报告

日期：2026-07-21

分支：`feature/maps-rss-mvp`

实验源码 revision：`0e79311614107acab407b000bb6a3bd3ef7de46c`

结论：**GATED HOLD for online latency / PASS as batch-amortization prototype**

## 1. 当前结论

本轮把 reach-avoid MVP 扩展成了 bounded event-graph STL 控制研究原型，并在
四个复杂场景上完成了 provenance-checked GPU 实验。新配置使用 16 次全池
screen、按原始 original-unit score 精修 top-4，并以 4 个数值认证解作为
polish early-stop target。run success 只要求至少 1 个认证解。

结果如下：

- quality suite 的 36/36 个隔离 run 和 warm suite 的 120/120 个 measured
  repeat 都返回了至少一条认证轨迹；
- 相对相同 64-candidate pool 的高精度 OSQP reference，family 方法最坏
  absolute relative tracking-cost numerical difference 为 `1.75e-5`；
- post-warmup、prebuilt-Scene 的 configured workflow 总时间比内部串行方法快
  `9.97x--12.95x`；
- 但首条认证轨迹仍慢 `3.07x--3.55x`。

因此当前证据支持“固定候选池上的 GPU batch amortization 和高质量认证解”，
不支持“低延迟 online STL control 已经加速”。下一步必须实现 fixed-page
streaming 和 equal-stop early return，而不是继续增加 screen/polish 预算。

## 2. 实现边界

`primal_dual_ilqr/stl_event_graph.py` 支持 sampled-time、positive-normal-form 的
有限 event graph：

- bounded eventually、固定 dwell、有限 target alternatives；
- ordered 或 partially ordered event conjunction、precedence DAG 和 merge；
- sampled-knot global convex safety；
- atomic guard-to-event strong-until；
- 静态 AABB 和 horizon 内已知的 moving AABB prediction。

障碍 corridor 对每个 integration segment 选择共同分离 face，并在两个端点施加
同一 halfspace。face 切换 knot 同时满足旧、新 face。对 exact ZOH planar
double integrator 加入 `a_max * dt^2 / 8` tightening，并使用解析 quadratic
trajectory versus piecewise-linear moving AABB validator 检查段间安全。模型或
control-bound contract 不匹配时 compiler fail closed。

当前不支持 general subformula OR、一般 trigger-response、arbitrary nested 或
unbounded STL、任意 negation、未知未来 obstacle prediction、全局 infeasibility
certificate 或 global optimum。候选生成是有界 best-first heuristic，不穷举完整
event assignment 或 obstacle-face 空间。

## 3. 认证含义

只有标为 `VALIDATED_FEASIBLE` 的 lane 才能成为 incumbent 或进入图表。它必须
通过：

1. tolerance `2e-4` 下的 original-unit QP primal-feasibility 检查；
2. sampled-knot event-graph STL evaluator；
3. exact ZOH double integrator 与已知 moving AABB 合同下的连续安全检查。

这不是 KKT/最优性证书，也不是一般非线性系统的连续时间 STL 证明。
`validation_audit_failures=0` 表示报告阶段重新调用同一 validator 没有发现不一致，
不能称为独立 correctness oracle。

## 4. 场景

| scene | logic/control content | exact event-assignment space | generated pool |
|---|---|---:|---:|
| `warehouse_dag` | 4 events, target OR, dwell, merge precedence DAG, 3 racks | 357,504 | 64 |
| `moving_until` | atomic strong-until, target OR, dwell, 2 moving obstacles | 616 | 64 |
| `multi_task_merge` | 3 independent obligations before finish, dwell, 3 obstacles | 503,808 | 64 |
| `weaving_patrol` | 5 ordered events, forced weave, strong-until, target OR, dwell, 3 obstacles | 35,014 | 64 |

代表性轨迹图：

- [warehouse DAG](../example_outputs/maps_rss_complex/final_v4_quality/quality/trajectories/warehouse_dag_seed7_trajectories.png)
- [moving strong-until](../example_outputs/maps_rss_complex/final_v4_quality/quality/trajectories/moving_until_seed7_trajectories.png)
- [multi-task merge](../example_outputs/maps_rss_complex/final_v4_quality/quality/trajectories/multi_task_merge_seed7_trajectories.png)
- [five-event weaving patrol](../example_outputs/maps_rss_complex/final_v4_quality/quality/trajectories/weaving_patrol_seed7_trajectories.png)

图中包含 path、obstacle、safety boundary、target region/center、agent start、
planned end、tracking objective、STL robustness、continuous clearance 和规划时间。

## 5. 比较合同

- `family+polish`：对 64 个候选做 one-family GPU screen，在 original units 中按
  score 稳定排序，再精修 top-4，并逐候选数值验证。
- `serial-active-gram`：对同一 hashed pool 的 64 个候选逐节点执行 exact-Gram
  active-ADMM 和验证。它是内部串行基线，不是全局 exact STL solver。
- `osqp-pool-reference`：CPU OSQP 完整求解并分类相同 pool 的 64 个 QP，再按
  objective 验证，用作 generated-pool quality reference，不是 online 性能基线。

family 和 serial 的完成工作量不同：family screen 64 个候选但最多精修 4 个，
serial 精修/验证 64 个。因此 total wall ratio 只能称 configured-workflow speedup，
不能称 equal-work full-pool throughput。

## 6. 协议与 provenance

硬件和软件：

- NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB, driver 591.44；
- Intel Core i7-14700HX，WSL2 Linux；
- Python 3.12.12, JAX 0.7.2, NumPy 2.4.1, SciPy 1.16.3, OSQP 1.0.4；
- JAX FP64 enabled；OSQP reference 在 CPU 上运行。

固定配置：`T=48`, `B=64`, seeds `7,8,9`, one family, 16 screen iterations,
top-K 4, 800 polish iterations, min-valid 4。OSQP 使用
`eps_abs=eps_rel=1e-7`、100,000 iteration limit 和 polishing。

suite runner 随机化 job 顺序，并为每个 `(scene, seed, method)` 启动独立进程。
quality 共 36 个 run；warm 共 24 个 cohort，每个 cohort 包含 1 次不计时 warmup
和 5 次 measured repeat。CSV 记录完整 MAPS/OSQP/runtime config、全仓库 clean
状态、source revision、candidate-pool SHA-256、backend、设备和依赖版本。
analyzer 强制检查完整 4x3x3 或 4x3x2 方法矩阵、跨 seed 协议一致性、同池配对、
成功证书元数据和完整 repeat。每种 scene/method 的 15 个 measured repeat 共享
各自 cohort 的进程内缓存，因此不是 15 个独立样本；独立性只来自 3 个 seed cohort。

- [hardware snapshot](../example_outputs/maps_rss_complex/final_v4_quality/hardware.txt)
- [explicit conda lock](../example_outputs/maps_rss_complex/final_v4_quality/environment.lock.txt)
- [quality job manifest](../example_outputs/maps_rss_complex/final_v4_quality/manifest.json)
- [warm job manifest](../example_outputs/maps_rss_complex/final_v4_warm/manifest.json)

这两个 manifest 记录随机化后的 job specification，不是完整 archival manifest；
当前尚未包含 per-job exit code/duration、日志和产物 SHA、analyzer revision、完整
candidate pool、incumbent state/control 以及 residual/validator 明细。

## 7. Pool 内正确性和质量

gap 定义为 `|J - J_ref| / max(1, |J_ref|)`，其中 objective 包含 reference offset。
它只衡量 generated 64-candidate pool 内的 incumbent quality，不能外推到完整
assignment/face 空间。family objective 偶尔会因求解器容差略低于 OSQP reference，
所以这里报告的是数值一致性差异，不是非负 suboptimality bound。

| scene | family runs | certified/attempted | max abs. relative difference | min STL robustness | min clearance |
|---|---:|---:|---:|---:|---:|
| `moving_until` | 3/3 | 12/12 | 9.37e-6 | 1.9325e-3 | 0.022919 |
| `multi_task_merge` | 3/3 | 12/12 | 1.34e-5 | 1.9993e-3 | 0.128755 |
| `warehouse_dag` | 3/3 | 12/12 | 4.33e-6 | 1.9989e-3 | 0.146655 |
| `weaving_patrol` | 3/3 | 9/12 | 1.75e-5 | 1.8929e-3 | 0.026839 |

36/36 quality run 至少找到 1 个认证解；family 的 45/48 个 polish attempt 得到
证书，但只有 9/12 个 family run 达到 `min_valid=4` early-stop target，且
`validation_audit_failures=0`。12 个 OSQP pool 的 768 个候选全部得到 solver
status，其中 426 个 solved、342 个 solver-reported primal infeasible；后者不是
本项目独立证明的不可行证书。同一 `(scene, seed)` 的三种方法 pool hash 相同。
`weaving_patrol` 仍是数值瓶颈。旧配置为 7/32、当前为 3/4 certified per run，
但预算和排序协议不同，因此只能作诊断，不能解释为受控 improvement。

- [quality comparison](../example_outputs/maps_rss_complex/final_v4_quality/quality/comparison.png)
- [quality aggregate CSV](../example_outputs/maps_rss_complex/final_v4_quality/quality/aggregate.csv)
- [quality per-run CSV](../example_outputs/maps_rss_complex/final_v4_quality/quality/combined.csv)

## 8. Warm 方法时间

warm `wall_ms` 是从 prebuilt-Scene method invocation 到完整 result pytree ready，
包含 family formation、scaling/packing、GPU solve、transfer、ranking、polish 和
validation。`first_valid_ms` 是首次 validator 成功后的直接 wall-clock 时间戳。
它排除 Scene construction、STL candidate production/compilation 和 cold JIT；也
不是 trajectory warm-start。

表中每个 scene/method 的 median 和 P95 合并 3 个 seed cohort 各 5 次同进程
repeat，共 15 个观测点；同一 cohort 内共享进程缓存，不能视为独立样本。P95 是
observed order statistic，不是置信界；workflow speedup 是两个 pooled median 之比。

| scene | family wall median/P95 ms | serial wall median/P95 ms | workflow speedup | family/serial first-certified ms | first-certified slowdown |
|---|---:|---:|---:|---:|---:|
| `moving_until` | 1,315.6 / 1,602.1 | 13,112.9 / 15,410.5 | 9.97x | 611.4 / 176.5 | 3.46x |
| `multi_task_merge` | 1,310.1 / 1,394.4 | 16,921.8 / 19,597.8 | 12.92x | 592.9 / 193.2 | 3.07x |
| `warehouse_dag` | 1,447.7 / 1,870.0 | 17,902.2 / 21,446.3 | 12.37x | 677.4 / 191.1 | 3.55x |
| `weaving_patrol` | 1,357.5 / 1,800.7 | 17,585.9 / 19,948.5 | 12.95x | 573.6 / 180.5 | 3.18x |

120/120 repeat 都返回 certified incumbent。低预算使 total workflow 相对旧 pilot
显著改善，但 first-certified 仍在 4/4 场景失败。原因与实现路径一致：当前方法先
完成整池 screen 和 host ranking，之后才开始第一个 exact polish/validation。
这是强诊断信号，但在完成 streaming 消融前仍不能写成唯一因果证明。

- [warm comparison](../example_outputs/maps_rss_complex/final_v4_warm/warm/comparison.png)
- [warm aggregate CSV](../example_outputs/maps_rss_complex/final_v4_warm/warm/aggregate.csv)
- [warm raw repeats](../example_outputs/maps_rss_complex/final_v4_warm/warm/combined.csv)

## 9. Gate 判断

| gate | status | evidence |
|---|---|---|
| numerical primal/STL/continuous validation | **PASS within stated model** | 36/36 quality runs、120/120 warm repeats，audit mismatch 0 |
| generated-pool numerical consistency | **PASS as a check** | family/OSQP worst absolute relative difference 1.75e-5；不是 optimality bound |
| configured warm workflow completion | **PASS as batch signal** | 9.97x--12.95x；工作量不等 |
| median time to first certificate | **FAIL** | family 慢 3.07x--3.55x |
| cold spec-to-certificate latency | **NOT ESTABLISHED** | 当前没有单一 enclosing stopwatch |
| search completeness/global optimality | **FAIL by design** | 64-candidate bounded heuristic producer |
| paper-grade generalization | **NOT ESTABLISHED** | 4 个手工场景、3 个独立 seed cohort、单设备 |

综合判断仍为 **GATED HOLD / research prototype**。当前已经足以形成 workshop、
demo 或明确限定主张的预印本；不足以支持“高效 online complex STL control”的
完整论文主张。

## 10. 下一阶段

1. 实现固定 shape 的 prebuilt-pool page screen，首个 page 完成后立即 polish 和
   validate；online 模式在第一条证书完成时返回。
2. 给 serial 和 family 使用相同 early-stop contract，另行保留 full-workflow
   throughput benchmark。
3. 把 candidate producer 和 row compiler 改成真正 streaming，建立
   spec-to-certified-control enclosing stopwatch。
4. 加入 MIQP/MILP、成熟 STL solver 和近期 GPU MPC baseline。
5. 增加至少 20 个随机实例、near-infeasible/infeasible、scaling sweep、置信区间、
   消融、闭环扰动与 deadline-miss 实验。
6. 增加独立 oracle/property tests，并形式化 compiler soundness、连续安全 bound
   和搜索不完备边界。

## 11. 复现

实验源码 revision 与随后生成的 evidence/analysis checkpoint 是两个不同提交。
先定位加入锁文件的 evidence commit、从中创建环境，再建立实验源码 worktree：

```bash
EVIDENCE_REV=$(git log -1 --format=%H -- \
  example_outputs/maps_rss_complex/final_v4_quality/environment.lock.txt)
git worktree add ../maps-rss-v4-evidence "$EVIDENCE_REV"
conda create -n bnb-repro --file \
  ../maps-rss-v4-evidence/example_outputs/maps_rss_complex/final_v4_quality/environment.lock.txt
git worktree add ../maps-rss-v4-source 0e79311614107acab407b000bb6a3bd3ef7de46c
cd ../maps-rss-v4-source
```

quality suite：

```bash
conda run -n bnb-repro python experiments/run_maps_rss_suite.py \
  --output-dir example_outputs/maps_rss_complex/reproduced_quality \
  --mode quality --T 48 --batch-size 64 \
  --screen-iterations 16 --top-k 4 --max-families 1 --min-valid 4 \
  --polish-iterations 800 --seeds 7 8 9 --order-seed 20260721
```

warm suite：

```bash
conda run -n bnb-repro python experiments/run_maps_rss_suite.py \
  --output-dir example_outputs/maps_rss_complex/reproduced_warm \
  --mode warm --T 48 --batch-size 64 \
  --screen-iterations 16 --top-k 4 --max-families 1 --min-valid 4 \
  --polish-iterations 800 --warmups 1 --repeats 5 \
  --seeds 7 8 9 --order-seed 20260722
```

旧 `v3/warm_v1` 是 diversity-constrained top-32 配置的历史 pilot，已被本报告的
raw-ranked top-4 结果取代，不应再作为当前算法的主要证据。

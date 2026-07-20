# MAPS-RSS 数值 MVP GPU 报告

日期：2026-07-20

分支：`feature/maps-rss-mvp`

结论：**GATED HOLD**。共享度量的数值等价性、自动 family、GPU batch
crossover 和 exact polish 闭环已经成立；但三个困难场景的
time-to-first-valid 尚未同时达到 2x，因此暂不进入 blocked panel PAS、device
compaction 和完整 anytime STL producer。

## 实验口径

- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB，driver 591.44。
- 软件：JAX/JAXLIB 0.7.2，NumPy 2.4.1，FP64。
- 规模：`T=32`；crossover 使用 simple scene 的 `B=1,8,32,128`。
- 多场景：`B=32`，`--scene all`，依次使用 seed 7、8、9、10。
- family solve：400 iterations；tight-family screen：64 iterations；Top-K：4。
- solver tolerance：`eps_abs=eps_rel=2e-5`；原问题 validator tolerance：`2e-4`。
- `jit_compile_ms` 单独记录；`total_ms` 和 `time_first_valid_ms` 不含 JIT。
- `time_first_valid_ms` 按实际候选顺序累计 build、factor、solve、SCP 和 validator。
- 自动 family 分组、device-to-host screen gather 和 Top-K 排序计入
  `envelope_build_ms`，没有隐藏调度成本。
- `valid_rate` 在当前单次 batch 中是“是否至少找到一条原问题有效轨迹”的 0/1；
  不是跨 seed 成功率。跨 seed median/success rate 仍需下一轮实验。
- circle 的 exact 与 family+polish 都执行最多 5 次相同 SCP 重线性化。

原始结果见
[`maps_rss_mvp_gpu_results_2026-07-20.csv`](maps_rss_mvp_gpu_results_2026-07-20.csv)。

## Batch Crossover

以下 speedup 均为 `exact / family+polish`。

| B | exact total ms | MAPS total ms | total speedup | exact first-valid ms | MAPS first-valid ms | first-valid speedup | objective abs gap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 353.48 | 685.82 | 0.52x | 353.48 | 685.82 | 0.52x | 2.8e-14 |
| 8 | 1415.25 | 1028.76 | 1.38x | 394.35 | 566.60 | 0.70x | 3.6e-6 |
| 32 | 5029.58 | 1620.17 | 3.10x | 1327.18 | 991.50 | 1.34x | 1.0e-5 |
| 128 | 20192.61 | 2611.42 | 7.73x | 3899.08 | 1907.42 | 2.04x | 4.6e-6 |

整批 total crossover 出现在 `B=1` 到 `B=8` 之间，但 first-valid 只有
`B=128` 达到 2x。`B=128` 的 median family size 为 32；exact 和 family 的
median iterations 分别为 134 和 135.5，iteration inflation 约 1.01x。
两者 p95 都触及 400，说明仍有共同的 hard-lane tail，但没有观察到 family
独有的系统性 stagnation。

## 场景结果

| scene, B=32 | total speedup | first-valid speedup | exact objective | MAPS objective | abs gap | validated |
|---|---:|---:|---:|---:|---:|---:|
| simple | 3.10x | 1.34x | -119.151917 | -119.151927 | 1.0e-5 | yes |
| ill_scaled | 2.84x | 1.33x | -119.151915 | -119.151912 | 3.1e-6 | yes |
| narrow | 4.12x | 1.05x | -117.760157 | -117.760124 | 3.3e-5 | yes |
| circle_scp | 4.36x | 0.45x | -119.019725 | -119.019066 | 6.6e-4 | yes |

`ill_scaled` 使用与 simple 相同的物理 QP，只改变约束行单位，跨度为
`1e-3` 到 `1e3`。自动预处理先消除行单位差异；只有归一化后的 QP 系数仍有
超过 `1e6` 的动态范围时才启用完整 modified Ruiz。该场景没有出现单位变化
导致的 false infeasible 或跨 lane 污染。

narrow 的 16-iteration screen 曾因不合理的 `1000 * residual` 排序权重漏掉
最优 schedule。固定为量纲明确的 residual weight 1.0，并使用 64-iteration
tight-family screen 后，Top-4 恢复到约 `3.3e-5` objective gap。这个结果说明
排序质量仍是端到端延迟的主要风险，而不是 factor 或 envelope 本身。

## Gate 判断

| gate | 状态 | 证据 |
|---|---|---|
| 公式与固定点 | PASS | dense KKT、exact-Gram fixed point 和 PSD domination tests 通过 |
| 数值稳定 | PASS | row-unit invariance、rho migration、NaN lane isolation 和原坐标 validator 通过 |
| envelope 松弛 | PASS（MVP） | 三个线性 QP 场景 median inflation 约 1.01x、1.02x、1.23x，低于 2.5x |
| 实际 cohort | PASS（生成 batch） | B=32 median family 16；B=128 median family 32 |
| GPU crossover | PASS（MVP） | B=8 起有 total crossover，B=128 total 7.73x；尚未对齐 paper baselines |
| exact polish 质量 | PARTIAL | 线性场景 gap 不超过 3.3e-5；circle SCP gap 为 6.6e-4，需多 seed/reference 检查 |
| 三困难场景 first-valid 2x | **FAIL** | ill_scaled 1.33x，narrow 1.05x，circle_scp 0.45x |
| 冷启动 MPC latency | NOT TESTED | JIT 已分列，但尚未做 cold-first-step/warm-subsequent-step 序列 |
| paper baseline | NOT TESTED | 尚未与 current RSS、naive active-row vmap、MIP/compiler baseline 对齐 |

因此当前结果只支持继续做一个有界的排序/重复 seed 验证，不支持开始 Phase F
的大规模 GPU kernel 工程。下一次 go/no-go 只应做：

1. 对至少 10 个固定 seeds 汇总 median first-valid、fixed-budget success 和错误排序率；
2. 给 screen score 加无手调的 diversity/fair-enumeration 规则，重点检查 narrow/circle；
3. 加入相同 compiler 与 SCP 路径下的 strongest exact/RSS baseline；
4. 同时报告 cold JIT first step 与 warm MPC subsequent steps；
5. 若三个困难场景仍不能同时达到 2x，则停止 shared-metric 主线，不实现 panel kernel。

## 验证命令

```bash
conda run -n bnb python -m pytest -q

conda run -n bnb python experiments/maps_rss_mvp.py \
  --scene all \
  --T 32 \
  --batch-size 32 \
  --output-csv /tmp/maps_rss_mvp.csv \
  --output-npz /tmp/maps_rss_mvp.npz
```

本次完整测试结果：`52 passed in 52.68s`。

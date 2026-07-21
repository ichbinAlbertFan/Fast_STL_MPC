from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from experiments import maps_rss_mvp as mvp
from primal_dual_ilqr.maps_rss import (
    MapsConfig,
    MapsResult,
    MapsState,
    MapsStatus,
    build_maps_batch_kernel,
    build_metric_factor,
    exact_gram_metric,
    original_candidate_scores,
    scale_state,
    solve_maps_node,
    unscale_result,
    verify_envelope,
)
from primal_dual_ilqr.stl_event_graph import build_logic_group_envelope


@dataclass(frozen=True)
class WarmRunMetrics:
    """One full method execution after an unmeasured full-pipeline warmup."""

    method: str
    wall_ms: float
    first_valid_ms: float
    success: bool
    candidate_count: int
    validation_attempt_count: int
    validated_count: int
    incumbent_index: int
    incumbent_objective: float


@dataclass(frozen=True)
class WarmBenchmark:
    """Raw warm repeats and the final device-resident result."""

    method: str
    warmup_runs: int
    repeats: tuple[WarmRunMetrics, ...]
    last_result: MapsResult

    @property
    def median_wall_ms(self) -> float:
        return float(np.median([item.wall_ms for item in self.repeats]))

    @property
    def p95_wall_ms(self) -> float:
        return float(np.percentile([item.wall_ms for item in self.repeats], 95))

    @property
    def median_first_valid_ms(self) -> float:
        return float(
            np.quantile(
                [item.first_valid_ms for item in self.repeats],
                0.5,
                method="higher",
            )
        )

    @property
    def p95_first_valid_ms(self) -> float:
        return float(
            np.quantile(
                [item.first_valid_ms for item in self.repeats],
                0.95,
                method="higher",
            )
        )

    @property
    def success_rate(self) -> float:
        return float(np.mean([item.success for item in self.repeats]))


def _block_all(result: MapsResult) -> None:
    jax.tree.map(
        lambda value: value.block_until_ready()
        if hasattr(value, "block_until_ready")
        else value,
        result,
    )


def _validate_runtime_scene(scene: mvp.Scene) -> None:
    if not scene.nodes:
        raise ValueError("warm runtime requires at least one candidate")
    if scene.circles:
        raise ValueError(
            "warm runtime does not implement the legacy circle-SCP refinement"
        )
    if scene.compiled_schedules and len(scene.compiled_schedules) != len(scene.nodes):
        raise ValueError("compiled schedule count must match candidate count")


def _incumbent(
    results: list[MapsResult], valid_indices: list[int]
) -> tuple[int, float]:
    if not valid_indices:
        return -1, np.inf
    index = min(
        valid_indices,
        key=lambda item: float(np.asarray(results[item].objective)),
    )
    return index, float(np.asarray(results[index].objective))


class _WarmRuntime:
    method: str

    def _execute_once(self, scene: mvp.Scene) -> tuple[WarmRunMetrics, MapsResult]:
        raise NotImplementedError

    def benchmark(
        self,
        scene: mvp.Scene,
        *,
        repeats: int = 10,
        warmup_runs: int = 1,
    ) -> WarmBenchmark:
        """Run full warmups, then measure complete method wall intervals.

        The input ``Scene`` is already constructed. Consequently this measures a
        warm, precompiled-task method invocation, not STL production/model setup.
        """

        if repeats <= 0 or warmup_runs <= 0:
            raise ValueError("repeats and warmup_runs must be positive")
        _validate_runtime_scene(scene)
        last_result: MapsResult | None = None
        for _ in range(warmup_runs):
            _, last_result = self._execute_once(scene)
            _block_all(last_result)
        measured: list[WarmRunMetrics] = []
        for _ in range(repeats):
            record, last_result = self._execute_once(scene)
            measured.append(record)
        assert last_result is not None
        return WarmBenchmark(
            method=self.method,
            warmup_runs=warmup_runs,
            repeats=tuple(measured),
            last_result=last_result,
        )


class WarmSerialRuntime(_WarmRuntime):
    """Reusable warm runtime for the serial active-Gram pool baseline."""

    method = "serial-active-gram"

    def __init__(self, cfg: MapsConfig):
        self.cfg = cfg
        solve_cfg = replace(cfg, max_iterations=cfg.polish_iterations)
        self._kernel: Callable[..., MapsResult] = jax.jit(
            lambda base, node, metric, factor: solve_maps_node(
                solve_cfg, base, node, metric, factor
            )
        )

    def _execute_once(self, scene: mvp.Scene) -> tuple[WarmRunMetrics, MapsResult]:
        _validate_runtime_scene(scene)
        started_ns = time.perf_counter_ns()
        first_valid_ms = np.inf
        valid_indices: list[int] = []
        results: list[MapsResult] = []

        for index, node in enumerate(scene.nodes):
            scaling = mvp.build_adaptive_scaling(scene.base, (node,), self.cfg)
            base_scaled, (node_scaled,) = mvp.apply_family_scaling(
                scene.base, (node,), scaling
            )
            metric = exact_gram_metric(node_scaled)
            check = verify_envelope(metric, (node_scaled,), self.cfg.psd_tol)
            if not check.valid:
                raise RuntimeError(f"serial exact metric failed PSD check: {check}")
            factor = build_metric_factor(base_scaled, metric, rho=1.0)
            result = self._kernel(base_scaled, node_scaled, metric, factor)
            _block_all(result)
            result = unscale_result(result, scaling)
            valid, _ = mvp.validate_scene_result(
                scene,
                index,
                result,
                tolerance=mvp.VALIDATION_TOLERANCE,
            )
            if valid:
                result = result._replace(
                    status=jnp.asarray(
                        MapsStatus.VALIDATED_FEASIBLE, dtype=jnp.int32
                    )
                )
                valid_indices.append(index)
                if not np.isfinite(first_valid_ms):
                    first_valid_ms = 1e-6 * (time.perf_counter_ns() - started_ns)
            results.append(result)

        batched = mvp._stack_results(results)
        _block_all(batched)
        incumbent_index, incumbent_objective = _incumbent(results, valid_indices)
        wall_ms = 1e-6 * (time.perf_counter_ns() - started_ns)
        return (
            WarmRunMetrics(
                method=self.method,
                wall_ms=wall_ms,
                first_valid_ms=float(first_valid_ms),
                success=bool(valid_indices),
                candidate_count=len(scene.nodes),
                validation_attempt_count=len(scene.nodes),
                validated_count=len(valid_indices),
                incumbent_index=incumbent_index,
                incumbent_objective=incumbent_objective,
            ),
            batched,
        )


class WarmFamilyPolishRuntime(_WarmRuntime):
    """Reusable warm runtime for screen, rank, exact-polish, and validation."""

    method = "family+polish"

    def __init__(
        self,
        cfg: MapsConfig,
        *,
        top_k: int = 4,
        max_families: int = 4,
        min_valid: int = 2,
    ):
        if top_k <= 0 or max_families <= 0 or min_valid <= 0:
            raise ValueError("top_k, max_families, and min_valid must be positive")
        if min_valid > top_k:
            raise ValueError("min_valid cannot exceed top_k")
        self.cfg = cfg
        self.top_k = top_k
        self.max_families = max_families
        self.min_valid = min_valid
        screen_cfg = replace(cfg, family_iterations=cfg.screen_iterations)
        self._screen_kernel: Callable[..., MapsResult] = build_maps_batch_kernel(
            screen_cfg,
            iteration_limit=screen_cfg.family_iterations,
            screened=True,
        )
        polish_cfg = replace(cfg, max_iterations=cfg.polish_iterations)
        self._polish_kernel: Callable[..., MapsResult] = jax.jit(
            lambda base, node, metric, factor, state: solve_maps_node(
                polish_cfg, base, node, metric, factor, state
            )
        )

    def _screen(
        self,
        scene: mvp.Scene,
        family_indices: tuple[tuple[int, ...], ...],
    ) -> MapsResult:
        indexed_results: dict[int, MapsResult] = {}
        for indices in family_indices:
            original_nodes = tuple(scene.nodes[index] for index in indices)
            scaling = mvp.build_adaptive_scaling(
                scene.base, original_nodes, self.cfg
            )
            if scene.compiled_schedules:
                base_scaled = mvp._apply_base_scaling_host(scene.base, scaling)
                batched_nodes = mvp._stack_scaled_nodes_host(
                    original_nodes, scaling
                )
                compiled_family = tuple(
                    scene.compiled_schedules[index] for index in indices
                )
                metric = build_logic_group_envelope(
                    compiled_family,
                    scaling=scaling,
                    psd_tol=self.cfg.psd_tol,
                )
            else:
                base_scaled, nodes_scaled = mvp.apply_family_scaling(
                    scene.base, original_nodes, scaling
                )
                batched_nodes = mvp.stack_nodes(nodes_scaled)
                metric = mvp.build_family_gershgorin_envelope(nodes_scaled)
                metric = mvp.repair_envelope_roundoff(
                    metric, nodes_scaled, tol=self.cfg.psd_tol
                )
                check = verify_envelope(metric, nodes_scaled, self.cfg.psd_tol)
                if not check.valid:
                    raise RuntimeError(
                        f"family screen metric failed PSD check: {check}"
                    )
            factor = build_metric_factor(base_scaled, metric, rho=1.0)
            solved = self._screen_kernel(
                base_scaled, batched_nodes, metric, factor
            )
            _block_all(solved)
            for local_index, original_index in enumerate(indices):
                indexed_results[original_index] = unscale_result(
                    mvp._result_lane(solved, local_index), scaling
                )
        ordered = mvp._stack_results(
            [indexed_results[index] for index in range(len(scene.nodes))]
        )
        _block_all(ordered)
        return ordered

    def _execute_once(self, scene: mvp.Scene) -> tuple[WarmRunMetrics, MapsResult]:
        _validate_runtime_scene(scene)
        started_ns = time.perf_counter_ns()
        families = mvp.automatic_family_indices(
            scene, max_families=self.max_families
        )
        family_result = self._screen(scene, families)
        host_family_result = jax.device_get(family_result)
        results = [
            MapsResult(
                *(
                    getattr(host_family_result, field)[index]
                    for field in MapsResult._fields
                )
            )
            for index in range(len(scene.nodes))
        ]
        score = original_candidate_scores(
            scene.base,
            scene.nodes,
            host_family_result,
            residual_weight=self.cfg.screen_residual_weight,
        )
        selected = mvp._diverse_top_k_indices(
            scene,
            np.where(np.isfinite(score), score, np.inf),
            min(self.top_k, len(scene.nodes)),
        )

        first_valid_ms = np.inf
        valid_indices: list[int] = []
        processed_count = 0
        for index in selected:
            processed_count += 1
            node = scene.nodes[index]
            scaling = mvp.build_adaptive_scaling(scene.base, (node,), self.cfg)
            base_scaled, (node_scaled,) = mvp.apply_family_scaling(
                scene.base, (node,), scaling
            )
            metric = exact_gram_metric(node_scaled)
            check = verify_envelope(metric, (node_scaled,), self.cfg.psd_tol)
            if not check.valid:
                raise RuntimeError(f"polish exact metric failed PSD check: {check}")
            screened_lane = results[index]
            state = scale_state(
                MapsState(
                    screened_lane.x,
                    screened_lane.u,
                    screened_lane.w,
                    screened_lane.y,
                ),
                scaling,
            )
            factor = build_metric_factor(base_scaled, metric, rho=1.0)
            result = self._polish_kernel(
                base_scaled, node_scaled, metric, factor, state
            )
            _block_all(result)
            result = unscale_result(result, scaling)
            valid, _ = mvp.validate_scene_result(
                scene,
                index,
                result,
                tolerance=mvp.VALIDATION_TOLERANCE,
            )
            if valid:
                result = result._replace(
                    status=jnp.asarray(
                        MapsStatus.VALIDATED_FEASIBLE, dtype=jnp.int32
                    )
                )
                valid_indices.append(index)
                if not np.isfinite(first_valid_ms):
                    first_valid_ms = 1e-6 * (time.perf_counter_ns() - started_ns)
            results[index] = result
            if len(valid_indices) >= self.min_valid:
                break

        batched = mvp._stack_results(results)
        _block_all(batched)
        incumbent_index, incumbent_objective = _incumbent(results, valid_indices)
        wall_ms = 1e-6 * (time.perf_counter_ns() - started_ns)
        return (
            WarmRunMetrics(
                method=self.method,
                wall_ms=wall_ms,
                first_valid_ms=float(first_valid_ms),
                success=bool(valid_indices),
                candidate_count=len(scene.nodes),
                validation_attempt_count=processed_count,
                validated_count=len(valid_indices),
                incumbent_index=incumbent_index,
                incumbent_objective=incumbent_objective,
            ),
            batched,
        )

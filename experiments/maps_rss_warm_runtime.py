from __future__ import annotations

from collections.abc import Sequence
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
    pages_processed: int = 0
    candidates_screened: int = 0
    padded_lane_count: int = 0
    polish_attempt_count: int = 0
    pool_exhausted: bool = True
    first_certified_page: int = -1
    first_certified_index: int = -1
    first_certified_objective: float = np.inf


@dataclass(frozen=True)
class FixedPage:
    """One fixed-shape screen page and its real candidate subset."""

    page_index: int
    global_indices: tuple[int, ...]
    padded_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.page_index < 0:
            raise ValueError("page_index must be nonnegative")
        if not self.global_indices:
            raise ValueError("a fixed page requires at least one real candidate")
        if any(index < 0 for index in self.global_indices):
            raise ValueError("candidate indices must be nonnegative")
        if len(set(self.global_indices)) != len(self.global_indices):
            raise ValueError("real page candidate indices must be unique")
        real_count = len(self.global_indices)
        if self.padded_indices[:real_count] != self.global_indices:
            raise ValueError("padded page must start with the real candidates")
        if len(self.padded_indices) < real_count or any(
            index != self.global_indices[-1]
            for index in self.padded_indices[real_count:]
        ):
            raise ValueError("page padding must repeat the last real candidate")


@dataclass(frozen=True)
class WarmExecution:
    """Results for exactly the candidates reached before the stopping event."""

    global_indices: tuple[int, ...]
    results: MapsResult
    pool_exhausted: bool

    def __post_init__(self) -> None:
        if any(index < 0 for index in self.global_indices):
            raise ValueError("execution candidate indices must be nonnegative")
        if len(set(self.global_indices)) != len(self.global_indices):
            raise ValueError("execution candidate indices must be unique")
        result_count = int(np.shape(self.results.status)[0])
        if result_count != len(self.global_indices):
            raise ValueError(
                "execution result lanes must align with global_indices"
            )


def make_fixed_pages(
    candidate_indices: Sequence[int], page_size: int
) -> tuple[FixedPage, ...]:
    """Partition candidate indices while padding only the device-facing shape."""

    if page_size <= 0:
        raise ValueError("page_size must be positive")
    indices = tuple(int(index) for index in candidate_indices)
    if any(index < 0 for index in indices):
        raise ValueError("candidate_indices must be nonnegative")
    if len(set(indices)) != len(indices):
        raise ValueError("candidate_indices must be unique")
    pages: list[FixedPage] = []
    for offset in range(0, len(indices), page_size):
        real = indices[offset : offset + page_size]
        padded = real + (real[-1],) * (page_size - len(real))
        pages.append(
            FixedPage(
                page_index=len(pages),
                global_indices=real,
                padded_indices=padded,
            )
        )
    return tuple(pages)


@dataclass(frozen=True)
class WarmBenchmark:
    """Raw repeats and their final execution.

    For a paged run, ``last_result`` lanes align with
    ``last_execution.global_indices`` rather than the full Scene index space.
    """

    method: str
    warmup_runs: int
    repeats: tuple[WarmRunMetrics, ...]
    last_result: MapsResult
    last_execution: WarmExecution | None = None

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

    def _execute_once(
        self, scene: mvp.Scene
    ) -> tuple[WarmRunMetrics, MapsResult | WarmExecution]:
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
        last_execution: WarmExecution | None = None
        for _ in range(warmup_runs):
            _, output = self._execute_once(scene)
            last_execution = self._as_execution(scene, output)
            _block_all(last_execution.results)
        measured: list[WarmRunMetrics] = []
        for _ in range(repeats):
            record, output = self._execute_once(scene)
            last_execution = self._as_execution(scene, output)
            measured.append(record)
        assert last_execution is not None
        return WarmBenchmark(
            method=self.method,
            warmup_runs=warmup_runs,
            repeats=tuple(measured),
            last_result=last_execution.results,
            last_execution=last_execution,
        )

    @staticmethod
    def _as_execution(
        scene: mvp.Scene, output: MapsResult | WarmExecution
    ) -> WarmExecution:
        if isinstance(output, WarmExecution):
            return output
        return WarmExecution(
            global_indices=tuple(range(len(scene.nodes))),
            results=output,
            pool_exhausted=True,
        )


class WarmSerialRuntime(_WarmRuntime):
    """Reusable warm runtime for the serial active-Gram pool baseline."""

    method = "serial-active-gram"

    def __init__(
        self, cfg: MapsConfig, *, stop_after_valid: int | None = None
    ):
        if stop_after_valid is not None and stop_after_valid <= 0:
            raise ValueError("stop_after_valid must be positive when provided")
        self.cfg = cfg
        self.stop_after_valid = stop_after_valid
        solve_cfg = replace(cfg, max_iterations=cfg.polish_iterations)
        self._kernel: Callable[..., MapsResult] = jax.jit(
            lambda base, node, metric, factor: solve_maps_node(
                solve_cfg, base, node, metric, factor
            )
        )

    def _solve_candidate(
        self, scene: mvp.Scene, index: int
    ) -> MapsResult:
        node = scene.nodes[index]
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
        return unscale_result(result, scaling)

    def _execute_once(
        self, scene: mvp.Scene
    ) -> tuple[WarmRunMetrics, WarmExecution]:
        _validate_runtime_scene(scene)
        started_ns = time.perf_counter_ns()
        first_valid_ms = np.inf
        valid_indices: list[int] = []
        results: list[MapsResult] = []

        for index in range(len(scene.nodes)):
            result = self._solve_candidate(scene, index)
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
            if (
                self.stop_after_valid is not None
                and len(valid_indices) >= self.stop_after_valid
            ):
                break

        batched = mvp._stack_results(results)
        _block_all(batched)
        incumbent_index, incumbent_objective = _incumbent(results, valid_indices)
        processed_count = len(results)
        pool_exhausted = processed_count == len(scene.nodes)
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
                pages_processed=processed_count,
                polish_attempt_count=processed_count,
                pool_exhausted=pool_exhausted,
                first_certified_page=(valid_indices[0] if valid_indices else -1),
                first_certified_index=(valid_indices[0] if valid_indices else -1),
                first_certified_objective=(
                    float(np.asarray(results[valid_indices[0]].objective))
                    if valid_indices
                    else np.inf
                ),
            ),
            WarmExecution(
                global_indices=tuple(range(processed_count)),
                results=batched,
                pool_exhausted=pool_exhausted,
            ),
        )


class WarmFamilyPolishRuntime(_WarmRuntime):
    """Reusable warm runtime for screen, rank, exact-polish, and validation."""

    method = "family+polish"

    def __init__(
        self,
        cfg: MapsConfig,
        *,
        top_k: int = 4,
        max_families: int = 1,
        min_valid: int = 4,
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

    def _polish_candidate(
        self,
        scene: mvp.Scene,
        index: int,
        screened_lane: MapsResult,
    ) -> MapsResult:
        node = scene.nodes[index]
        scaling = mvp.build_adaptive_scaling(scene.base, (node,), self.cfg)
        base_scaled, (node_scaled,) = mvp.apply_family_scaling(
            scene.base, (node,), scaling
        )
        metric = exact_gram_metric(node_scaled)
        check = verify_envelope(metric, (node_scaled,), self.cfg.psd_tol)
        if not check.valid:
            raise RuntimeError(f"polish exact metric failed PSD check: {check}")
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
        return unscale_result(result, scaling)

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
        selected = mvp._ranked_top_k_indices(
            np.where(np.isfinite(score), score, np.inf),
            min(self.top_k, len(scene.nodes)),
        )

        first_valid_ms = np.inf
        valid_indices: list[int] = []
        processed_count = 0
        for index in selected:
            processed_count += 1
            screened_lane = results[index]
            result = self._polish_candidate(scene, index, screened_lane)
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
                pages_processed=1,
                candidates_screened=len(scene.nodes),
                polish_attempt_count=processed_count,
                pool_exhausted=True,
                first_certified_page=0 if valid_indices else -1,
                first_certified_index=(valid_indices[0] if valid_indices else -1),
                first_certified_objective=(
                    float(np.asarray(results[valid_indices[0]].objective))
                    if valid_indices
                    else np.inf
                ),
            ),
            batched,
        )


class WarmPagedFamilyPolishRuntime(WarmFamilyPolishRuntime):
    """Fixed-shape page screening with an immediate certified-stop contract."""

    method = "paged-family+polish"

    def __init__(
        self,
        cfg: MapsConfig,
        *,
        page_size: int = 8,
        top_k: int = 4,
        stop_after_valid: int = 1,
    ):
        if page_size <= 0 or top_k <= 0 or stop_after_valid <= 0:
            raise ValueError(
                "page_size, top_k, and stop_after_valid must be positive"
            )
        if top_k > page_size:
            raise ValueError("top_k cannot exceed page_size")
        super().__init__(
            cfg,
            top_k=top_k,
            max_families=1,
            min_valid=1,
        )
        self.page_size = page_size
        self.stop_after_valid = stop_after_valid

    def _screen_page(
        self, scene: mvp.Scene, page: FixedPage
    ) -> tuple[MapsResult, ...]:
        real_nodes = tuple(scene.nodes[index] for index in page.global_indices)
        padded_nodes = tuple(scene.nodes[index] for index in page.padded_indices)
        scaling = mvp.build_adaptive_scaling(scene.base, real_nodes, self.cfg)
        if scene.compiled_schedules:
            base_scaled = mvp._apply_base_scaling_host(scene.base, scaling)
            batched_nodes = mvp._stack_scaled_nodes_host(padded_nodes, scaling)
            compiled_page = tuple(
                scene.compiled_schedules[index] for index in page.global_indices
            )
            metric = build_logic_group_envelope(
                compiled_page,
                scaling=scaling,
                psd_tol=self.cfg.psd_tol,
            )
        else:
            base_scaled, nodes_scaled = mvp.apply_family_scaling(
                scene.base, real_nodes, scaling
            )
            _, padded_nodes_scaled = mvp.apply_family_scaling(
                scene.base, padded_nodes, scaling
            )
            batched_nodes = mvp.stack_nodes(padded_nodes_scaled)
            metric = mvp.build_family_gershgorin_envelope(nodes_scaled)
            metric = mvp.repair_envelope_roundoff(
                metric, nodes_scaled, tol=self.cfg.psd_tol
            )
            check = verify_envelope(metric, nodes_scaled, self.cfg.psd_tol)
            if not check.valid:
                raise RuntimeError(
                    f"paged family screen metric failed PSD check: {check}"
                )
        factor = build_metric_factor(base_scaled, metric, rho=1.0)
        solved = self._screen_kernel(base_scaled, batched_nodes, metric, factor)
        _block_all(solved)
        return tuple(
            unscale_result(mvp._result_lane(solved, local_index), scaling)
            for local_index in range(len(page.global_indices))
        )

    def _execute_once(
        self, scene: mvp.Scene
    ) -> tuple[WarmRunMetrics, WarmExecution]:
        _validate_runtime_scene(scene)
        started_ns = time.perf_counter_ns()
        pages = make_fixed_pages(range(len(scene.nodes)), self.page_size)
        first_valid_ms = np.inf
        first_certified_page = -1
        valid_indices: list[int] = []
        evaluated_indices: list[int] = []
        results_by_index: dict[int, MapsResult] = {}
        pages_processed = 0
        padded_lane_count = 0
        polish_attempt_count = 0

        for page in pages:
            pages_processed += 1
            padded_lane_count += len(page.padded_indices) - len(page.global_indices)
            screened = self._screen_page(scene, page)
            for index, result in zip(page.global_indices, screened, strict=True):
                evaluated_indices.append(index)
                results_by_index[index] = result

            page_result = mvp._stack_results(screened)
            page_nodes = tuple(scene.nodes[index] for index in page.global_indices)
            score = original_candidate_scores(
                scene.base,
                page_nodes,
                page_result,
                residual_weight=self.cfg.screen_residual_weight,
            )
            selected_local = mvp._ranked_top_k_indices(
                np.where(np.isfinite(score), score, np.inf),
                min(self.top_k, len(page.global_indices)),
            )
            for local_index in selected_local:
                index = page.global_indices[local_index]
                polish_attempt_count += 1
                result = self._polish_candidate(
                    scene, index, results_by_index[index]
                )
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
                        first_valid_ms = 1e-6 * (
                            time.perf_counter_ns() - started_ns
                        )
                        first_certified_page = page.page_index
                results_by_index[index] = result
                if len(valid_indices) >= self.stop_after_valid:
                    break
            if len(valid_indices) >= self.stop_after_valid:
                break

        ordered_results = [results_by_index[index] for index in evaluated_indices]
        batched = mvp._stack_results(ordered_results)
        _block_all(batched)
        if valid_indices:
            incumbent_index = min(
                valid_indices,
                key=lambda index: float(
                    np.asarray(results_by_index[index].objective)
                ),
            )
            incumbent_objective = float(
                np.asarray(results_by_index[incumbent_index].objective)
            )
        else:
            incumbent_index = -1
            incumbent_objective = np.inf
        candidates_screened = len(evaluated_indices)
        pool_exhausted = polish_attempt_count == len(scene.nodes)
        wall_ms = 1e-6 * (time.perf_counter_ns() - started_ns)
        return (
            WarmRunMetrics(
                method=self.method,
                wall_ms=wall_ms,
                first_valid_ms=float(first_valid_ms),
                success=bool(valid_indices),
                candidate_count=len(scene.nodes),
                validation_attempt_count=polish_attempt_count,
                validated_count=len(valid_indices),
                incumbent_index=incumbent_index,
                incumbent_objective=incumbent_objective,
                pages_processed=pages_processed,
                candidates_screened=candidates_screened,
                padded_lane_count=padded_lane_count,
                polish_attempt_count=polish_attempt_count,
                pool_exhausted=pool_exhausted,
                first_certified_page=first_certified_page,
                first_certified_index=(valid_indices[0] if valid_indices else -1),
                first_certified_objective=(
                    float(np.asarray(results_by_index[valid_indices[0]].objective))
                    if valid_indices
                    else np.inf
                ),
            ),
            WarmExecution(
                global_indices=tuple(evaluated_indices),
                results=batched,
                pool_exhausted=pool_exhausted,
            ),
        )

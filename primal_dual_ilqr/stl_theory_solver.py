from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from heapq import heappop, heappush
import time

import jax
import jax.numpy as jnp
import numpy as np

from .admm_tvlqr import verify_box_farkas_ray
from .maps_rss import (
    BaseQP,
    DualLowerBound,
    MapsConfig,
    MapsProbeResult,
    MapsResult,
    MapsStatus,
    NodeRows,
    build_dual_bound_batch_kernel,
    build_group_gershgorin_envelope,
    build_maps_probe_batch_kernel,
    build_metric_factor,
    conservative_stage_strong_convexity,
    evaluate_dual_lower_bound,
    exact_polish,
    quadratic_objective_roundoff_bound,
    stack_nodes,
    validate_base_qp,
    validate_qp_result,
    zero_metric,
)
from .stl_event_graph import (
    CompiledWitnessProbe,
    EventAssignment,
    EventGraphTask,
    TrajectoryValidation,
    WitnessProbeBasis,
    compile_witness_probe,
    compile_witness_probe_basis,
    validate_trajectory,
)
from .stl_theory import (
    DomainProbe,
    EventDomainModel,
    PartialAssignment,
    build_event_domain_model,
    partition_domain,
    propagate_domains,
    root_assignment,
    singleton_assignments,
)


class TheorySolveStatus(IntEnum):
    OPTIMAL = 0
    INFEASIBLE = 1
    NODE_LIMIT = 2
    NUMERICAL_UNKNOWN = 3
    OPTIMAL_TOLERANCE = 4


@dataclass(frozen=True)
class TheorySolverConfig:
    maps: MapsConfig = field(default_factory=MapsConfig)
    page_size: int = 32
    max_nodes: int = 10_000
    probe_iterations: int = 160
    certificate_warmup: int = 8
    certificate_frequency: int = 4
    eps_infeas: float = 1e-7
    rho: float = 1.0
    literal_probe_rounds: int = 2
    literal_events_per_round: int = 1
    objective_tolerance: float = 1e-5
    use_exact_leaf_polish: bool = True

    def __post_init__(self) -> None:
        if self.page_size <= 0 or self.max_nodes <= 0 or self.probe_iterations <= 0:
            raise ValueError("page, node, and iteration limits must be positive")
        if self.certificate_warmup <= 0 or self.certificate_frequency <= 0:
            raise ValueError("certificate check controls must be positive")
        if (
            not np.isfinite(self.eps_infeas)
            or not np.isfinite(self.rho)
            or self.eps_infeas <= 0.0
            or self.rho <= 0.0
        ):
            raise ValueError("certificate tolerance and rho must be positive")
        if self.literal_probe_rounds < 0 or self.literal_events_per_round < 0:
            raise ValueError("literal probe limits must be nonnegative")
        if not np.isfinite(self.objective_tolerance) or self.objective_tolerance <= 0.0:
            raise ValueError("objective_tolerance must be finite and positive")


@dataclass(frozen=True)
class TheoryConflict:
    source: str
    context_masks: tuple[int, ...]
    assumptions: tuple[EventAssignment, ...]
    rejected: EventAssignment | None
    shifted_support: float
    corrected_support: float
    control_minimum: float
    support_tolerance: float
    roundoff_bound: float
    adjoint_residual: float
    bound_domain_violation: float
    ray_shape: tuple[int, int]
    ray_entries: tuple[tuple[int, int, float], ...]


@dataclass(frozen=True)
class TheorySolveStats:
    nodes_created: int
    nodes_processed: int
    logical_conflicts: int
    certificate_prunes: int
    bound_prunes: int
    literal_probes: int
    literal_cuts: int
    leaf_attempts: int
    validated_leaves: int
    unresolved_leaves: int
    numerical_conflicts: int
    gpu_batches: int
    gpu_lanes: int
    padded_lanes: int
    elapsed_ms: float


@dataclass(frozen=True)
class TheorySolveResult:
    status: TheorySolveStatus
    objective: float
    lower_bound: float
    relative_gap: float
    assignments: tuple[EventAssignment, ...]
    trajectory: MapsResult | None
    validation: TrajectoryValidation | None
    conflicts: tuple[TheoryConflict, ...]
    stats: TheorySolveStats


@dataclass(frozen=True)
class _FrontierNode:
    node_id: int
    depth: int
    state: PartialAssignment
    inherited_lower_bound: float


@dataclass(frozen=True)
class _ProbeEvaluation:
    probe: MapsProbeResult
    bound: DualLowerBound


@dataclass(frozen=True)
class _LiteralRecord:
    parent_index: int
    event_index: int
    option_index: int
    state: PartialAssignment
    compiled: CompiledWitnessProbe


@dataclass(frozen=True)
class _CertificateSummary:
    status: MapsStatus
    certified: bool
    numerical_conflict: bool
    shifted_support: float
    corrected_support: float
    control_minimum: float
    support_tolerance: float
    roundoff_bound: float
    adjoint_residual: float
    bound_domain_violation: float
    ray_shape: tuple[int, int]
    ray_entries: tuple[tuple[int, int, float], ...]


def _host_float(value) -> float:
    return float(np.asarray(jax.device_get(value)))


def _host_bool(value) -> bool:
    return bool(np.asarray(jax.device_get(value)))


def _maps_status(result: MapsResult) -> MapsStatus:
    return MapsStatus(int(np.asarray(jax.device_get(result.status))))


def _sparse_ray(ray) -> tuple[tuple[int, int, float], ...]:
    value = np.asarray(jax.device_get(ray), dtype=np.float64)
    return tuple(
        (int(stage), int(row), float(value[stage, row]))
        for stage, row in np.argwhere(value != 0.0)
    )


class _ProbeRuntime:
    def __init__(
        self,
        base: BaseQP,
        task: EventGraphTask,
        basis: WitnessProbeBasis,
        config: TheorySolverConfig,
        counters: dict[str, int],
    ) -> None:
        self.base = base
        self.config = config
        self.counters = counters
        groups = tuple(
            tuple(choice.rows for choice in group)
            for group in basis.event_groups
        )
        self.metric = build_group_gershgorin_envelope(
            basis.mandatory_rows,
            groups,
            base=base,
        )
        self.factor = build_metric_factor(base, self.metric, rho=config.rho)
        self.dual_factor = build_metric_factor(base, zero_metric(base), rho=1.0)
        self.strong_convexity = conservative_stage_strong_convexity(base)
        if task.control_limit:
            limit = jnp.asarray(task.control_limit, dtype=base.Q.dtype)
            control_lower = -jnp.tile(limit[None], (task.horizon, 1))
            control_upper = jnp.tile(limit[None], (task.horizon, 1))
        else:
            control_lower = None
            control_upper = None
        self.probe_kernel = build_maps_probe_batch_kernel(
            config.maps,
            iteration_limit=config.probe_iterations,
            certificate_warmup=config.certificate_warmup,
            certificate_frequency=config.certificate_frequency,
            eps_infeas=config.eps_infeas,
            control_lower=control_lower,
            control_upper=control_upper,
        )
        self.bound_kernel = build_dual_bound_batch_kernel()

    def solve(self, rows: tuple[NodeRows, ...]) -> tuple[_ProbeEvaluation, ...]:
        if not rows:
            return ()
        output: list[_ProbeEvaluation] = []
        page_size = self.config.page_size
        for start in range(0, len(rows), page_size):
            page = list(rows[start:start + page_size])
            actual = len(page)
            page.extend([page[-1]] * (page_size - actual))
            batched_rows = stack_nodes(page)
            solved = self.probe_kernel(
                self.base,
                batched_rows,
                self.metric,
                self.factor,
            )
            bounds = self.bound_kernel(
                self.base,
                batched_rows,
                self.factor.rho * solved.result.y,
                self.dual_factor,
                self.strong_convexity,
            )
            jax.block_until_ready(bounds.value)
            self.counters["gpu_batches"] += 1
            self.counters["gpu_lanes"] += actual
            self.counters["padded_lanes"] += page_size - actual
            for index in range(actual):
                probe = jax.tree.map(lambda value: value[index], solved)
                bound = jax.tree.map(lambda value: value[index], bounds)
                output.append(_ProbeEvaluation(probe, bound))
        return tuple(output)

    def solve_certificates(
        self,
        rows: tuple[NodeRows, ...],
    ) -> tuple[_CertificateSummary, ...]:
        """Run probe pages without the extra dual-bound solve or trajectory copies."""
        if not rows:
            return ()
        output: list[_CertificateSummary] = []
        page_size = self.config.page_size
        for start in range(0, len(rows), page_size):
            page = list(rows[start:start + page_size])
            actual = len(page)
            page.extend([page[-1]] * (page_size - actual))
            solved = self.probe_kernel(
                self.base,
                stack_nodes(page),
                self.metric,
                self.factor,
            )
            metadata = jax.device_get(
                (
                    solved.result.status,
                    solved.certificate.certified,
                    solved.numerical_conflict,
                    solved.certificate.shifted_support,
                    solved.certificate.corrected_support,
                    solved.certificate.control_minimum,
                    solved.certificate.support_tolerance,
                    solved.certificate.roundoff_bound,
                    solved.certificate.adjoint_residual_inf,
                    solved.certificate.bound_domain_violation,
                )
            )
            (
                status,
                certified,
                numerical_conflict,
                support,
                corrected_support,
                control_minimum,
                support_tolerance,
                roundoff_bound,
                adjoint,
                bound_violation,
            ) = (
                np.asarray(value) for value in metadata
            )
            self.counters["gpu_batches"] += 1
            self.counters["gpu_lanes"] += actual
            self.counters["padded_lanes"] += page_size - actual
            output.extend(
                _CertificateSummary(
                    MapsStatus(int(status[index])),
                    bool(certified[index]),
                    bool(numerical_conflict[index]),
                    float(support[index]),
                    float(corrected_support[index]),
                    float(control_minimum[index]),
                    float(support_tolerance[index]),
                    float(roundoff_bound[index]),
                    float(adjoint[index]),
                    float(bound_violation[index]),
                    tuple(int(item) for item in solved.certificate.ray.shape[-2:]),
                    _sparse_ray(solved.certificate.ray[index])
                    if bool(certified[index])
                    else (),
                )
                for index in range(actual)
            )
        return tuple(output)

    def polish(
        self,
        rows: NodeRows,
        warm_start: MapsResult,
    ) -> _ProbeEvaluation:
        polished = exact_polish(
            self.config.maps,
            self.base,
            rows,
            warm_start,
            rho=self.config.rho,
        )
        bound = evaluate_dual_lower_bound(
            self.base,
            rows,
            self.config.rho * polished.y,
            self.dual_factor,
            self.strong_convexity,
        )
        jax.block_until_ready(bound.value)
        certificate = verify_box_farkas_ray(
            self.base.A,
            self.base.B,
            rows.C,
            rows.D,
            self.base.c,
            rows.lb,
            rows.ub,
            jnp.zeros_like(rows.lb),
            atol=self.config.eps_infeas,
            rtol=self.config.eps_infeas,
        )
        return _ProbeEvaluation(
            MapsProbeResult(
                polished,
                certificate,
                jnp.asarray(False),
            ),
            bound,
        )


def _is_certified_infeasible(evaluation: _ProbeEvaluation) -> bool:
    return (
        _maps_status(evaluation.probe.result) == MapsStatus.QP_INFEASIBLE
        and _host_bool(evaluation.probe.certificate.certified)
        and not _host_bool(evaluation.probe.numerical_conflict)
    )


def _summary_is_certified_infeasible(summary: _CertificateSummary) -> bool:
    return (
        summary.status == MapsStatus.QP_INFEASIBLE
        and summary.certified
        and not summary.numerical_conflict
    )


def _valid_lower_bound(evaluation: _ProbeEvaluation) -> float | None:
    if not _host_bool(evaluation.bound.valid):
        return None
    value = _host_float(evaluation.bound.value)
    return value if np.isfinite(value) else None


def _gap_closed(objective: float, lower_bound: float, tolerance: float) -> bool:
    allowance = tolerance * max(1.0, abs(objective))
    gap = objective - lower_bound
    return -allowance <= gap <= allowance


def _conflict_from_evaluation(
    source: str,
    context: PartialAssignment,
    assumptions: tuple[EventAssignment, ...],
    rejected: EventAssignment | None,
    evaluation: _ProbeEvaluation,
) -> TheoryConflict:
    certificate = evaluation.probe.certificate
    return TheoryConflict(
        source=source,
        context_masks=context.allowed_masks,
        assumptions=assumptions,
        rejected=rejected,
        shifted_support=_host_float(certificate.shifted_support),
        corrected_support=_host_float(certificate.corrected_support),
        control_minimum=_host_float(certificate.control_minimum),
        support_tolerance=_host_float(certificate.support_tolerance),
        roundoff_bound=_host_float(certificate.roundoff_bound),
        adjoint_residual=_host_float(certificate.adjoint_residual_inf),
        bound_domain_violation=_host_float(certificate.bound_domain_violation),
        ray_shape=tuple(int(item) for item in certificate.ray.shape),
        ray_entries=_sparse_ray(certificate.ray),
    )


def _conflict_from_summary(
    context: PartialAssignment,
    assumptions: tuple[EventAssignment, ...],
    rejected: EventAssignment,
    summary: _CertificateSummary,
) -> TheoryConflict:
    return TheoryConflict(
        source="literal-farkas",
        context_masks=context.allowed_masks,
        assumptions=assumptions,
        rejected=rejected,
        shifted_support=summary.shifted_support,
        corrected_support=summary.corrected_support,
        control_minimum=summary.control_minimum,
        support_tolerance=summary.support_tolerance,
        roundoff_bound=summary.roundoff_bound,
        adjoint_residual=summary.adjoint_residual,
        bound_domain_violation=summary.bound_domain_violation,
        ray_shape=summary.ray_shape,
        ray_entries=summary.ray_entries,
    )


def _literal_event_indices(
    state: PartialAssignment,
    limit: int,
) -> tuple[int, ...]:
    candidates = sorted(
        (
            (mask.bit_count(), event_index)
            for event_index, mask in enumerate(state.allowed_masks)
            if mask.bit_count() > 1
        )
    )
    return tuple(event_index for _, event_index in candidates[:limit])


def _filter_literal_domains(
    task: EventGraphTask,
    model: EventDomainModel,
    basis: WitnessProbeBasis,
    nodes: list[_FrontierNode | None],
    runtime: _ProbeRuntime,
    config: TheorySolverConfig,
    counters: dict[str, int],
    conflicts: list[TheoryConflict],
) -> None:
    for _ in range(config.literal_probe_rounds):
        removed_any = False
        probe_serial = 0
        records: list[_LiteralRecord] = []
        pending_masks = [
            None if node is None else list(node.state.allowed_masks)
            for node in nodes
        ]

        def flush_records() -> None:
            nonlocal removed_any
            if not records:
                return
            counters["literal_probes"] += len(records)
            summaries = runtime.solve_certificates(
                tuple(record.compiled.rows for record in records)
            )
            for record, summary in zip(records, summaries):
                if not _summary_is_certified_infeasible(summary):
                    continue
                masks = pending_masks[record.parent_index]
                if masks is None:
                    continue
                bit = 1 << record.option_index
                if not masks[record.event_index] & bit:
                    continue
                masks[record.event_index] &= ~bit
                rejected = model.options[record.event_index][record.option_index]
                assumptions = singleton_assignments(model, record.state)
                parent = nodes[record.parent_index]
                assert parent is not None
                conflicts.append(
                    _conflict_from_summary(
                        parent.state,
                        assumptions,
                        rejected,
                        summary,
                    )
                )
                counters["literal_cuts"] += 1
                removed_any = True
            records.clear()

        for parent_index, node in enumerate(nodes):
            if node is None:
                continue
            for event_index in _literal_event_indices(
                node.state,
                config.literal_events_per_round,
            ):
                for option_index in range(len(model.options[event_index])):
                    if not node.state.allowed_masks[event_index] & (1 << option_index):
                        continue
                    propagation = propagate_domains(
                        model,
                        node.state,
                        DomainProbe(event_index, 1 << option_index),
                    )
                    if propagation.conflict:
                        assert pending_masks[parent_index] is not None
                        pending_masks[parent_index][event_index] &= ~(1 << option_index)
                        counters["logical_conflicts"] += 1
                        removed_any = True
                        continue
                    assignments = singleton_assignments(model, propagation.state)
                    compiled = compile_witness_probe(
                        task,
                        basis,
                        assignments,
                        probe_id=probe_serial,
                    )
                    probe_serial += 1
                    records.append(
                        _LiteralRecord(
                            parent_index,
                            event_index,
                            option_index,
                            propagation.state,
                            compiled,
                        )
                    )
                    if len(records) == config.page_size:
                        flush_records()
        flush_records()

        for parent_index, node in enumerate(nodes):
            if node is None:
                continue
            masks = pending_masks[parent_index]
            assert masks is not None
            propagation = propagate_domains(
                model,
                PartialAssignment(tuple(masks)),
            )
            if propagation.conflict:
                counters["logical_conflicts"] += 1
                nodes[parent_index] = None
            else:
                nodes[parent_index] = _FrontierNode(
                    node.node_id,
                    node.depth,
                    propagation.state,
                    node.inherited_lower_bound,
                )
        if not removed_any:
            break


def _validate_leaf_candidate(
    task: EventGraphTask,
    base: BaseQP,
    rows: NodeRows,
    result: MapsResult,
    tolerance: float,
) -> TrajectoryValidation | None:
    if _maps_status(result) != MapsStatus.QP_CONVERGED:
        return None
    qp_validation = validate_qp_result(base, rows, result, tolerance=tolerance)
    if not qp_validation.valid:
        return None
    validation = validate_trajectory(
        task,
        np.asarray(jax.device_get(result.x)),
        np.asarray(jax.device_get(result.u)),
        base,
        tolerance=tolerance,
    )
    return validation if validation.valid else None


def solve_event_stl_miqp(
    base: BaseQP,
    task: EventGraphTask,
    config: TheorySolverConfig | None = None,
) -> TheorySolveResult:
    """Solve the event-graph STL MIQP with exact logic branching and GPU probes.

    This first exact fragment covers temporal witnesses, target alternatives,
    precedence, dwell, always, and the restricted strong-until operator.  The
    current obstacle-route generator is heuristic, so obstacle disjunctions are
    deliberately rejected instead of being included in an exactness claim.
    """
    config = TheorySolverConfig() if config is None else config
    if task.obstacles:
        raise ValueError(
            "exact event-STL solver does not yet cover obstacle-face disjunctions"
        )
    validate_base_qp(base)
    started = time.perf_counter()
    counters = {
        "nodes_created": 1,
        "nodes_processed": 0,
        "logical_conflicts": 0,
        "certificate_prunes": 0,
        "bound_prunes": 0,
        "literal_probes": 0,
        "literal_cuts": 0,
        "leaf_attempts": 0,
        "validated_leaves": 0,
        "numerical_conflicts": 0,
        "gpu_batches": 0,
        "gpu_lanes": 0,
        "padded_lanes": 0,
    }
    conflicts: list[TheoryConflict] = []
    model = build_event_domain_model(task)
    root = propagate_domains(model, root_assignment(model))
    if root.conflict:
        elapsed_ms = 1e3 * (time.perf_counter() - started)
        stats = TheorySolveStats(
            **counters,
            unresolved_leaves=0,
            elapsed_ms=elapsed_ms,
        )
        return TheorySolveResult(
            TheorySolveStatus.INFEASIBLE,
            np.inf,
            np.inf,
            0.0,
            (),
            None,
            None,
            (),
            stats,
        )

    basis = compile_witness_probe_basis(base, task)
    runtime = _ProbeRuntime(base, task, basis, config, counters)
    frontier: list[tuple[float, int, _FrontierNode]] = []
    serial = 0
    root_node = _FrontierNode(0, 0, root.state, -np.inf)
    heappush(frontier, (-np.inf, serial, root_node))
    next_node_id = 1
    incumbent_objective = np.inf
    incumbent_assignments: tuple[EventAssignment, ...] = ()
    incumbent_result: MapsResult | None = None
    incumbent_validation: TrajectoryValidation | None = None
    unresolved: list[float] = []
    closed_partition_bounds: list[float] = []

    while frontier and counters["nodes_processed"] < config.max_nodes:
        page: list[_FrontierNode | None] = []
        remaining_capacity = config.max_nodes - counters["nodes_processed"]
        while frontier and len(page) < min(config.page_size, remaining_capacity):
            _, _, node = heappop(frontier)
            page.append(node)

        _filter_literal_domains(
            task,
            model,
            basis,
            page,
            runtime,
            config,
            counters,
            conflicts,
        )
        active_nodes = [node for node in page if node is not None]
        compiled = tuple(
            compile_witness_probe(
                task,
                basis,
                singleton_assignments(model, node.state),
                probe_id=node.node_id,
            )
            for node in active_nodes
        )
        evaluations = runtime.solve(tuple(item.rows for item in compiled))

        for node, item, evaluation in zip(active_nodes, compiled, evaluations):
            counters["nodes_processed"] += 1
            assumptions = singleton_assignments(model, node.state)
            if _is_certified_infeasible(evaluation):
                counters["certificate_prunes"] += 1
                conflicts.append(
                    _conflict_from_evaluation(
                        "node-farkas",
                        node.state,
                        assumptions,
                        None,
                        evaluation,
                    )
                )
                continue

            numerical_bound = _valid_lower_bound(evaluation)
            node_lower_bound = node.inherited_lower_bound
            if numerical_bound is not None:
                node_lower_bound = max(node_lower_bound, numerical_bound)
            if (
                np.isfinite(incumbent_objective)
                and node_lower_bound
                >= incumbent_objective
                - config.objective_tolerance * max(1.0, abs(incumbent_objective))
            ):
                counters["bound_prunes"] += 1
                closed_partition_bounds.append(node_lower_bound)
                continue

            leaf = all(mask.bit_count() == 1 for mask in node.state.allowed_masks)
            if leaf:
                counters["leaf_attempts"] += 1
                candidate_evaluation = evaluation
                candidate = candidate_evaluation.probe.result
                validation = _validate_leaf_candidate(
                    task,
                    base,
                    item.rows,
                    candidate,
                    config.maps.original_tolerance,
                )
                candidate_bound = _valid_lower_bound(candidate_evaluation)
                if validation is None and config.use_exact_leaf_polish:
                    candidate_evaluation = runtime.polish(item.rows, candidate)
                    candidate = candidate_evaluation.probe.result
                    validation = _validate_leaf_candidate(
                        task,
                        base,
                        item.rows,
                        candidate,
                        config.maps.original_tolerance,
                    )
                    candidate_bound = _valid_lower_bound(candidate_evaluation)
                if candidate_bound is not None:
                    node_lower_bound = max(node_lower_bound, candidate_bound)
                objective_upper = np.inf
                if validation is not None:
                    counters["validated_leaves"] += 1
                    objective_error = _host_float(
                        quadratic_objective_roundoff_bound(
                            base,
                            candidate.x,
                            candidate.u,
                        )
                    )
                    objective_upper = _host_float(candidate.objective) + objective_error
                    if objective_upper < incumbent_objective:
                        incumbent_objective = objective_upper
                        incumbent_assignments = singleton_assignments(
                            model,
                            node.state,
                        )
                        incumbent_result = candidate._replace(
                            status=jnp.asarray(
                                MapsStatus.VALIDATED_FEASIBLE,
                                dtype=jnp.int32,
                            )
                        )
                        incumbent_validation = validation
                if (
                    validation is None
                    or not np.isfinite(objective_upper)
                    or not np.isfinite(node_lower_bound)
                ):
                    unresolved.append(node_lower_bound)
                else:
                    allowance = config.objective_tolerance * max(
                        1.0,
                        abs(objective_upper),
                    )
                    if node_lower_bound > objective_upper + allowance:
                        counters["numerical_conflicts"] += 1
                        unresolved.append(-np.inf)
                    elif _gap_closed(
                        objective_upper,
                        node_lower_bound,
                        config.objective_tolerance,
                    ):
                        closed_partition_bounds.append(node_lower_bound)
                    else:
                        unresolved.append(node_lower_bound)
                continue

            left_probe, right_probe = partition_domain(model, node.state)
            for branch_probe in (left_probe, right_probe):
                propagation = propagate_domains(model, node.state, branch_probe)
                if propagation.conflict:
                    counters["logical_conflicts"] += 1
                    continue
                child = _FrontierNode(
                    next_node_id,
                    node.depth + 1,
                    propagation.state,
                    node_lower_bound,
                )
                next_node_id += 1
                counters["nodes_created"] += 1
                serial += 1
                heappush(
                    frontier,
                    (child.inherited_lower_bound, serial, child),
                )

    allowance = (
        config.objective_tolerance * max(1.0, abs(incumbent_objective))
        if np.isfinite(incumbent_objective)
        else 0.0
    )
    if np.isfinite(incumbent_objective):
        still_unresolved: list[float] = []
        for bound in unresolved:
            if np.isfinite(bound) and bound >= incumbent_objective - allowance:
                closed_partition_bounds.append(bound)
            else:
                still_unresolved.append(bound)
        unresolved = still_unresolved
    open_bounds: list[float] = []
    for _, _, node in frontier:
        bound = node.inherited_lower_bound
        if (
            np.isfinite(incumbent_objective)
            and bound >= incumbent_objective - allowance
        ):
            closed_partition_bounds.append(bound)
        else:
            open_bounds.append(bound)
    remaining_bounds = open_bounds + unresolved
    partition_bounds = closed_partition_bounds + remaining_bounds
    hit_node_limit = bool(open_bounds)
    if not remaining_bounds:
        if np.isfinite(incumbent_objective):
            raw_lower_bound = min(partition_bounds)
            raw_gap = incumbent_objective - raw_lower_bound
            if -allowance <= raw_gap <= allowance:
                status = TheorySolveStatus.OPTIMAL_TOLERANCE
            else:
                status = TheorySolveStatus.NUMERICAL_UNKNOWN
                counters["numerical_conflicts"] += 1
            global_lower_bound = min(raw_lower_bound, incumbent_objective)
        else:
            status = TheorySolveStatus.INFEASIBLE
            global_lower_bound = np.inf
    elif hit_node_limit:
        status = TheorySolveStatus.NODE_LIMIT
        global_lower_bound = min(partition_bounds)
    else:
        status = TheorySolveStatus.NUMERICAL_UNKNOWN
        global_lower_bound = min(partition_bounds)

    if np.isfinite(incumbent_objective):
        global_lower_bound = min(global_lower_bound, incumbent_objective)
    if np.isfinite(incumbent_objective) and np.isfinite(global_lower_bound):
        relative_gap = max(0.0, incumbent_objective - global_lower_bound) / max(
            1.0,
            abs(incumbent_objective),
        )
    elif status == TheorySolveStatus.INFEASIBLE:
        relative_gap = 0.0
    else:
        relative_gap = np.inf
    elapsed_ms = 1e3 * (time.perf_counter() - started)
    stats = TheorySolveStats(
        **counters,
        unresolved_leaves=len(unresolved),
        elapsed_ms=elapsed_ms,
    )
    return TheorySolveResult(
        status=status,
        objective=incumbent_objective,
        lower_bound=global_lower_bound,
        relative_gap=relative_gap,
        assignments=incumbent_assignments,
        trajectory=incumbent_result,
        validation=incumbent_validation,
        conflicts=tuple(conflicts),
        stats=stats,
    )

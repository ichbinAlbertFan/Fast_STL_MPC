from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import IntEnum
from functools import lru_cache
from heapq import heapify, heappop, heappush
import hashlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from .admm_tvlqr import MetricFactor, verify_box_farkas_ray
from .maps_rss import (
    BaseQP,
    MapsConfig,
    MapsProbeCandidate,
    MapsProbeResult,
    MapsResult,
    MapsState,
    MapsStatus,
    MetricBlocks,
    NodeRows,
    NumericalFactorError,
    build_dual_bound_batch_kernel,
    build_exact_polish_metric_factor_batch_kernel,
    build_group_gershgorin_envelope,
    build_maps_batch_kernel,
    build_maps_heterogeneous_batch_kernel,
    build_maps_probe_candidate_batch_kernel,
    build_maps_probe_batch_kernel,
    build_metric_factor,
    conservative_stage_strong_convexity,
    evaluate_dual_lower_bound,
    exact_gram_metric,
    initialize_maps_state,
    original_candidate_scores,
    quadratic_objective,
    quadratic_objective_roundoff_bound,
    stack_nodes,
    validate_base_qp,
    validate_qp_result,
    zero_metric,
)
from .stl_event_graph import (
    CompiledSchedule,
    CompiledWitnessProbe,
    EventAssignment,
    EventGraphTask,
    ObstacleFaceAssignment,
    ObstacleFace,
    PreparedWitnessRows,
    RouteSeed,
    TrajectoryValidation,
    WitnessNodeSelection,
    WitnessProbeBasis,
    assemble_witness_rows_batch,
    build_logic_group_envelope,
    compile_witness_probe,
    compile_witness_probe_basis,
    compile_schedule,
    normalize_witness_state_selection,
    prepare_witness_rows,
    produce_schedules,
    stack_witness_node_selections,
    validate_trajectory,
)
from .stl_theory import (
    DomainProbe,
    DomainPropagation,
    EventDomainModel,
    PartialAssignment,
    TheoryLiteral,
    build_event_domain_model,
    branch_domain,
    partition_domain,
    preferred_event_completion,
    propagate_domains,
    root_assignment,
    restrict_initial_obstacle_domains,
    restrict_reachable_domains,
    singleton_assignments,
    singleton_literals,
    singleton_obstacle_assignments,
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
    frontier_wave_size: int | None = None
    device_batch_size: int | None = None
    child_admission_budget: int | None = None
    adaptive_child_admission: bool = False
    prepared_node_rows: bool = True
    deterministic_bound_ordering: bool = False
    bound_order_quantum: float = 1e-4
    record_anytime_trace: bool = False
    anytime_trace_max_points: int = 8192
    record_proof_trace: bool = False
    proof_trace_max_points: int = 8192
    mixed_precision_probes: bool = False
    mixed_precision_polish: bool = False
    mixed_precision_polish_iterations: int | None = None
    max_nodes: int = 10_000
    probe_iterations: int = 160
    certificate_warmup: int = 8
    certificate_frequency: int = 4
    eps_infeas: float = 1e-7
    rho: float = 1.0
    literal_probe_rounds: int = 2
    literal_events_per_round: int = 1
    objective_tolerance: float = 1e-5
    objective_offset: float = 0.0
    use_exact_leaf_polish: bool = True
    require_continuous_obstacle_validation: bool = True
    accept_validated_max_iter_primals: bool = True
    primal_heuristic_attempts: int = 4
    primal_heuristic_candidates: int = 64
    route_primal_rescue_lanes: int = 0
    route_primal_rescue_iterations: int = 5000
    route_primal_rescue_rho: float = 100.0
    relaxation_completion_attempts: int = 64
    relaxation_completion_polish_attempts: int = 8
    relaxation_completion_max_unresolved_events: int = 0
    use_violation_branching: bool = True
    branch_partition_strategy: str = "adaptive"
    leaf_solver_tolerance: float = 1e-7
    leaf_polish_iterations: int = 800

    def __post_init__(self) -> None:
        integer_controls = (
            self.page_size,
            self.max_nodes,
            self.probe_iterations,
            self.certificate_warmup,
            self.certificate_frequency,
            self.literal_probe_rounds,
            self.literal_events_per_round,
            self.primal_heuristic_attempts,
            self.primal_heuristic_candidates,
            self.route_primal_rescue_lanes,
            self.route_primal_rescue_iterations,
            self.relaxation_completion_attempts,
            self.relaxation_completion_polish_attempts,
            self.relaxation_completion_max_unresolved_events,
            self.leaf_polish_iterations,
            self.anytime_trace_max_points,
            self.proof_trace_max_points,
        )
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in integer_controls
        ):
            raise TypeError("solver iteration and capacity controls must be integers")
        optional_integer_controls = (
            self.frontier_wave_size,
            self.device_batch_size,
            self.child_admission_budget,
            self.mixed_precision_polish_iterations,
        )
        if any(
            value is not None
            and (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
            )
            for value in optional_integer_controls
        ):
            raise TypeError("optional capacity and iteration controls must be integers")
        if self.page_size <= 0 or self.max_nodes <= 0 or self.probe_iterations <= 0:
            raise ValueError("page, node, and iteration limits must be positive")
        if self.anytime_trace_max_points < 4:
            raise ValueError("anytime_trace_max_points must be at least four")
        if self.proof_trace_max_points <= 0:
            raise ValueError("proof_trace_max_points must be positive")
        if any(
            value is not None and value <= 0 for value in optional_integer_controls
        ):
            raise ValueError("optional capacity and iteration controls must be positive")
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
        if (
            self.primal_heuristic_attempts < 0
            or self.primal_heuristic_candidates < 0
            or self.route_primal_rescue_lanes < 0
            or self.route_primal_rescue_iterations <= 0
            or self.relaxation_completion_attempts < 0
            or self.relaxation_completion_polish_attempts < 0
            or self.relaxation_completion_max_unresolved_events < 0
            or self.leaf_polish_iterations <= 0
        ):
            raise ValueError(
                "primal/completion heuristic and leaf polish limits are invalid"
            )
        if self.route_primal_rescue_lanes > self.primal_heuristic_candidates:
            raise ValueError(
                "route_primal_rescue_lanes cannot exceed "
                "primal_heuristic_candidates"
            )
        if (
            isinstance(self.route_primal_rescue_rho, (bool, np.bool_))
            or not isinstance(
                self.route_primal_rescue_rho,
                (int, float, np.integer, np.floating),
            )
        ):
            raise TypeError("route_primal_rescue_rho must be numeric")
        if (
            not np.isfinite(self.route_primal_rescue_rho)
            or self.route_primal_rescue_rho <= 0.0
        ):
            raise ValueError("route_primal_rescue_rho must be finite and positive")
        if (
            not np.isfinite(self.leaf_solver_tolerance)
            or self.leaf_solver_tolerance <= 0.0
        ):
            raise ValueError("leaf_solver_tolerance must be finite and positive")
        if not np.isfinite(self.objective_tolerance) or self.objective_tolerance <= 0.0:
            raise ValueError("objective_tolerance must be finite and positive")
        if not np.isfinite(self.objective_offset):
            raise ValueError("objective_offset must be finite")
        if (
            isinstance(self.bound_order_quantum, (bool, np.bool_))
            or not isinstance(
                self.bound_order_quantum,
                (int, float, np.integer, np.floating),
            )
        ):
            raise TypeError("bound_order_quantum must be numeric")
        if (
            not np.isfinite(self.bound_order_quantum)
            or self.bound_order_quantum <= 0.0
        ):
            raise ValueError("bound_order_quantum must be finite and positive")
        if not isinstance(self.mixed_precision_probes, (bool, np.bool_)):
            raise TypeError("mixed_precision_probes must be boolean")
        if not isinstance(self.mixed_precision_polish, (bool, np.bool_)):
            raise TypeError("mixed_precision_polish must be boolean")
        if not isinstance(self.prepared_node_rows, (bool, np.bool_)):
            raise TypeError("prepared_node_rows must be boolean")
        if not isinstance(self.adaptive_child_admission, (bool, np.bool_)):
            raise TypeError("adaptive_child_admission must be boolean")
        if not isinstance(self.deterministic_bound_ordering, (bool, np.bool_)):
            raise TypeError("deterministic_bound_ordering must be boolean")
        if not isinstance(self.record_anytime_trace, (bool, np.bool_)):
            raise TypeError("record_anytime_trace must be boolean")
        if not isinstance(self.record_proof_trace, (bool, np.bool_)):
            raise TypeError("record_proof_trace must be boolean")
        if not isinstance(self.branch_partition_strategy, str):
            raise TypeError("branch_partition_strategy must be a string")
        if self.branch_partition_strategy not in (
            "categorical",
            "balanced",
            "guided",
            "hybrid",
            "adaptive",
        ):
            raise ValueError(
                "branch_partition_strategy must be categorical, balanced, "
                "guided, hybrid, or adaptive"
            )
        if not isinstance(
            self.accept_validated_max_iter_primals,
            (bool, np.bool_),
        ):
            raise TypeError(
                "accept_validated_max_iter_primals must be boolean"
            )
        if (
            self.mixed_precision_polish_iterations is not None
            and self.mixed_precision_polish_iterations
            > self.full_polish_iterations
        ):
            raise ValueError(
                "mixed_precision_polish_iterations cannot exceed full polish limit"
            )

    @property
    def full_polish_iterations(self) -> int:
        return max(self.maps.polish_iterations, self.leaf_polish_iterations)

    @property
    def effective_mixed_precision_polish_iterations(self) -> int:
        return (
            self.full_polish_iterations
            if self.mixed_precision_polish_iterations is None
            else self.mixed_precision_polish_iterations
        )

    @property
    def effective_frontier_wave_size(self) -> int:
        return (
            self.page_size
            if self.frontier_wave_size is None
            else self.frontier_wave_size
        )

    @property
    def effective_device_batch_size(self) -> int:
        return (
            self.page_size
            if self.device_batch_size is None
            else self.device_batch_size
        )

    @property
    def effective_node_batch_size(self) -> int:
        return min(
            self.effective_frontier_wave_size,
            self.effective_device_batch_size,
        )

    @property
    def effective_child_admission_budget(self) -> int:
        return (
            self.effective_frontier_wave_size
            if self.child_admission_budget is None
            else self.child_admission_budget
        )

    @property
    def effective_bound_order_quantum(self) -> float | None:
        return (
            self.bound_order_quantum
            if self.deterministic_bound_ordering
            else None
        )


@dataclass(frozen=True)
class TheoryConflict:
    source: str
    context_masks: tuple[int, ...]
    assumptions: tuple[TheoryLiteral, ...]
    rejected: TheoryLiteral | None
    nogood: tuple[tuple[int, int], ...]
    verifier_version: str
    problem_fingerprint: str
    eps_infeas: float
    dtype: str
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
    strong_branch_bound_probes: int
    strong_branch_groups: int
    strong_branch_bound_prunes: int
    farkas_core_literals_removed: int
    learned_nogoods: int
    nogood_unit_cuts: int
    nogood_conflicts: int
    primal_heuristic_attempts: int
    primal_heuristic_successes: int
    primal_guide_polishes: int
    primal_leaf_polishes: int
    primal_screen_candidates: int
    primal_screen_batches: int
    relaxation_completion_attempts: int
    relaxation_completion_polishes: int
    relaxation_completion_successes: int
    relaxation_completion_closures: int
    violation_branch_choices: int
    leaf_attempts: int
    validated_leaves: int
    unresolved_leaves: int
    numerical_conflicts: int
    probe_batches: int
    probe_lanes: int
    prepared_batches: int
    prepared_lanes: int
    padded_lanes: int
    materialization_replays: int
    probe_metadata_transfers: int
    fp32_candidate_batches: int
    fp32_candidate_lanes: int
    fp64_bound_verifications: int
    fp64_certificate_verifications: int
    fp64_probe_recoveries: int
    exact_polish_batches: int
    exact_polish_lanes: int
    fp32_polish_batches: int
    fp32_polish_lanes: int
    fp32_polish_accepted_lanes: int
    fp32_polish_factor_failures: int
    fp32_polish_numerical_rejections: int
    fp32_polish_primal_rejections: int
    fp32_polish_bound_rejections: int
    fp64_polish_recovery_batches: int
    fp64_polish_recoveries: int
    frontier_waves: int
    max_frontier_size: int
    max_wave_nodes: int
    branch_bundles_created: int
    deferred_child_admissions: int
    max_deferred_children: int
    adaptive_partition_switches: int
    compacted_branch_bundles: int
    compacted_deferred_children: int
    admission_budget_increases: int
    admission_budget_decreases: int
    min_child_admission_budget: int
    max_child_admission_budget: int
    numerical_nodes_parked: int
    numerical_nodes_with_valid_bounds: int
    setup_ms: float
    search_host_ms: float
    probe_device_ms: float
    probe_metadata_transfer_ms: float
    polish_refinement_ms: float
    validation_host_ms: float
    elapsed_ms: float
    first_valid_incumbent_ms: float | None = None
    first_valid_incumbent_search_ms: float | None = None
    first_valid_incumbent_nodes: int | None = None
    incumbent_updates: int = 0
    anytime_trace_points: int = 0
    anytime_trace_truncated: bool = False
    route_primal_rescue_batches: int = 0
    route_primal_rescue_lanes: int = 0
    route_primal_rescue_validated_max_iter: int = 0
    route_primal_rescue_successes: int = 0
    relaxation_completion_validated_max_iter: int = 0


@dataclass(frozen=True)
class TheoryAnytimePoint:
    sequence: int
    event: str
    incumbent_source: str | None
    elapsed_ms: float
    search_elapsed_ms: float | None
    frontier_wave: int
    nodes_processed: int
    frontier_size: int
    incumbent_updates: int
    objective: float
    lower_bound: float
    relative_gap: float
    wave_page_nodes: int
    active_nodes: int
    deferred_children: int
    admission_budget: int
    next_admission_budget: int
    numerical_parked_delta: int
    numerical_parked_total: int
    fp64_recovery_delta: int
    fp64_recovery_total: int
    unresolved_count: int
    closed_count: int


@dataclass(frozen=True)
class TheoryAnytimeTrace:
    points: tuple[TheoryAnytimePoint, ...]
    truncated: bool
    max_points: int


@dataclass(frozen=True)
class TheoryProofBranchPoint:
    sequence: int
    frontier_wave: int
    node_id: int
    depth: int
    unresolved_event_groups: int
    unresolved_obstacle_groups: int
    remaining_options: int
    inherited_lower_bound: float
    qp_status: MapsStatus
    qp_lower_bound: float | None
    partition_lower_bound: float
    branch_source: str
    partition_strategy: str
    primal_dive: bool
    branch_group: int
    branch_group_kind: str
    branch_option_count: int
    strong_bound_options: int
    strong_qp_converged: int
    strong_max_iter: int
    child_bound_min: float
    child_bound_median: float
    child_bound_max: float
    child_bound_prunes: int


@dataclass(frozen=True)
class TheoryProofWavePoint:
    frontier_wave: int
    partition_strategy: str
    nodes_processed: int
    frontier_size: int
    lower_bound: float
    lower_bound_source: str
    source_node_id: int | None
    source_depth: int | None
    source_remaining_options: int | None
    source_bundle_children: int
    node_qp_converged: int
    node_max_iter: int
    node_other_status: int
    node_valid_bounds: int
    branch_points: int
    zero_partition_lift_branches: int
    strong_bound_probes_delta: int
    strong_bound_prunes_delta: int
    bound_prunes_delta: int
    deferred_children: int


@dataclass(frozen=True)
class TheoryProofTrace:
    branches: tuple[TheoryProofBranchPoint, ...]
    waves: tuple[TheoryProofWavePoint, ...]
    truncated: bool
    max_points: int


@dataclass(frozen=True)
class TheorySolveResult:
    status: TheorySolveStatus
    objective: float
    lower_bound: float
    relative_gap: float
    assignments: tuple[EventAssignment, ...]
    obstacle_assignments: tuple[ObstacleFaceAssignment, ...]
    trajectory: MapsResult | None
    validation: TrajectoryValidation | None
    conflicts: tuple[TheoryConflict, ...]
    stats: TheorySolveStats
    anytime_trace: TheoryAnytimeTrace | None = None
    proof_trace: TheoryProofTrace | None = None


@dataclass(frozen=True)
class _PreparedRuntimeTemplates:
    metric: MetricBlocks
    factor: MetricFactor
    dual_factor: MetricFactor
    strong_convexity: object
    candidate_metric: MetricBlocks | None
    candidate_factor: MetricFactor | None
    mixed_precision_available: bool


@dataclass(frozen=True)
class _FrontierNode:
    node_id: int
    depth: int
    state: PartialAssignment
    inherited_lower_bound: float
    primal_dive: bool = False


@dataclass(frozen=True)
class _DeferredBranch:
    probe: DomainProbe
    inherited_lower_bound: float
    primal_dive: bool = False


@dataclass(frozen=True)
class _BranchBundle:
    """Categorical child partitions awaiting controlled frontier admission."""

    parent_node_id: int
    child_depth: int
    state: PartialAssignment
    branches: tuple[_DeferredBranch, ...]

    def __post_init__(self) -> None:
        if not self.branches:
            raise ValueError("a branch bundle requires at least one child")

    @property
    def inherited_lower_bound(self) -> float:
        # Bucket ordering may place a nonminimal raw child first.
        return min(branch.inherited_lower_bound for branch in self.branches)

    def admit_one(self) -> tuple[_DeferredBranch, _BranchBundle | None]:
        branch = self.branches[0]
        remaining = self.branches[1:]
        continuation = (
            _BranchBundle(
                self.parent_node_id,
                self.child_depth,
                self.state,
                remaining,
            )
            if remaining
            else None
        )
        return branch, continuation


_FrontierPayload = _FrontierNode | _BranchBundle
_BoundOrderKey = tuple[int, float | int]
_FrontierHeapItem = tuple[_BoundOrderKey, int, _FrontierPayload]


def _bound_order_key(
    lower_bound: float,
    quantum: float | None,
) -> _BoundOrderKey:
    """Return a total ordering key without changing the certified bound."""
    if np.isnan(lower_bound):
        return (3, 0)
    if lower_bound == -np.inf:
        return (0, 0)
    if lower_bound == np.inf:
        return (2, 0)
    if quantum is None:
        return (1, lower_bound)
    return (1, int(np.floor(lower_bound / quantum)))


def _frontier_heap_item(
    entry: _FrontierPayload,
    serial: int,
    quantum: float | None,
) -> _FrontierHeapItem:
    return (
        _bound_order_key(entry.inherited_lower_bound, quantum),
        serial,
        entry,
    )


def _ordered_deferred_branches(
    branches: list[_DeferredBranch],
    quantum: float | None,
) -> tuple[_DeferredBranch, ...]:
    return tuple(
        sorted(
            branches,
            key=lambda branch: (
                _bound_order_key(branch.inherited_lower_bound, quantum),
                not branch.primal_dive,
                branch.probe.event_index,
                branch.probe.keep_mask,
            ),
        )
    )


def _compact_branch_bundle(bundle: _BranchBundle) -> _BranchBundle:
    if len(bundle.branches) <= 2:
        return bundle
    group_indices = {
        branch.probe.event_index for branch in bundle.branches
    }
    if len(group_indices) != 1:
        raise ValueError("a branch bundle cannot mix logical groups")
    midpoint = len(bundle.branches) // 2
    partitions = (bundle.branches[:midpoint], bundle.branches[midpoint:])
    compacted: list[_DeferredBranch] = []
    full_mask = 0
    for branches in partitions:
        keep_mask = 0
        for branch in branches:
            if keep_mask & branch.probe.keep_mask:
                raise ValueError("branch bundle alternatives must be disjoint")
            keep_mask |= branch.probe.keep_mask
        if full_mask & keep_mask:
            raise ValueError("compacted branch partitions must be disjoint")
        full_mask |= keep_mask
        compacted.append(
            _DeferredBranch(
                DomainProbe(branches[0].probe.event_index, keep_mask),
                min(branch.inherited_lower_bound for branch in branches),
                any(branch.primal_dive for branch in branches),
            )
        )
    return _BranchBundle(
        bundle.parent_node_id,
        bundle.child_depth,
        bundle.state,
        tuple(compacted),
    )


def _compact_frontier_branch_bundles(
    frontier: list[_FrontierHeapItem],
    order_quantum: float | None,
) -> tuple[int, int]:
    compacted_bundles = 0
    removed_children = 0
    rebuilt: list[_FrontierHeapItem] = []
    for _, serial, entry in frontier:
        compacted_entry = (
            _compact_branch_bundle(entry)
            if isinstance(entry, _BranchBundle)
            else entry
        )
        if (
            isinstance(entry, _BranchBundle)
            and len(compacted_entry.branches) < len(entry.branches)
        ):
            compacted_bundles += 1
            removed_children += len(entry.branches) - len(compacted_entry.branches)
        rebuilt.append(
            _frontier_heap_item(compacted_entry, serial, order_quantum)
        )
    frontier[:] = rebuilt
    heapify(frontier)
    return compacted_bundles, removed_children


def _should_compact_categorical_frontier(
    *,
    frontier_waves: int,
    deferred_children: int,
    remaining_node_budget: int,
    wave_capacity: int,
    strong_probes: int,
    strong_prunes: int,
    wave_strong_probes: int,
    active_nodes: int,
    device_batch_size: int,
) -> bool:
    if frontier_waves < 2 or strong_probes <= 0 or active_nodes <= 0:
        return False
    backlog_exceeds_budget = deferred_children > min(
        remaining_node_budget,
        2 * wave_capacity,
    )
    unproductive_pruning = 100 * strong_prunes <= strong_probes
    one_batch_per_node = (
        wave_strong_probes <= active_nodes * device_batch_size
    )
    return (
        backlog_exceeds_budget
        and unproductive_pruning
        and one_batch_per_node
    )


def _next_child_admission_budget(
    current: int,
    hard_cap: int,
    wave_capacity: int,
    active_nodes: int,
    deferred_children: int,
    numerical_nodes_parked: int,
) -> int:
    """Apply conservative AIMD without dropping any deferred branch."""
    current = min(current, hard_cap)
    if numerical_nodes_parked > 0:
        return max(1, current // 2)
    if active_nodes < wave_capacity and deferred_children > 0:
        return min(hard_cap, current + 1)
    return current


@dataclass(frozen=True)
class _ProbeEvaluation:
    probe: MapsProbeResult | None
    status: MapsStatus
    certified: bool
    numerical_conflict: bool
    lower_bound: float | None


@dataclass(frozen=True)
class _ProbePage:
    rows: NodeRows
    actual: int

    def __post_init__(self) -> None:
        batch_size = int(self.rows.active.shape[0])
        if self.actual <= 0 or self.actual > batch_size:
            raise ValueError("probe page has an invalid lane count")


@dataclass(frozen=True)
class _PreparedProbePage(_ProbePage):
    selections: tuple[WitnessNodeSelection, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.selections) != self.actual:
            raise ValueError("prepared probe page selection count does not match")


@dataclass
class _PreparedProbeRow:
    page: _PreparedProbePage
    lane: int
    _materialized: NodeRows | None = field(default=None, init=False, repr=False)

    @property
    def selection(self) -> WitnessNodeSelection:
        return self.page.selections[self.lane]

    def materialize(self) -> NodeRows:
        if self._materialized is None:
            self._materialized = jax.tree.map(
                lambda value: value[self.lane],
                self.page.rows,
            )
        return self._materialized


_ProbeRowSource = NodeRows | _PreparedProbeRow


def _materialize_probe_rows(source: _ProbeRowSource) -> NodeRows:
    return source.materialize() if isinstance(source, _PreparedProbeRow) else source


def _probe_row_shape(source: _ProbeRowSource) -> tuple[int, ...]:
    if isinstance(source, _PreparedProbeRow):
        return tuple(int(value) for value in source.page.rows.lb.shape[1:])
    return tuple(int(value) for value in source.lb.shape)


@dataclass(frozen=True)
class _LiteralRecord:
    parent_index: int
    parent_node_id: int
    event_index: int
    option_index: int
    state: PartialAssignment
    compiled: CompiledWitnessProbe | None
    selection: WitnessNodeSelection | None


@dataclass(frozen=True)
class _RelaxationCandidate:
    assignments: tuple[EventAssignment, ...]
    obstacle_assignments: tuple[ObstacleFaceAssignment, ...]
    validation: TrajectoryValidation


@dataclass
class _TimingAccumulator:
    setup_seconds: float = 0.0
    probe_device_seconds: float = 0.0
    probe_metadata_transfer_seconds: float = 0.0
    polish_refinement_seconds: float = 0.0
    validation_host_seconds: float = 0.0

    @contextmanager
    def validation(self):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.validation_host_seconds += time.perf_counter() - started


def _block_until_ready_tree(value) -> None:
    """Synchronize every JAX array reachable from lightweight containers."""
    if value is None:
        return
    if callable(getattr(value, "block_until_ready", None)):
        jax.block_until_ready(value)
        return
    if isinstance(value, dict):
        for item in value.values():
            _block_until_ready_tree(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _block_until_ready_tree(item)
        return
    attributes = getattr(value, "__dict__", None)
    if attributes is not None:
        for item in attributes.values():
            _block_until_ready_tree(item)


def _timing_breakdown_ms(
    timings: _TimingAccumulator,
    elapsed_seconds: float,
) -> dict[str, float]:
    classified = (
        timings.setup_seconds
        + timings.probe_device_seconds
        + timings.probe_metadata_transfer_seconds
        + timings.polish_refinement_seconds
        + timings.validation_host_seconds
    )
    return {
        "setup_ms": 1e3 * timings.setup_seconds,
        "search_host_ms": 1e3 * max(0.0, elapsed_seconds - classified),
        "probe_device_ms": 1e3 * timings.probe_device_seconds,
        "probe_metadata_transfer_ms": (
            1e3 * timings.probe_metadata_transfer_seconds
        ),
        "polish_refinement_ms": 1e3 * timings.polish_refinement_seconds,
        "validation_host_ms": 1e3 * timings.validation_host_seconds,
    }


@dataclass(frozen=True)
class _CertificateSummary:
    status: MapsStatus
    certified: bool
    numerical_conflict: bool
    lower_bound: float | None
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
    return _sparse_ray_array(jax.device_get(ray))


def _sparse_ray_array(ray) -> tuple[tuple[int, int, float], ...]:
    value = np.asarray(ray, dtype=np.float64)
    return tuple(
        (int(stage), int(row), float(value[stage, row]))
        for stage, row in np.argwhere(value != 0.0)
    )


def _cast_floating_tree(value, dtype):
    def cast(array):
        return (
            array.astype(dtype)
            if jnp.issubdtype(array.dtype, jnp.floating)
            else array
        )

    return jax.tree.map(cast, value)


def _rebind_metric_factor(template: MetricFactor, base: BaseQP) -> MetricFactor:
    """Attach dynamic affine terms to a factor with fixed quadratic structure."""
    terminal_r = jnp.zeros((1, base.r.shape[-1]), dtype=base.r.dtype)
    return replace(
        template,
        q=base.q,
        r=jnp.concatenate((base.r, terminal_r), axis=0),
        c=base.c,
    )


@lru_cache(maxsize=32)
def _cached_probe_kernel(
    maps_config: MapsConfig,
    iteration_limit: int,
    certificate_warmup: int,
    certificate_frequency: int,
    eps_infeas: float,
    control_limit: tuple[float, ...],
    horizon: int,
    dtype_name: str,
):
    if control_limit:
        limit = jnp.asarray(control_limit, dtype=np.dtype(dtype_name))
        control_lower = -jnp.tile(limit[None], (horizon, 1))
        control_upper = jnp.tile(limit[None], (horizon, 1))
    else:
        control_lower = None
        control_upper = None
    return build_maps_probe_batch_kernel(
        maps_config,
        iteration_limit=iteration_limit,
        certificate_warmup=certificate_warmup,
        certificate_frequency=certificate_frequency,
        eps_infeas=eps_infeas,
        control_lower=control_lower,
        control_upper=control_upper,
    )


@lru_cache(maxsize=32)
def _cached_probe_candidate_kernel(
    maps_config: MapsConfig,
    iteration_limit: int,
    candidate_warmup: int,
    candidate_frequency: int,
):
    return build_maps_probe_candidate_batch_kernel(
        maps_config,
        iteration_limit=iteration_limit,
        candidate_warmup=candidate_warmup,
        candidate_frequency=candidate_frequency,
    )


@lru_cache(maxsize=32)
def _cached_candidate_verifier_kernel(
    eps_infeas: float,
    control_limit: tuple[float, ...],
    horizon: int,
    dtype_name: str,
):
    if control_limit:
        limit = jnp.asarray(control_limit, dtype=np.dtype(dtype_name))
        control_lower = -jnp.tile(limit[None], (horizon, 1))
        control_upper = jnp.tile(limit[None], (horizon, 1))
    else:
        control_lower = None
        control_upper = None

    def verify_one(base, rows, multiplier, ray, dual_factor, strong_convexity):
        bound = evaluate_dual_lower_bound(
            base,
            rows,
            multiplier.astype(base.Q.dtype),
            dual_factor,
            strong_convexity,
        )
        certificate = verify_box_farkas_ray(
            base.A,
            base.B,
            rows.C,
            rows.D,
            base.c,
            rows.lb,
            rows.ub,
            ray.astype(base.Q.dtype),
            atol=eps_infeas,
            rtol=eps_infeas,
            control_lower=control_lower,
            control_upper=control_upper,
        )
        return bound, certificate

    return jax.jit(
        jax.vmap(
            verify_one,
            in_axes=(None, 0, 0, 0, None, None),
        )
    )


@lru_cache(maxsize=1)
def _cached_bound_kernel():
    return build_dual_bound_batch_kernel()


@lru_cache(maxsize=32)
def _cached_metadata_kernel(probe_kernel, bound_kernel):
    def metadata_kernel(base, rows, metric, factor, dual_factor, strong_convexity):
        solved = probe_kernel(base, rows, metric, factor)
        bounds = bound_kernel(
            base,
            rows,
            factor.rho * solved.result.y,
            dual_factor,
            strong_convexity,
        )
        return (
            solved.result.status,
            solved.certificate.certified,
            solved.numerical_conflict,
            bounds.valid,
            bounds.value,
        )

    return jax.jit(metadata_kernel)


@lru_cache(maxsize=32)
def _cached_route_screen_kernel(maps_config: MapsConfig):
    return build_maps_batch_kernel(
        maps_config,
        iteration_limit=maps_config.screen_iterations,
        screened=True,
    )


@lru_cache(maxsize=32)
def _cached_heterogeneous_polish_kernel(maps_config: MapsConfig):
    return build_maps_heterogeneous_batch_kernel(
        maps_config,
        iteration_limit=maps_config.polish_iterations,
    )


@lru_cache(maxsize=1)
def _cached_exact_polish_setup_kernel():
    return build_exact_polish_metric_factor_batch_kernel()


class _ProbeRuntime:
    def __init__(
        self,
        base: BaseQP,
        task: EventGraphTask,
        basis: WitnessProbeBasis,
        config: TheorySolverConfig,
        counters: dict[str, int],
        timings: _TimingAccumulator | None = None,
        prepared_rows: PreparedWitnessRows | None = None,
        templates: _PreparedRuntimeTemplates | None = None,
    ) -> None:
        self.base = base
        self.config = config
        self.counters = counters
        self.timings = timings
        self.prepared_rows = prepared_rows
        if templates is None:
            groups = tuple(
                tuple(choice.rows for choice in group)
                for group in basis.event_groups + basis.obstacle_groups
            )
            self.metric = build_group_gershgorin_envelope(
                basis.mandatory_rows,
                groups,
                base=base,
            )
            self.factor = build_metric_factor(base, self.metric, rho=config.rho)
            self.dual_factor = build_metric_factor(base, zero_metric(base), rho=1.0)
            self.strong_convexity = conservative_stage_strong_convexity(base)
        else:
            self.metric = templates.metric
            self.factor = _rebind_metric_factor(templates.factor, base)
            self.dual_factor = _rebind_metric_factor(templates.dual_factor, base)
            self.strong_convexity = templates.strong_convexity
        strict_tolerance = min(
            config.leaf_solver_tolerance,
            0.1 * config.maps.original_tolerance,
            config.maps.eps_abs,
            config.maps.eps_rel,
        )
        self.polish_config = replace(
            config.maps,
            eps_abs=strict_tolerance,
            eps_rel=strict_tolerance,
            polish_iterations=config.full_polish_iterations,
        )
        self.probe_kernel = _cached_probe_kernel(
            config.maps,
            config.probe_iterations,
            config.certificate_warmup,
            config.certificate_frequency,
            config.eps_infeas,
            tuple(float(value) for value in task.control_limit),
            task.horizon,
            np.dtype(base.Q.dtype).name,
        )
        self.bound_kernel = _cached_bound_kernel()
        self.metadata_kernel = _cached_metadata_kernel(
            self.probe_kernel,
            self.bound_kernel,
        )
        self.polish_batch_kernel = _cached_heterogeneous_polish_kernel(
            self.polish_config
        )
        self.exact_polish_setup_kernel = _cached_exact_polish_setup_kernel()
        candidate_polish_config = replace(
            self.polish_config,
            polish_iterations=config.effective_mixed_precision_polish_iterations,
        )
        self.candidate_polish_batch_kernel = (
            self.polish_batch_kernel
            if candidate_polish_config == self.polish_config
            else _cached_heterogeneous_polish_kernel(candidate_polish_config)
        )
        self.fp64_verifier_kernel = _cached_candidate_verifier_kernel(
            config.eps_infeas,
            tuple(float(value) for value in task.control_limit),
            task.horizon,
            np.dtype(base.Q.dtype).name,
        )
        self.candidate_base = None
        self.candidate_metric = None
        self.candidate_factor = None
        self.candidate_kernel = None
        self.candidate_verifier_kernel = None
        self.route_primal_rescue_kernel = None
        self.mixed_precision_available = False
        self.mixed_precision_polish_available = False
        if (
            config.mixed_precision_probes
            or config.mixed_precision_polish
            or config.route_primal_rescue_lanes > 0
        ):
            self.candidate_base = _cast_floating_tree(base, jnp.float32)
            self.mixed_precision_polish_available = config.mixed_precision_polish
        if config.route_primal_rescue_lanes > 0:
            rescue_config = replace(
                self.polish_config,
                polish_iterations=config.route_primal_rescue_iterations,
            )
            self.route_primal_rescue_kernel = (
                _cached_heterogeneous_polish_kernel(rescue_config)
            )
        if config.mixed_precision_probes:
            candidate_dtype = jnp.float32
            assert self.candidate_base is not None
            if templates is not None:
                self.candidate_metric = templates.candidate_metric
                self.candidate_factor = (
                    None
                    if templates.candidate_factor is None
                    else _rebind_metric_factor(
                        templates.candidate_factor,
                        self.candidate_base,
                    )
                )
                self.mixed_precision_available = (
                    templates.mixed_precision_available
                )
            else:
                try:
                    candidate_mandatory = _cast_floating_tree(
                        basis.mandatory_rows,
                        candidate_dtype,
                    )
                    candidate_groups = tuple(
                        tuple(
                            _cast_floating_tree(choice.rows, candidate_dtype)
                            for choice in group
                        )
                        for group in basis.event_groups + basis.obstacle_groups
                    )
                    self.candidate_metric = build_group_gershgorin_envelope(
                        candidate_mandatory,
                        candidate_groups,
                        base=self.candidate_base,
                    )
                    self.candidate_factor = _cast_floating_tree(
                        build_metric_factor(
                            self.candidate_base,
                            self.candidate_metric,
                            rho=config.rho,
                        ),
                        candidate_dtype,
                    )
                except (NumericalFactorError, FloatingPointError, OverflowError):
                    self.candidate_metric = None
                    self.candidate_factor = None
                else:
                    self.mixed_precision_available = True
            if self.mixed_precision_available:
                self.candidate_kernel = _cached_probe_candidate_kernel(
                    config.maps,
                    config.probe_iterations,
                    config.certificate_warmup,
                    config.certificate_frequency,
                )
                self.candidate_verifier_kernel = self.fp64_verifier_kernel

    def _legacy_probe_pages(
        self,
        rows: tuple[NodeRows, ...],
        page_size: int,
    ) -> tuple[_ProbePage, ...]:
        pages = []
        for start in range(0, len(rows), page_size):
            page = list(rows[start:start + page_size])
            actual = len(page)
            page.extend([page[-1]] * (page_size - actual))
            pages.append(_ProbePage(stack_nodes(page), actual))
        return tuple(pages)

    def _prepared_probe_pages(
        self,
        selections: tuple[WitnessNodeSelection, ...],
        page_size: int,
    ) -> tuple[_PreparedProbePage, ...]:
        if self.prepared_rows is None:
            raise RuntimeError("prepared witness rows were not initialized")
        pages = []
        for start in range(0, len(selections), page_size):
            actual_selections = selections[start:start + page_size]
            actual = len(actual_selections)
            padded = actual_selections + (actual_selections[-1],) * (
                page_size - actual
            )
            batched = stack_witness_node_selections(
                self.prepared_rows,
                padded,
            )
            pages.append(
                _PreparedProbePage(
                    assemble_witness_rows_batch(self.prepared_rows, batched),
                    actual,
                    actual_selections,
                )
            )
            self.counters["prepared_batches"] = (
                self.counters.get("prepared_batches", 0) + 1
            )
            self.counters["prepared_lanes"] = (
                self.counters.get("prepared_lanes", 0) + actual
            )
        return tuple(pages)

    @staticmethod
    def _prepared_row_refs(
        pages: tuple[_PreparedProbePage, ...],
    ) -> tuple[_PreparedProbeRow, ...]:
        return tuple(
            _PreparedProbeRow(page, lane)
            for page in pages
            for lane in range(page.actual)
        )

    def synchronize_setup(self) -> None:
        _block_until_ready_tree(
            (
                self.metric,
                self.factor,
                self.dual_factor,
                self.strong_convexity,
                self.candidate_metric,
                self.candidate_factor,
                self.prepared_rows,
            )
        )

    def _record_seconds(self, field_name: str, elapsed: float) -> None:
        timings = getattr(self, "timings", None)
        if timings is not None:
            setattr(timings, field_name, getattr(timings, field_name) + elapsed)

    def _device_get_probe(self, value):
        started = time.perf_counter()
        result = jax.device_get(value)
        self.counters["probe_metadata_transfers"] = (
            self.counters.get("probe_metadata_transfers", 0) + 1
        )
        self._record_seconds(
            "probe_metadata_transfer_seconds",
            time.perf_counter() - started,
        )
        return result

    def solve(
        self,
        rows: tuple[NodeRows, ...],
        need_full: tuple[bool, ...] | None = None,
    ) -> tuple[_ProbeEvaluation, ...]:
        if (
            self.config.mixed_precision_probes
            and self.mixed_precision_available
        ):
            if need_full is None:
                need_full = (True,) * len(rows)
            return self._solve_mixed(
                rows,
                need_full,
                page_size=self.config.effective_node_batch_size,
            )
        if self.config.mixed_precision_probes:
            self.counters["fp64_probe_recoveries"] += len(rows)
        return self._solve_fp64(rows, need_full)

    def solve_prepared(
        self,
        selections: tuple[WitnessNodeSelection, ...],
        need_full: tuple[bool, ...] | None = None,
    ) -> tuple[
        tuple[_ProbeEvaluation, ...],
        tuple[_PreparedProbeRow, ...],
    ]:
        if not selections:
            return (), ()
        if need_full is None:
            need_full = (True,) * len(selections)
        if len(need_full) != len(selections):
            raise ValueError("need_full must match the probe row count")
        device_started = time.perf_counter()
        pages = self._prepared_probe_pages(
            selections,
            self.config.effective_node_batch_size,
        )
        if (
            self.config.mixed_precision_probes
            and self.mixed_precision_available
        ):
            evaluations, rows = self._solve_mixed_pages(
                pages,
                len(selections),
                need_full,
                device_started=device_started,
            )
            if rows is None:
                raise RuntimeError("prepared mixed solve lost its row references")
            return evaluations, rows
        if self.config.mixed_precision_probes:
            self.counters["fp64_probe_recoveries"] += len(selections)
        evaluations = self._solve_fp64_pages(
            pages,
            len(selections),
            need_full,
            device_started=device_started,
        )
        return evaluations, self._prepared_row_refs(pages)

    def _solve_fp64(
        self,
        rows: tuple[NodeRows, ...],
        need_full: tuple[bool, ...] | None = None,
    ) -> tuple[_ProbeEvaluation, ...]:
        if not rows:
            return ()
        pages = self._legacy_probe_pages(
            rows,
            self.config.effective_node_batch_size,
        )
        return self._solve_fp64_pages(pages, len(rows), need_full)

    def _solve_fp64_pages(
        self,
        pages: tuple[_ProbePage, ...],
        lane_count: int,
        need_full: tuple[bool, ...] | None = None,
        *,
        device_started: float | None = None,
    ) -> tuple[_ProbeEvaluation, ...]:
        if not pages:
            return ()
        if need_full is None:
            need_full = (True,) * lane_count
        if len(need_full) != lane_count:
            raise ValueError("need_full must match the probe row count")
        output: list[_ProbeEvaluation] = []
        pending = []
        metadata_devices = []
        waitables = []
        device_started = (
            time.perf_counter() if device_started is None else device_started
        )
        start = 0
        for page in pages:
            actual = page.actual
            batched_rows = page.rows
            page_size = int(batched_rows.active.shape[0])
            page_need_full = need_full[start:start + actual]
            solved = None
            if any(page_need_full):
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
                metadata_device = (
                    solved.result.status,
                    solved.certificate.certified,
                    solved.numerical_conflict,
                    bounds.valid,
                    bounds.value,
                )
                waitable = (solved, bounds)
            else:
                metadata_device = self.metadata_kernel(
                    self.base,
                    batched_rows,
                    self.metric,
                    self.factor,
                    self.dual_factor,
                    self.strong_convexity,
                )
                waitable = metadata_device
            pending.append((start, actual, batched_rows, solved))
            metadata_devices.append(metadata_device)
            waitables.append(waitable)
            self.counters["probe_batches"] += 1
            self.counters["probe_lanes"] += actual
            self.counters["padded_lanes"] += page_size - actual
            start += actual

        _block_until_ready_tree(tuple(waitables))
        self._record_seconds(
            "probe_device_seconds",
            time.perf_counter() - device_started,
        )
        metadata_pages = list(
            self._device_get_probe(tuple(metadata_devices))
        )
        del metadata_devices, waitables

        replay_pending = []
        replay_device_started = time.perf_counter()
        for page_index, item in enumerate(pending):
            _, actual, batched_rows, solved = item
            initial_certified = np.asarray(metadata_pages[page_index][1])
            if solved is not None or not bool(np.any(initial_certified[:actual])):
                continue
            replay_solved = self.probe_kernel(
                self.base,
                batched_rows,
                self.metric,
                self.factor,
            )
            replay_bounds = self.bound_kernel(
                self.base,
                batched_rows,
                self.factor.rho * replay_solved.result.y,
                self.dual_factor,
                self.strong_convexity,
            )
            replay_metadata = (
                replay_solved.result.status,
                replay_solved.certificate.certified,
                replay_solved.numerical_conflict,
                replay_bounds.valid,
                replay_bounds.value,
            )
            replay_pending.append(
                (
                    page_index,
                    replay_solved,
                    replay_metadata,
                    (replay_solved, replay_bounds),
                )
            )
            self.counters["probe_batches"] += 1
            self.counters["probe_lanes"] += actual
            self.counters["padded_lanes"] += (
                int(batched_rows.active.shape[0]) - actual
            )
            self.counters["materialization_replays"] += 1

        if replay_pending:
            _block_until_ready_tree(tuple(item[3] for item in replay_pending))
            self._record_seconds(
                "probe_device_seconds",
                time.perf_counter() - replay_device_started,
            )
            replay_metadata_pages = self._device_get_probe(
                tuple(item[2] for item in replay_pending)
            )
            for (
                page_index,
                replay_solved,
                _,
                _,
            ), replay_metadata in zip(replay_pending, replay_metadata_pages):
                start, actual, batched_rows, _ = pending[page_index]
                pending[page_index] = (
                    start,
                    actual,
                    batched_rows,
                    replay_solved,
                )
                metadata_pages[page_index] = replay_metadata

        for (
            start,
            actual,
            _,
            solved,
        ), metadata in zip(pending, metadata_pages):
            status, certified, numerical_conflict, bound_valid, bound_value = (
                np.asarray(value) for value in metadata
            )
            for index in range(actual):
                global_index = start + index
                materialize = bool(certified[index]) or need_full[global_index]
                if materialize and solved is None:
                    raise RuntimeError("full probe output was not materialized")
                probe = (
                    jax.tree.map(lambda value: value[index], solved)
                    if materialize
                    else None
                )
                lower_bound = (
                    float(bound_value[index])
                    if bool(bound_valid[index]) and np.isfinite(bound_value[index])
                    else None
                )
                output.append(
                    _ProbeEvaluation(
                        probe=probe,
                        status=MapsStatus(int(status[index])),
                        certified=bool(certified[index]),
                        numerical_conflict=bool(numerical_conflict[index]),
                        lower_bound=lower_bound,
                    )
                )
        return tuple(output)

    def _solve_mixed(
        self,
        rows: tuple[NodeRows, ...],
        need_full: tuple[bool, ...],
        *,
        page_size: int,
    ) -> tuple[_ProbeEvaluation, ...]:
        """Generate FP32 candidates and make every exact decision in FP64."""
        if not rows:
            return ()
        pages = self._legacy_probe_pages(rows, page_size)
        evaluations, _ = self._solve_mixed_pages(
            pages,
            len(rows),
            need_full,
            legacy_rows=rows,
        )
        return evaluations

    def _solve_mixed_pages(
        self,
        pages: tuple[_ProbePage, ...],
        lane_count: int,
        need_full: tuple[bool, ...],
        *,
        legacy_rows: tuple[NodeRows, ...] | None = None,
        device_started: float | None = None,
    ) -> tuple[
        tuple[_ProbeEvaluation, ...],
        tuple[_PreparedProbeRow, ...] | None,
    ]:
        if not pages:
            empty_rows = () if legacy_rows is None else None
            return (), empty_rows
        if len(need_full) != lane_count:
            raise ValueError("need_full must match the probe row count")
        if (
            self.candidate_base is None
            or self.candidate_metric is None
            or self.candidate_factor is None
            or self.candidate_kernel is None
            or self.candidate_verifier_kernel is None
        ):
            raise RuntimeError("mixed-precision runtime was not initialized")

        pending = []
        device_started = (
            time.perf_counter() if device_started is None else device_started
        )
        start = 0
        for page in pages:
            actual = page.actual
            batched_rows = page.rows
            page_size = int(batched_rows.active.shape[0])
            candidate_rows = _cast_floating_tree(batched_rows, jnp.float32)
            candidates: MapsProbeCandidate = self.candidate_kernel(
                self.candidate_base,
                candidate_rows,
                self.candidate_metric,
                self.candidate_factor,
            )
            multiplier_candidates = (
                self.candidate_factor.rho * candidates.result.y
            )
            bounds, certificates = self.candidate_verifier_kernel(
                self.base,
                batched_rows,
                multiplier_candidates,
                candidates.farkas_ray,
                self.dual_factor,
                self.strong_convexity,
            )
            pending.append(
                (start, actual, candidates, bounds, certificates)
            )
            self.counters["probe_batches"] += 1
            self.counters["probe_lanes"] += actual
            self.counters["padded_lanes"] += page_size - actual
            self.counters["fp32_candidate_batches"] += 1
            self.counters["fp32_candidate_lanes"] += actual
            self.counters["fp64_bound_verifications"] += actual
            self.counters["fp64_certificate_verifications"] += actual
            start += actual

        _block_until_ready_tree(
            tuple(
                (candidates, bounds, certificates)
                for _, _, candidates, bounds, certificates in pending
            )
        )
        self._record_seconds(
            "probe_device_seconds",
            time.perf_counter() - device_started,
        )
        metadata_pages = self._device_get_probe(
            tuple(
                (
                    certificates.certified,
                    bounds.valid,
                    bounds.value,
                )
                for _, _, _, bounds, certificates in pending
            )
        )

        output: list[_ProbeEvaluation | None] = [None] * lane_count
        prepared_pages = tuple(
            page for page in pages if isinstance(page, _PreparedProbePage)
        )
        if prepared_pages and len(prepared_pages) != len(pages):
            raise ValueError("probe pages cannot mix prepared and legacy rows")
        row_refs = (
            list(self._prepared_row_refs(prepared_pages))
            if prepared_pages
            else None
        )
        recovery_indices: list[int] = []
        for (
            start,
            actual,
            candidates,
            _,
            certificates,
        ), metadata in zip(pending, metadata_pages):
            certified, bound_valid, bound_value = (
                np.asarray(value) for value in metadata
            )
            for lane_index in range(actual):
                global_index = start + lane_index
                lane_certified = bool(certified[lane_index])
                lower_bound = (
                    float(bound_value[lane_index])
                    if bool(bound_valid[lane_index])
                    and np.isfinite(bound_value[lane_index])
                    else None
                )
                if not lane_certified and lower_bound is None:
                    recovery_indices.append(global_index)
                    continue
                status = (
                    MapsStatus.QP_INFEASIBLE
                    if lane_certified
                    else MapsStatus.MAX_ITER
                )
                materialize = lane_certified or need_full[global_index]
                probe = None
                if materialize:
                    result = jax.tree.map(
                        lambda value: value[lane_index],
                        candidates.result,
                    )
                    result = _cast_floating_tree(result, self.base.Q.dtype)
                    objective = quadratic_objective(
                        self.base,
                        result.x,
                        result.u,
                    )
                    result = result._replace(
                        status=jnp.asarray(status, dtype=jnp.int32),
                        objective=objective,
                    )
                    certificate = jax.tree.map(
                        lambda value: value[lane_index],
                        certificates,
                    )
                    probe = MapsProbeResult(
                        result,
                        certificate,
                        jnp.asarray(False),
                    )
                output[global_index] = _ProbeEvaluation(
                    probe=probe,
                    status=status,
                    certified=lane_certified,
                    numerical_conflict=False,
                    lower_bound=lower_bound,
                )

        if recovery_indices:
            if row_refs is not None:
                recovery_started = time.perf_counter()
                recovery_pages = self._prepared_probe_pages(
                    tuple(row_refs[index].selection for index in recovery_indices),
                    self.config.effective_node_batch_size,
                )
                recovered = self._solve_fp64_pages(
                    recovery_pages,
                    len(recovery_indices),
                    tuple(need_full[index] for index in recovery_indices),
                    device_started=recovery_started,
                )
                recovery_refs = self._prepared_row_refs(recovery_pages)
                for index, row_ref in zip(recovery_indices, recovery_refs):
                    row_refs[index] = row_ref
            else:
                if legacy_rows is None:
                    raise RuntimeError("legacy mixed recovery rows are unavailable")
                recovered = self._solve_fp64(
                    tuple(legacy_rows[index] for index in recovery_indices),
                    tuple(need_full[index] for index in recovery_indices),
                )
            self.counters["fp64_probe_recoveries"] += len(recovery_indices)
            for index, evaluation in zip(recovery_indices, recovered):
                output[index] = evaluation
        if any(evaluation is None for evaluation in output):
            raise RuntimeError("mixed-precision probe did not fill every lane")
        return (
            tuple(evaluation for evaluation in output if evaluation is not None),
            tuple(row_refs) if row_refs is not None else None,
        )

    def screen_route_candidates(
        self,
        candidates: tuple[CompiledSchedule, ...],
    ) -> MapsResult:
        """Batch route guides with a metric that covers their corridor rows."""
        if not candidates:
            raise ValueError("route candidate screening requires candidates")
        kernel = _cached_route_screen_kernel(self.config.maps)
        active_counts = tuple(
            int(np.sum(np.asarray(candidate.rows.active)))
            for candidate in candidates
        )
        order = sorted(
            range(len(candidates)),
            key=lambda index: (
                candidates[index].family_signature,
                active_counts[index],
                index,
            ),
        )
        indexed: list[MapsResult | None] = [None] * len(candidates)
        page_size = self.config.effective_device_batch_size
        for start in range(0, len(order), page_size):
            indices = order[start:start + page_size]
            actual = len(indices)
            family = tuple(candidates[index] for index in indices)
            metric = build_logic_group_envelope(
                family,
                psd_tol=self.config.maps.psd_tol,
            )
            device_started = time.perf_counter()
            page = list(family)
            page.extend([page[-1]] * (page_size - actual))
            batched_rows = stack_nodes(tuple(item.rows for item in page))
            use_mixed = (
                self.config.mixed_precision_probes
                and self.mixed_precision_available
            )
            if use_mixed:
                assert self.candidate_base is not None
                candidate_metric = _cast_floating_tree(metric, jnp.float32)
                try:
                    candidate_factor = _cast_floating_tree(
                        build_metric_factor(
                            self.candidate_base,
                            candidate_metric,
                            rho=self.config.rho,
                            jitter_max=self.config.maps.jitter_max,
                        ),
                        jnp.float32,
                    )
                except (NumericalFactorError, FloatingPointError, OverflowError):
                    use_mixed = False
            if use_mixed:
                solved = kernel(
                    self.candidate_base,
                    _cast_floating_tree(batched_rows, jnp.float32),
                    candidate_metric,
                    candidate_factor,
                )
                solved = _cast_floating_tree(solved, self.base.Q.dtype)
                objectives = jax.vmap(
                    lambda x, u: quadratic_objective(self.base, x, u)
                )(solved.x, solved.u)
                solved = solved._replace(objective=objectives)
            else:
                if self.config.mixed_precision_probes:
                    self.counters["fp64_probe_recoveries"] += actual
                factor = build_metric_factor(
                    self.base,
                    metric,
                    rho=self.config.rho,
                    jitter_max=self.config.maps.jitter_max,
                )
                solved = kernel(self.base, batched_rows, metric, factor)
            _block_until_ready_tree(solved)
            self._record_seconds(
                "probe_device_seconds",
                time.perf_counter() - device_started,
            )
            self.counters["probe_batches"] += 1
            self.counters["probe_lanes"] += actual
            self.counters["padded_lanes"] += page_size - actual
            self.counters["primal_screen_candidates"] += actual
            self.counters["primal_screen_batches"] += 1
            for local_index, candidate_index in enumerate(indices):
                indexed[candidate_index] = jax.tree.map(
                    lambda value: value[local_index],
                    solved,
                )
        if any(result is None for result in indexed):
            raise RuntimeError("route candidate screen did not fill every result lane")
        complete = tuple(result for result in indexed if result is not None)
        device_started = time.perf_counter()
        batched = jax.tree.map(lambda *values: jnp.stack(values), *complete)
        _block_until_ready_tree(batched)
        self._record_seconds(
            "probe_device_seconds",
            time.perf_counter() - device_started,
        )
        return batched

    def solve_certificates(
        self,
        rows: tuple[NodeRows, ...],
    ) -> tuple[_CertificateSummary, ...]:
        """Run literal-probe pages and retain certificates plus dual bounds."""
        if not rows:
            return ()
        if (
            self.config.mixed_precision_probes
            and self.mixed_precision_available
        ):
            pages = self._legacy_probe_pages(
                rows,
                self.config.effective_device_batch_size,
            )
            device_started = time.perf_counter()
            summaries, _ = self._solve_mixed_certificate_pages(
                pages,
                len(rows),
                legacy_rows=rows,
                device_started=device_started,
            )
            return summaries
        if self.config.mixed_precision_probes:
            self.counters["fp64_probe_recoveries"] += len(rows)
        pages = self._legacy_probe_pages(
            rows,
            self.config.effective_device_batch_size,
        )
        return self._solve_certificate_pages(pages)

    def solve_certificates_prepared(
        self,
        selections: tuple[WitnessNodeSelection, ...],
    ) -> tuple[
        tuple[_CertificateSummary, ...],
        tuple[_PreparedProbeRow, ...],
    ]:
        if not selections:
            return (), ()
        device_started = time.perf_counter()
        pages = self._prepared_probe_pages(
            selections,
            self.config.effective_device_batch_size,
        )
        if (
            self.config.mixed_precision_probes
            and self.mixed_precision_available
        ):
            summaries, rows = self._solve_mixed_certificate_pages(
                pages,
                len(selections),
                device_started=device_started,
            )
            if rows is None:
                raise RuntimeError(
                    "prepared mixed certificate solve lost its row references"
                )
            return summaries, rows
        if self.config.mixed_precision_probes:
            self.counters["fp64_probe_recoveries"] += len(selections)
        return (
            self._solve_certificate_pages(
                pages,
                device_started=device_started,
            ),
            self._prepared_row_refs(pages),
        )

    def _solve_mixed_certificate_pages(
        self,
        pages: tuple[_ProbePage, ...],
        lane_count: int,
        *,
        legacy_rows: tuple[NodeRows, ...] | None = None,
        device_started: float | None = None,
    ) -> tuple[
        tuple[_CertificateSummary, ...],
        tuple[_PreparedProbeRow, ...] | None,
    ]:
        """Verify FP32 certificate candidates without materializing MAPS results."""
        if not pages:
            empty_rows = () if legacy_rows is None else None
            return (), empty_rows
        if (
            self.candidate_base is None
            or self.candidate_metric is None
            or self.candidate_factor is None
            or self.candidate_kernel is None
            or self.candidate_verifier_kernel is None
        ):
            raise RuntimeError("mixed-precision runtime was not initialized")

        prepared_pages = tuple(
            page for page in pages if isinstance(page, _PreparedProbePage)
        )
        if prepared_pages and len(prepared_pages) != len(pages):
            raise ValueError("probe pages cannot mix prepared and legacy rows")
        row_refs = (
            list(self._prepared_row_refs(prepared_pages))
            if prepared_pages
            else None
        )
        if row_refs is None:
            if legacy_rows is None or len(legacy_rows) != lane_count:
                raise ValueError("legacy certificate rows must match the lane count")
            row_sources: tuple[_ProbeRowSource, ...] = legacy_rows
        else:
            if len(row_refs) != lane_count:
                raise ValueError("prepared certificate rows must match the lane count")
            row_sources = tuple(row_refs)

        pending = []
        device_started = (
            time.perf_counter() if device_started is None else device_started
        )
        start = 0
        for page in pages:
            actual = page.actual
            batched_rows = page.rows
            page_size = int(batched_rows.active.shape[0])
            candidate_rows = _cast_floating_tree(batched_rows, jnp.float32)
            candidates: MapsProbeCandidate = self.candidate_kernel(
                self.candidate_base,
                candidate_rows,
                self.candidate_metric,
                self.candidate_factor,
            )
            bounds, certificates = self.candidate_verifier_kernel(
                self.base,
                batched_rows,
                self.candidate_factor.rho * candidates.result.y,
                candidates.farkas_ray,
                self.dual_factor,
                self.strong_convexity,
            )
            pending.append((start, actual, bounds, certificates))
            self.counters["probe_batches"] += 1
            self.counters["probe_lanes"] += actual
            self.counters["padded_lanes"] += page_size - actual
            self.counters["fp32_candidate_batches"] += 1
            self.counters["fp32_candidate_lanes"] += actual
            self.counters["fp64_bound_verifications"] += actual
            self.counters["fp64_certificate_verifications"] += actual
            start += actual
        if start != lane_count:
            raise ValueError("certificate page lanes do not match the lane count")

        _block_until_ready_tree(
            tuple(
                (bounds, certificates)
                for _, _, bounds, certificates in pending
            )
        )
        self._record_seconds(
            "probe_device_seconds",
            time.perf_counter() - device_started,
        )
        metadata_pages = self._device_get_probe(
            tuple(
                (
                    certificates.certified,
                    bounds.valid,
                    bounds.value,
                )
                for _, _, bounds, certificates in pending
            )
        )

        converted_metadata = tuple(
            tuple(np.asarray(value) for value in metadata)
            for metadata in metadata_pages
        )
        gathered_devices = []
        gathered_indices: list[tuple[int, ...]] = []
        gather_started = time.perf_counter()
        for (start, actual, _, certificates), metadata in zip(
            pending,
            converted_metadata,
        ):
            certified = np.asarray(metadata[0], dtype=bool)
            lane_indices = np.flatnonzero(certified[:actual])
            if not lane_indices.size:
                continue
            device_indices = jnp.asarray(lane_indices, dtype=jnp.int32)
            gathered_devices.append(
                jax.tree.map(
                    lambda value: jnp.take(value, device_indices, axis=0),
                    certificates,
                )
            )
            gathered_indices.append(
                tuple(start + int(index) for index in lane_indices)
            )
        if gathered_devices:
            _block_until_ready_tree(tuple(gathered_devices))
            self._record_seconds(
                "probe_device_seconds",
                time.perf_counter() - gather_started,
            )
            gathered_values = self._device_get_probe(tuple(gathered_devices))
        else:
            gathered_values = ()
        certificate_values = {
            global_index: (certificate_batch, local_index)
            for global_indices, certificate_batch in zip(
                gathered_indices,
                gathered_values,
            )
            for local_index, global_index in enumerate(global_indices)
        }

        output: list[_CertificateSummary | None] = [None] * lane_count
        recovery_indices: list[int] = []
        for (start, actual, _, _), metadata in zip(
            pending,
            converted_metadata,
        ):
            certified, bound_valid, bound_value = metadata
            for lane_index in range(actual):
                global_index = start + lane_index
                lane_certified = bool(certified[lane_index])
                lower_bound = (
                    float(bound_value[lane_index])
                    if bool(bound_valid[lane_index])
                    and np.isfinite(bound_value[lane_index])
                    else None
                )
                if not lane_certified and lower_bound is None:
                    recovery_indices.append(global_index)
                    continue
                if not lane_certified:
                    output[global_index] = _CertificateSummary(
                        status=MapsStatus.MAX_ITER,
                        certified=False,
                        numerical_conflict=False,
                        lower_bound=lower_bound,
                        shifted_support=0.0,
                        corrected_support=0.0,
                        control_minimum=0.0,
                        support_tolerance=0.0,
                        roundoff_bound=0.0,
                        adjoint_residual=0.0,
                        bound_domain_violation=0.0,
                        ray_shape=_probe_row_shape(row_sources[global_index]),
                        ray_entries=(),
                    )
                    continue
                certificate_batch, local_index = certificate_values[global_index]
                ray = certificate_batch.ray[local_index]
                output[global_index] = _CertificateSummary(
                    status=MapsStatus.QP_INFEASIBLE,
                    certified=bool(certificate_batch.certified[local_index]),
                    numerical_conflict=False,
                    lower_bound=None,
                    shifted_support=float(
                        certificate_batch.shifted_support[local_index]
                    ),
                    corrected_support=float(
                        certificate_batch.corrected_support[local_index]
                    ),
                    control_minimum=float(
                        certificate_batch.control_minimum[local_index]
                    ),
                    support_tolerance=float(
                        certificate_batch.support_tolerance[local_index]
                    ),
                    roundoff_bound=float(
                        certificate_batch.roundoff_bound[local_index]
                    ),
                    adjoint_residual=float(
                        certificate_batch.adjoint_residual_inf[local_index]
                    ),
                    bound_domain_violation=float(
                        certificate_batch.bound_domain_violation[local_index]
                    ),
                    ray_shape=tuple(int(value) for value in ray.shape),
                    ray_entries=_sparse_ray_array(ray),
                )

        if recovery_indices:
            if row_refs is not None:
                recovery_started = time.perf_counter()
                recovery_pages = self._prepared_probe_pages(
                    tuple(row_refs[index].selection for index in recovery_indices),
                    self.config.effective_device_batch_size,
                )
                recovered_refs = self._prepared_row_refs(recovery_pages)
                for index, row_ref in zip(recovery_indices, recovered_refs):
                    row_refs[index] = row_ref
                recovery_sources: tuple[_ProbeRowSource, ...] = recovered_refs
            else:
                assert legacy_rows is not None
                recovery_pages = self._legacy_probe_pages(
                    tuple(legacy_rows[index] for index in recovery_indices),
                    self.config.effective_device_batch_size,
                )
                recovery_started = time.perf_counter()
                recovery_sources = tuple(
                    legacy_rows[index] for index in recovery_indices
                )
            recovered = self._solve_certificate_pages(
                recovery_pages,
                device_started=recovery_started,
            )
            self.counters["fp64_probe_recoveries"] += len(recovery_indices)
            for index, summary, row_source in zip(
                recovery_indices,
                recovered,
                recovery_sources,
            ):
                if summary.certified:
                    output[index] = replace(
                        summary,
                        lower_bound=_valid_summary_lower_bound(summary),
                    )
                else:
                    output[index] = _CertificateSummary(
                        status=summary.status,
                        certified=False,
                        numerical_conflict=summary.numerical_conflict,
                        lower_bound=_valid_summary_lower_bound(summary),
                        shifted_support=0.0,
                        corrected_support=0.0,
                        control_minimum=0.0,
                        support_tolerance=0.0,
                        roundoff_bound=0.0,
                        adjoint_residual=0.0,
                        bound_domain_violation=0.0,
                        ray_shape=_probe_row_shape(row_source),
                        ray_entries=(),
                    )
        if any(summary is None for summary in output):
            raise RuntimeError("mixed certificate solve did not fill every lane")
        return (
            tuple(summary for summary in output if summary is not None),
            tuple(row_refs) if row_refs is not None else None,
        )

    def _solve_certificate_pages(
        self,
        pages: tuple[_ProbePage, ...],
        *,
        device_started: float | None = None,
    ) -> tuple[_CertificateSummary, ...]:
        output: list[_CertificateSummary] = []
        pending = []
        device_started = (
            time.perf_counter() if device_started is None else device_started
        )
        for page in pages:
            actual = page.actual
            batched_rows = page.rows
            page_size = int(batched_rows.active.shape[0])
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
            pending.append((actual, solved, bounds))
            self.counters["probe_batches"] += 1
            self.counters["probe_lanes"] += actual
            self.counters["padded_lanes"] += page_size - actual

        _block_until_ready_tree(
            tuple((solved, bounds) for _, solved, bounds in pending)
        )
        self._record_seconds(
            "probe_device_seconds",
            time.perf_counter() - device_started,
        )
        metadata_pages = self._device_get_probe(
            tuple(
                (
                    solved.result.status,
                    solved.certificate.certified,
                    solved.numerical_conflict,
                    bounds.valid,
                    bounds.value,
                    solved.certificate.shifted_support,
                    solved.certificate.corrected_support,
                    solved.certificate.control_minimum,
                    solved.certificate.support_tolerance,
                    solved.certificate.roundoff_bound,
                    solved.certificate.adjoint_residual_inf,
                    solved.certificate.bound_domain_violation,
                )
                for _, solved, bounds in pending
            )
        )
        certified_ray_keys: list[tuple[tuple[int, int], ...]] = []
        certified_ray_devices = []
        converted_metadata = []
        gather_started = time.perf_counter()
        for page_index, ((actual, solved, _), metadata) in enumerate(
            zip(pending, metadata_pages)
        ):
            converted = tuple(np.asarray(value) for value in metadata)
            converted_metadata.append(converted)
            certified = converted[1]
            lane_indices = np.flatnonzero(
                np.asarray(certified[:actual], dtype=bool)
            )
            if not lane_indices.size:
                continue
            device_indices = jnp.asarray(lane_indices, dtype=jnp.int32)
            certified_ray_keys.append(
                tuple((page_index, int(index)) for index in lane_indices)
            )
            certified_ray_devices.append(
                jnp.take(solved.certificate.ray, device_indices, axis=0)
            )
        if certified_ray_devices:
            _block_until_ready_tree(tuple(certified_ray_devices))
            self._record_seconds(
                "probe_device_seconds",
                time.perf_counter() - gather_started,
            )
            certified_ray_values = self._device_get_probe(
                tuple(certified_ray_devices)
            )
        else:
            certified_ray_values = ()
        ray_entries = {
            key: _sparse_ray_array(ray)
            for page_keys, page_rays in zip(
                certified_ray_keys,
                certified_ray_values,
            )
            for key, ray in zip(page_keys, page_rays)
        }

        for page_index, ((actual, solved, _), metadata) in enumerate(
            zip(pending, converted_metadata)
        ):
            (
                status,
                certified,
                numerical_conflict,
                bound_valid,
                bound_value,
                support,
                corrected_support,
                control_minimum,
                support_tolerance,
                roundoff_bound,
                adjoint,
                bound_violation,
            ) = metadata
            output.extend(
                _CertificateSummary(
                    status=MapsStatus(int(status[index])),
                    certified=bool(certified[index]),
                    numerical_conflict=bool(numerical_conflict[index]),
                    lower_bound=(
                        float(bound_value[index])
                        if bool(bound_valid[index])
                        and np.isfinite(bound_value[index])
                        else None
                    ),
                    shifted_support=float(support[index]),
                    corrected_support=float(corrected_support[index]),
                    control_minimum=float(control_minimum[index]),
                    support_tolerance=float(support_tolerance[index]),
                    roundoff_bound=float(roundoff_bound[index]),
                    adjoint_residual=float(adjoint[index]),
                    bound_domain_violation=float(bound_violation[index]),
                    ray_shape=tuple(
                        int(item) for item in solved.certificate.ray.shape[-2:]
                    ),
                    ray_entries=(
                        ray_entries[(page_index, index)]
                        if bool(certified[index])
                        else ()
                    ),
                )
                for index in range(actual)
            )
        return tuple(output)

    def _certificate_summaries(
        self,
        rows: tuple[_ProbeRowSource, ...],
        evaluations: tuple[_ProbeEvaluation, ...],
    ) -> tuple[_CertificateSummary, ...]:
        if len(rows) != len(evaluations):
            raise ValueError("certificate rows and evaluations must match")
        certified_indices = tuple(
            index
            for index, evaluation in enumerate(evaluations)
            if evaluation.certified
        )
        certificate_devices = []
        for index in certified_indices:
            probe = evaluations[index].probe
            if probe is None:
                raise RuntimeError("certified mixed probe was not materialized")
            certificate_devices.append(probe.certificate)
        certificate_values = (
            self._device_get_probe(tuple(certificate_devices))
            if certificate_devices
            else ()
        )
        certified = dict(zip(certified_indices, certificate_values))

        summaries = []
        for index, (row, evaluation) in enumerate(zip(rows, evaluations)):
            certificate = certified.get(index)
            if certificate is None:
                summaries.append(
                    _CertificateSummary(
                        status=evaluation.status,
                        certified=False,
                        numerical_conflict=evaluation.numerical_conflict,
                        lower_bound=_valid_lower_bound(evaluation),
                        shifted_support=0.0,
                        corrected_support=0.0,
                        control_minimum=0.0,
                        support_tolerance=0.0,
                        roundoff_bound=0.0,
                        adjoint_residual=0.0,
                        bound_domain_violation=0.0,
                        ray_shape=_probe_row_shape(row),
                        ray_entries=(),
                    )
                )
                continue
            summaries.append(
                _CertificateSummary(
                    status=evaluation.status,
                    certified=bool(np.asarray(certificate.certified)),
                    numerical_conflict=evaluation.numerical_conflict,
                    lower_bound=_valid_lower_bound(evaluation),
                    shifted_support=float(certificate.shifted_support),
                    corrected_support=float(certificate.corrected_support),
                    control_minimum=float(certificate.control_minimum),
                    support_tolerance=float(certificate.support_tolerance),
                    roundoff_bound=float(certificate.roundoff_bound),
                    adjoint_residual=float(certificate.adjoint_residual_inf),
                    bound_domain_violation=float(
                        certificate.bound_domain_violation
                    ),
                    ray_shape=tuple(
                        int(value) for value in certificate.ray.shape
                    ),
                    ray_entries=_sparse_ray_array(certificate.ray),
                )
            )
        return tuple(summaries)

    def polish(
        self,
        rows: NodeRows,
        warm_start: MapsResult,
        *,
        primal_only: bool = False,
    ) -> _ProbeEvaluation:
        if (
            self.config.mixed_precision_polish
            and self.mixed_precision_polish_available
        ):
            return self._polish_batch_mixed(
                (rows,),
                (warm_start,),
                (primal_only,),
            )[0]
        if self.config.mixed_precision_polish:
            self.counters["fp64_polish_recovery_batches"] += 1
            self.counters["fp64_polish_recoveries"] += 1
        return self._polish_fp64(
            rows,
            warm_start,
            primal_only=primal_only,
        )

    def rescue_route_primals(
        self,
        rows: tuple[NodeRows, ...],
        warm_starts: tuple[MapsResult, ...],
    ) -> tuple[MapsResult | None, ...]:
        """Refine route candidates in ordered FP32 pages for primal use only."""
        if not rows:
            return ()
        if len(rows) != len(warm_starts):
            raise ValueError("route rescue rows and warm starts must match")
        if self.config.route_primal_rescue_lanes <= 0:
            raise RuntimeError("route primal rescue is disabled")
        if self.candidate_base is None or self.route_primal_rescue_kernel is None:
            raise RuntimeError("route primal rescue runtime was not initialized")

        refinement_started = time.perf_counter()
        rescued: list[MapsResult | None] = []
        page_size = self.config.effective_device_batch_size
        for page_start in range(0, len(rows), page_size):
            page_rows = rows[page_start : page_start + page_size]
            page_warm_starts = warm_starts[page_start : page_start + page_size]
            rows32 = _cast_floating_tree(stack_nodes(page_rows), jnp.float32)
            states32 = jax.tree.map(
                lambda *values: jnp.stack(values),
                *(
                    initialize_maps_state(
                        self.candidate_base,
                        jax.tree.map(lambda value: value[index], rows32),
                        x=_cast_floating_tree(warm_start.x, jnp.float32),
                        u=_cast_floating_tree(warm_start.u, jnp.float32),
                    )
                    for index, warm_start in enumerate(page_warm_starts)
                ),
            )
            metrics32, factors32, factor_info = self.exact_polish_setup_kernel(
                self.candidate_base,
                rows32,
                self.config.route_primal_rescue_rho,
                self.polish_config.jitter_max,
            )
            polished32 = self.route_primal_rescue_kernel(
                self.candidate_base,
                rows32,
                metrics32,
                factors32,
                states32,
            )
            polished = _cast_floating_tree(polished32, self.base.Q.dtype)
            objectives = jax.vmap(
                lambda x, u: quadratic_objective(self.base, x, u)
            )(polished.x, polished.u)
            polished = polished._replace(objective=objectives)
            _block_until_ready_tree(polished)
            factor_valid = np.asarray(
                jax.device_get(factor_info.valid),
                dtype=bool,
            )
            rescued.extend(
                jax.tree.map(lambda value: value[index], polished)
                if bool(factor_valid[index])
                else None
                for index in range(len(page_rows))
            )
            self.counters["route_primal_rescue_batches"] += 1
            self.counters["route_primal_rescue_lanes"] += len(page_rows)
        self._record_seconds(
            "polish_refinement_seconds",
            time.perf_counter() - refinement_started,
        )
        return tuple(rescued)

    def _polish_fp64(
        self,
        rows: NodeRows,
        warm_start: MapsResult,
        *,
        primal_only: bool = False,
    ) -> _ProbeEvaluation:
        return self._polish_batch_fp64(
            (rows,),
            (warm_start,),
            (primal_only,),
        )[0]

    def polish_batch(
        self,
        rows: tuple[NodeRows, ...],
        warm_starts: tuple[MapsResult, ...],
        *,
        primal_only: tuple[bool, ...] | None = None,
    ) -> tuple[_ProbeEvaluation, ...]:
        """Run node-specific exact-Gram refinements in heterogeneous batches."""
        if not rows:
            return ()
        if len(rows) != len(warm_starts):
            raise ValueError("polish rows and warm starts must match")
        if primal_only is None:
            primal_only = (False,) * len(rows)
        if len(primal_only) != len(rows):
            raise ValueError("primal_only must match polish rows")
        if (
            self.config.mixed_precision_polish
            and self.mixed_precision_polish_available
        ):
            return self._polish_batch_mixed(
                rows,
                warm_starts,
                primal_only,
            )
        if self.config.mixed_precision_polish:
            self.counters["fp64_polish_recovery_batches"] += 1
            self.counters["fp64_polish_recoveries"] += len(rows)
        return self._polish_batch_fp64(rows, warm_starts, primal_only)

    def _polish_batch_fp64(
        self,
        rows: tuple[NodeRows, ...],
        warm_starts: tuple[MapsResult, ...],
        primal_only: tuple[bool, ...],
    ) -> tuple[_ProbeEvaluation, ...]:
        refinement_started = time.perf_counter()
        states = []
        for row, warm_start, reset_dual in zip(
            rows,
            warm_starts,
            primal_only,
        ):
            states.append(
                initialize_maps_state(
                    self.base,
                    row,
                    x=warm_start.x,
                    u=warm_start.u,
                )
                if reset_dual
                else MapsState(
                    warm_start.x,
                    warm_start.u,
                    warm_start.w,
                    warm_start.y,
                )
            )

        batched_rows = stack_nodes(rows)
        batched_metrics, batched_factors, factor_info = (
            self.exact_polish_setup_kernel(
                self.base,
                batched_rows,
                self.config.rho,
                self.polish_config.jitter_max,
            )
        )
        batched_states = jax.tree.map(
            lambda *values: jnp.stack(values),
            *states,
        )
        polished = self.polish_batch_kernel(
            self.base,
            batched_rows,
            batched_metrics,
            batched_factors,
            batched_states,
        )
        bounds, certificates = self.fp64_verifier_kernel(
            self.base,
            batched_rows,
            self.config.rho * polished.y,
            jnp.zeros_like(batched_rows.lb),
            self.dual_factor,
            self.strong_convexity,
        )
        _block_until_ready_tree(
            (polished, bounds, certificates, factor_info)
        )
        (
            status_values,
            bound_valid,
            bound_values,
            factor_valid,
            required_jitter,
        ) = jax.device_get(
            (
                polished.status,
                bounds.valid,
                bounds.value,
                factor_info.valid,
                factor_info.required_jitter,
            )
        )
        invalid_factors = np.flatnonzero(~np.asarray(factor_valid, dtype=bool))
        if invalid_factors.size:
            details = ", ".join(
                f"lane {int(index)} jitter={float(required_jitter[index]):.3e}"
                for index in invalid_factors
            )
            raise NumericalFactorError(
                f"batched exact polish factor setup failed: {details}"
            )
        self.counters["exact_polish_batches"] += 1
        self.counters["exact_polish_lanes"] += len(rows)
        self._record_seconds(
            "polish_refinement_seconds",
            time.perf_counter() - refinement_started,
        )

        evaluations = []
        for index in range(len(rows)):
            result = jax.tree.map(lambda value: value[index], polished)
            certificate = jax.tree.map(
                lambda value: value[index],
                certificates,
            )
            lower_bound = (
                float(bound_values[index])
                if bool(bound_valid[index])
                and np.isfinite(bound_values[index])
                else None
            )
            status = MapsStatus(int(status_values[index]))
            evaluations.append(
                _ProbeEvaluation(
                    probe=MapsProbeResult(
                        result,
                        certificate,
                        jnp.asarray(False),
                    ),
                    status=status,
                    certified=False,
                    numerical_conflict=False,
                    lower_bound=lower_bound,
                )
            )
        return tuple(evaluations)

    def _polish_batch_mixed(
        self,
        rows: tuple[NodeRows, ...],
        warm_starts: tuple[MapsResult, ...],
        primal_only: tuple[bool, ...],
    ) -> tuple[_ProbeEvaluation, ...]:
        """Generate FP32 refinements, verify in FP64, and recover bad lanes."""
        if self.candidate_base is None:
            self.counters["fp64_polish_recovery_batches"] += 1
            self.counters["fp64_polish_recoveries"] += len(rows)
            return self._polish_batch_fp64(rows, warm_starts, primal_only)

        refinement_started = time.perf_counter()
        candidate_indices = []
        candidate_rows = []
        candidate_metrics = []
        candidate_factors = []
        candidate_states = []
        recovery_indices = []
        recovery_warm_starts: dict[int, MapsResult] = {}
        for index, (row, warm_start, reset_dual) in enumerate(
            zip(rows, warm_starts, primal_only)
        ):
            row32 = _cast_floating_tree(row, jnp.float32)
            warm32 = _cast_floating_tree(warm_start, jnp.float32)
            try:
                metric32 = exact_gram_metric(row32)
                factor32 = build_metric_factor(
                    self.candidate_base,
                    metric32,
                    self.config.rho,
                    jitter_max=self.polish_config.jitter_max,
                )
            except (
                NumericalFactorError,
                FloatingPointError,
                OverflowError,
            ):
                self.counters["fp32_polish_factor_failures"] += 1
                recovery_indices.append(index)
                continue
            state32 = (
                initialize_maps_state(
                    self.candidate_base,
                    row32,
                    x=warm32.x,
                    u=warm32.u,
                )
                if reset_dual
                else MapsState(
                    warm32.x,
                    warm32.u,
                    warm32.w,
                    warm32.y,
                )
            )
            candidate_indices.append(index)
            candidate_rows.append(row32)
            candidate_metrics.append(metric32)
            candidate_factors.append(factor32)
            candidate_states.append(state32)

        output: list[_ProbeEvaluation | None] = [None] * len(rows)
        if candidate_indices:
            rows32 = stack_nodes(tuple(candidate_rows))
            metrics32 = jax.tree.map(
                lambda *values: jnp.stack(values),
                *candidate_metrics,
            )
            factors32 = jax.tree.map(
                lambda *values: jnp.stack(values),
                *candidate_factors,
            )
            states32 = jax.tree.map(
                lambda *values: jnp.stack(values),
                *candidate_states,
            )
            polished32 = self.candidate_polish_batch_kernel(
                self.candidate_base,
                rows32,
                metrics32,
                factors32,
                states32,
            )
            polished = _cast_floating_tree(polished32, self.base.Q.dtype)
            objectives = jax.vmap(
                lambda x, u: quadratic_objective(self.base, x, u)
            )(polished.x, polished.u)
            polished = polished._replace(objective=objectives)
            candidate_finite = jax.vmap(
                lambda x, u, w, y, objective: (
                    jnp.all(jnp.isfinite(x))
                    & jnp.all(jnp.isfinite(u))
                    & jnp.all(jnp.isfinite(w))
                    & jnp.all(jnp.isfinite(y))
                    & jnp.isfinite(objective)
                )
            )(
                polished.x,
                polished.u,
                polished.w,
                polished.y,
                polished.objective,
            )
            objective_errors = jax.vmap(
                lambda x, u: quadratic_objective_roundoff_bound(
                    self.base,
                    x,
                    u,
                )
            )(polished.x, polished.u)
            rows64 = stack_nodes(tuple(rows[index] for index in candidate_indices))
            bounds, certificates = self.fp64_verifier_kernel(
                self.base,
                rows64,
                self.config.rho * polished.y,
                jnp.zeros_like(rows64.lb),
                self.dual_factor,
                self.strong_convexity,
            )
            _block_until_ready_tree((polished, bounds, certificates))
            (
                status_values,
                finite_values,
                objective_values,
                objective_error_values,
                bound_valid,
                bound_values,
            ) = jax.device_get(
                (
                    polished.status,
                    candidate_finite,
                    polished.objective,
                    objective_errors,
                    bounds.valid,
                    bounds.value,
                )
            )
            self.counters["exact_polish_batches"] += 1
            self.counters["exact_polish_lanes"] += len(candidate_indices)
            self.counters["fp32_polish_batches"] += 1
            self.counters["fp32_polish_lanes"] += len(candidate_indices)

            for local_index, global_index in enumerate(candidate_indices):
                candidate_status = MapsStatus(int(status_values[local_index]))
                result = jax.tree.map(
                    lambda value: value[local_index],
                    polished,
                )
                validation = validate_qp_result(
                    self.base,
                    rows[global_index],
                    result,
                    tolerance=self.config.maps.original_tolerance,
                )
                objective_upper = float(
                    objective_values[local_index]
                    + objective_error_values[local_index]
                )
                lower_bound = float(bound_values[local_index])
                bound_is_valid = bool(bound_valid[local_index]) and np.isfinite(
                    lower_bound
                )
                consistent = (
                    bound_is_valid
                    and np.isfinite(objective_upper)
                    and lower_bound
                    <= objective_upper
                    + _objective_allowance(
                        objective_upper,
                        self.config.objective_tolerance,
                        self.config.objective_offset,
                    )
                )
                numerically_usable = (
                    candidate_status
                    in (MapsStatus.QP_CONVERGED, MapsStatus.MAX_ITER)
                    and bool(finite_values[local_index])
                )
                if not numerically_usable:
                    self.counters["fp32_polish_numerical_rejections"] += 1
                elif not validation.valid:
                    self.counters["fp32_polish_primal_rejections"] += 1
                elif not consistent:
                    self.counters["fp32_polish_bound_rejections"] += 1
                if (
                    not numerically_usable
                    or not validation.valid
                    or not consistent
                ):
                    if bool(finite_values[local_index]):
                        recovery_warm_starts[global_index] = result
                    recovery_indices.append(global_index)
                    continue
                result = result._replace(
                    status=jnp.asarray(
                        MapsStatus.VALIDATED_FEASIBLE,
                        dtype=jnp.int32,
                    )
                )
                certificate = jax.tree.map(
                    lambda value: value[local_index],
                    certificates,
                )
                output[global_index] = _ProbeEvaluation(
                    probe=MapsProbeResult(
                        result,
                        certificate,
                        jnp.asarray(False),
                    ),
                    status=candidate_status,
                    certified=False,
                    numerical_conflict=False,
                    lower_bound=lower_bound,
                )
                self.counters["fp32_polish_accepted_lanes"] += 1

        self._record_seconds(
            "polish_refinement_seconds",
            time.perf_counter() - refinement_started,
        )
        if recovery_indices:
            recovery_indices = sorted(set(recovery_indices))
            self.counters["fp64_polish_recovery_batches"] += 1
            recovered = self._polish_batch_fp64(
                tuple(rows[index] for index in recovery_indices),
                tuple(
                    recovery_warm_starts.get(index, warm_starts[index])
                    for index in recovery_indices
                ),
                tuple(
                    False if index in recovery_warm_starts else primal_only[index]
                    for index in recovery_indices
                ),
            )
            self.counters["fp64_polish_recoveries"] += len(recovery_indices)
            for index, evaluation in zip(recovery_indices, recovered):
                output[index] = evaluation
        if any(evaluation is None for evaluation in output):
            raise RuntimeError("mixed-precision polish did not fill every lane")
        return tuple(
            evaluation for evaluation in output if evaluation is not None
        )


def _is_certified_infeasible(evaluation: _ProbeEvaluation) -> bool:
    return (
        evaluation.status == MapsStatus.QP_INFEASIBLE
        and evaluation.certified
        and not evaluation.numerical_conflict
    )


def _summary_is_certified_infeasible(summary: _CertificateSummary) -> bool:
    return (
        summary.status == MapsStatus.QP_INFEASIBLE
        and summary.certified
        and not summary.numerical_conflict
    )


def _valid_lower_bound(evaluation: _ProbeEvaluation) -> float | None:
    if (
        evaluation.numerical_conflict
        or evaluation.status not in (MapsStatus.QP_CONVERGED, MapsStatus.MAX_ITER)
    ):
        return None
    return evaluation.lower_bound


def _valid_summary_lower_bound(summary: _CertificateSummary) -> float | None:
    if (
        summary.numerical_conflict
        or summary.status not in (MapsStatus.QP_CONVERGED, MapsStatus.MAX_ITER)
    ):
        return None
    return summary.lower_bound


_NUMERICAL_PROBE_STATUSES = frozenset(
    (
        MapsStatus.MAX_ITER,
        MapsStatus.UNKNOWN_NUMERICAL,
        MapsStatus.INVALID_ENVELOPE,
        MapsStatus.MODEL_INVALID,
        MapsStatus.UNKNOWN_SCP,
        MapsStatus.QP_INFEASIBLE,
    )
)


def _is_unverified_numerical(evaluation: _ProbeEvaluation) -> bool:
    if evaluation.numerical_conflict:
        return True
    if evaluation.status == MapsStatus.QP_CONVERGED:
        return False
    return not (
        evaluation.status == MapsStatus.MAX_ITER
        and _valid_lower_bound(evaluation) is not None
    )


def _objective_allowance(
    objective: float,
    tolerance: float,
    offset: float,
) -> float:
    return tolerance * max(1.0, abs(objective + offset))


def _gap_closed(
    objective: float,
    lower_bound: float,
    tolerance: float,
    offset: float,
) -> bool:
    allowance = _objective_allowance(objective, tolerance, offset)
    gap = objective - lower_bound
    return -allowance <= gap <= allowance


def _anytime_relative_gap(
    objective: float,
    lower_bound: float,
    objective_offset: float,
) -> float:
    if np.isfinite(objective) and np.isfinite(lower_bound):
        return max(0.0, objective - lower_bound) / max(
            1.0,
            abs(objective + objective_offset),
        )
    return np.inf


def _anytime_partition_lower_bound(
    frontier: list[_FrontierHeapItem],
    unresolved: list[float],
    closed_partition_bounds: list[float],
    incumbent_objective: float,
) -> float:
    bounds = [entry.inherited_lower_bound for _, _, entry in frontier]
    bounds.extend(unresolved)
    bounds.extend(closed_partition_bounds)
    lower_bound = min(bounds) if bounds else np.inf
    if np.isfinite(incumbent_objective):
        lower_bound = min(lower_bound, incumbent_objective)
    return float(lower_bound)


class _AnytimeTraceRecorder:
    def __init__(
        self,
        *,
        enabled: bool,
        max_points: int,
        started: float,
        objective_offset: float,
    ) -> None:
        self.enabled = enabled
        self.max_points = max_points
        self.started = started
        self.objective_offset = objective_offset
        self.points: list[TheoryAnytimePoint] = []
        self.truncated = False
        self.search_started: float | None = None
        self.next_sequence = 0

    def mark_search_started(self) -> None:
        self.search_started = time.perf_counter()

    def record(
        self,
        event: str,
        *,
        incumbent_source: str | None,
        frontier_wave: int,
        nodes_processed: int,
        frontier_size: int,
        incumbent_updates: int,
        objective: float,
        lower_bound: float,
        relative_gap: float | None = None,
        wave_page_nodes: int = 0,
        active_nodes: int = 0,
        deferred_children: int = 0,
        admission_budget: int = 0,
        next_admission_budget: int = 0,
        numerical_parked_delta: int = 0,
        numerical_parked_total: int = 0,
        fp64_recovery_delta: int = 0,
        fp64_recovery_total: int = 0,
        unresolved_count: int = 0,
        closed_count: int = 0,
    ) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        point = TheoryAnytimePoint(
            sequence=self.next_sequence,
            event=event,
            incumbent_source=incumbent_source,
            elapsed_ms=1e3 * (now - self.started),
            search_elapsed_ms=(
                None
                if self.search_started is None
                else 1e3 * (now - self.search_started)
            ),
            frontier_wave=frontier_wave,
            nodes_processed=nodes_processed,
            frontier_size=frontier_size,
            incumbent_updates=incumbent_updates,
            objective=float(objective),
            lower_bound=float(lower_bound),
            relative_gap=(
                _anytime_relative_gap(
                    objective,
                    lower_bound,
                    self.objective_offset,
                )
                if relative_gap is None
                else float(relative_gap)
            ),
            wave_page_nodes=wave_page_nodes,
            active_nodes=active_nodes,
            deferred_children=deferred_children,
            admission_budget=admission_budget,
            next_admission_budget=next_admission_budget,
            numerical_parked_delta=numerical_parked_delta,
            numerical_parked_total=numerical_parked_total,
            fp64_recovery_delta=fp64_recovery_delta,
            fp64_recovery_total=fp64_recovery_total,
            unresolved_count=unresolved_count,
            closed_count=closed_count,
        )
        self.next_sequence += 1
        if len(self.points) < self.max_points:
            self.points.append(point)
        else:
            self.points[-1] = point
            self.truncated = True

    def finish(self) -> TheoryAnytimeTrace | None:
        if not self.enabled:
            return None
        return TheoryAnytimeTrace(
            tuple(self.points),
            self.truncated,
            self.max_points,
        )


def _remaining_discrete_options(state: PartialAssignment) -> int:
    return sum(max(0, mask.bit_count() - 1) for mask in state.allowed_masks)


def _proof_partition_lower_bound_source(
    frontier: list[_FrontierHeapItem],
    unresolved: list[float],
    closed_partition_bounds: list[float],
    incumbent_objective: float,
) -> tuple[
    float,
    str,
    int | None,
    int | None,
    int | None,
    int,
]:
    candidates: list[
        tuple[
            float,
            str,
            int | None,
            int | None,
            int | None,
            int,
        ]
    ] = []
    for _, _, entry in frontier:
        if isinstance(entry, _BranchBundle):
            minimum_branch = min(
                entry.branches,
                key=lambda branch: branch.inherited_lower_bound,
            )
            group_index = minimum_branch.probe.event_index
            child_remaining_options = (
                _remaining_discrete_options(entry.state)
                - entry.state.allowed_masks[group_index].bit_count()
                + minimum_branch.probe.keep_mask.bit_count()
            )
            candidates.append(
                (
                    float(entry.inherited_lower_bound),
                    "branch_bundle",
                    entry.parent_node_id,
                    entry.child_depth,
                    child_remaining_options,
                    len(entry.branches),
                )
            )
        else:
            candidates.append(
                (
                    float(entry.inherited_lower_bound),
                    "frontier_node",
                    entry.node_id,
                    entry.depth,
                    _remaining_discrete_options(entry.state),
                    0,
                )
            )
    candidates.extend(
        (float(bound), "unresolved", None, None, None, 0)
        for bound in unresolved
    )
    candidates.extend(
        (float(bound), "closed_partition", None, None, None, 0)
        for bound in closed_partition_bounds
    )
    if np.isfinite(incumbent_objective):
        candidates.append(
            (
                float(incumbent_objective),
                "incumbent",
                None,
                None,
                None,
                0,
            )
        )
    if not candidates:
        return np.inf, "empty", None, None, None, 0
    return min(candidates, key=lambda candidate: candidate[0])


class _ProofTraceRecorder:
    def __init__(self, *, enabled: bool, max_points: int) -> None:
        self.enabled = enabled
        self.max_points = max_points
        self.branches: list[TheoryProofBranchPoint] = []
        self.waves: list[TheoryProofWavePoint] = []
        self.truncated = False
        self.next_sequence = 0

    def record_branch(self, **values) -> None:
        if not self.enabled:
            return
        if len(self.branches) + len(self.waves) >= self.max_points:
            self.truncated = True
            return
        self.branches.append(
            TheoryProofBranchPoint(sequence=self.next_sequence, **values)
        )
        self.next_sequence += 1

    def record_wave(self, **values) -> None:
        if not self.enabled:
            return
        if len(self.branches) + len(self.waves) >= self.max_points:
            self.truncated = True
            return
        self.waves.append(TheoryProofWavePoint(**values))
        self.next_sequence += 1

    def finish(self) -> TheoryProofTrace | None:
        if not self.enabled:
            return None
        return TheoryProofTrace(
            branches=tuple(self.branches),
            waves=tuple(self.waves),
            truncated=self.truncated,
            max_points=self.max_points,
        )


_FARKAS_VERIFIER_VERSION = "bounded-box-farkas-fp64-v2"


def _certificate_problem_fingerprint(
    base: BaseQP,
    rows: NodeRows,
    task: EventGraphTask,
    eps_infeas: float,
) -> str:
    digest = hashlib.sha256()
    digest.update(_FARKAS_VERIFIER_VERSION.encode("ascii"))
    digest.update(np.asarray(eps_infeas, dtype="<f8").tobytes())
    for name, value, dtype in (
        ("A", base.A, "<f8"),
        ("B", base.B, "<f8"),
        ("c", base.c, "<f8"),
        ("C", rows.C, "<f8"),
        ("D", rows.D, "<f8"),
        ("lb", rows.lb, "<f8"),
        ("ub", rows.ub, "<f8"),
        ("active", rows.active, np.uint8),
    ):
        array = np.ascontiguousarray(
            np.asarray(jax.device_get(value), dtype=dtype)
        )
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    if task.control_limit:
        limits = np.asarray(task.control_limit, dtype="<f8")
        control_lower = np.tile(-limits[None], (task.horizon, 1))
        control_upper = np.tile(limits[None], (task.horizon, 1))
        digest.update(control_lower.tobytes())
        digest.update(control_upper.tobytes())
    else:
        digest.update(b"unbounded-control")
    return digest.hexdigest()


def _nogood_from_state(state: PartialAssignment) -> tuple[tuple[int, int], ...]:
    return tuple(
        (group_index, mask.bit_length() - 1)
        for group_index, mask in enumerate(state.allowed_masks)
        if mask and mask & (mask - 1) == 0
    )


def _farkas_core_nogood(
    model: EventDomainModel,
    basis: WitnessProbeBasis,
    state: PartialAssignment,
    ray_entries: tuple[tuple[int, int, float], ...],
    rows: NodeRows,
) -> tuple[tuple[int, int], ...]:
    """Keep singleton literals that uniquely own a nonzero verified-ray row."""
    original = _nogood_from_state(state)
    groups = basis.event_groups + basis.obstacle_groups
    obstacle_keys = tuple(
        (options[0].obstacle_name, options[0].knot)
        for options in model.options[model.event_group_count:]
        if options and isinstance(options[0], ObstacleFaceAssignment)
    )
    aligned = (
        basis.event_order == model.event_order
        and basis.obstacle_group_keys == obstacle_keys
        and len(groups) == len(model.options)
        and all(len(group) == len(options) for group, options in zip(groups, model.options))
    )
    if aligned:
        for group, options in zip(groups, model.options):
            expected_keys = tuple(
                (option.witness, option.alternative)
                if isinstance(option, EventAssignment)
                else (option.face,)
                for option in options
            )
            if tuple(choice.choice_key for choice in group) != expected_keys:
                aligned = False
                break
    if not aligned:
        return original

    actual_active = np.asarray(jax.device_get(rows.active), dtype=bool)
    actual_C = np.asarray(jax.device_get(rows.C), dtype=np.float64)
    actual_D = np.asarray(jax.device_get(rows.D), dtype=np.float64)
    actual_lb = np.asarray(jax.device_get(rows.lb), dtype=np.float64)
    actual_ub = np.asarray(jax.device_get(rows.ub), dtype=np.float64)
    mandatory_active = np.asarray(
        jax.device_get(basis.mandatory_rows.active),
        dtype=bool,
    )
    if actual_active.shape != mandatory_active.shape:
        return original

    singleton_rows: list[tuple[int, int, NodeRows]] = []
    for group_index, mask in enumerate(state.allowed_masks):
        if not mask or mask & (mask - 1):
            continue
        option_index = mask.bit_length() - 1
        singleton_rows.append(
            (group_index, option_index, groups[group_index][option_index].rows)
        )

    core: set[tuple[int, int]] = set()
    for stage, row, value in ray_entries:
        if value == 0.0:
            continue
        if (
            stage < 0
            or row < 0
            or stage >= actual_active.shape[0]
            or row >= actual_active.shape[1]
            or not actual_active[stage, row]
        ):
            return original
        owners: list[tuple[int, int] | None] = []
        expected_rows: list[NodeRows] = []
        if mandatory_active[stage, row]:
            owners.append(None)
            expected_rows.append(basis.mandatory_rows)
        for group_index, option_index, choice_rows in singleton_rows:
            choice_active = np.asarray(
                jax.device_get(choice_rows.active),
                dtype=bool,
            )
            if choice_active[stage, row]:
                owners.append((group_index, option_index))
                expected_rows.append(choice_rows)
        if len(owners) != 1:
            return original
        expected = expected_rows[0]
        if not (
            np.array_equal(
                actual_C[stage, row],
                np.asarray(jax.device_get(expected.C))[stage, row],
            )
            and np.array_equal(
                actual_D[stage, row],
                np.asarray(jax.device_get(expected.D))[stage, row],
            )
            and actual_lb[stage, row]
            == float(np.asarray(jax.device_get(expected.lb))[stage, row])
            and actual_ub[stage, row]
            == float(np.asarray(jax.device_get(expected.ub))[stage, row])
        ):
            return original
        if owners[0] is not None:
            core.add(owners[0])
    return tuple(item for item in original if item in core)


def _learn_nogood(
    nogoods: list[tuple[tuple[int, int], ...]],
    candidate: tuple[tuple[int, int], ...],
) -> bool:
    candidate_set = frozenset(candidate)
    if any(frozenset(existing) <= candidate_set for existing in nogoods):
        return False
    nogoods[:] = [
        existing
        for existing in nogoods
        if not candidate_set < frozenset(existing)
    ]
    nogoods.append(candidate)
    return True


def _propagate_nogoods(
    model: EventDomainModel,
    state: PartialAssignment,
    nogoods: tuple[tuple[tuple[int, int], ...], ...]
    | list[tuple[tuple[int, int], ...]],
    probe: DomainProbe | None = None,
) -> tuple[DomainPropagation, int, bool]:
    propagation = propagate_domains(model, state, probe)
    removed = list(propagation.removed)
    unit_cuts = 0
    clause_conflict = False
    while not propagation.conflict:
        masks = list(propagation.state.allowed_masks)
        changed = False
        for nogood in nogoods:
            if any(not masks[group] & (1 << option) for group, option in nogood):
                continue
            unresolved = tuple(
                (group, option)
                for group, option in nogood
                if masks[group] != 1 << option
            )
            if not unresolved:
                clause_conflict = True
                conflict_masks = list(masks)
                if conflict_masks:
                    conflict_masks[nogood[0][0] if nogood else 0] = 0
                propagation = DomainPropagation(
                    PartialAssignment(tuple(conflict_masks)),
                    True,
                    tuple(removed),
                )
                break
            if len(unresolved) == 1:
                group, option = unresolved[0]
                masks[group] &= ~(1 << option)
                removed.append((group, option))
                unit_cuts += 1
                propagation = propagate_domains(
                    model,
                    PartialAssignment(tuple(masks)),
                )
                removed.extend(propagation.removed)
                changed = True
                break
        if propagation.conflict or not changed:
            break
    return (
        DomainPropagation(
            propagation.state,
            propagation.conflict,
            tuple(dict.fromkeys(removed)),
        ),
        unit_cuts,
        clause_conflict,
    )


def _conflict_from_evaluation(
    source: str,
    context: PartialAssignment,
    assumptions: tuple[TheoryLiteral, ...],
    rejected: TheoryLiteral | None,
    evaluation: _ProbeEvaluation,
    base: BaseQP,
    rows: NodeRows,
    task: EventGraphTask,
    eps_infeas: float,
    nogood: tuple[tuple[int, int], ...],
) -> TheoryConflict:
    if evaluation.probe is None:
        raise ValueError("certified conflict must retain its full probe result")
    certificate = evaluation.probe.certificate
    return TheoryConflict(
        source=source,
        context_masks=context.allowed_masks,
        assumptions=assumptions,
        rejected=rejected,
        nogood=nogood,
        verifier_version=_FARKAS_VERIFIER_VERSION,
        problem_fingerprint=_certificate_problem_fingerprint(
            base,
            rows,
            task,
            eps_infeas,
        ),
        eps_infeas=eps_infeas,
        dtype=str(np.dtype(base.Q.dtype)),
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
    certificate_state: PartialAssignment,
    assumptions: tuple[TheoryLiteral, ...],
    rejected: TheoryLiteral,
    summary: _CertificateSummary,
    base: BaseQP,
    rows: NodeRows,
    task: EventGraphTask,
    eps_infeas: float,
    nogood: tuple[tuple[int, int], ...],
) -> TheoryConflict:
    return TheoryConflict(
        source="literal-farkas",
        context_masks=context.allowed_masks,
        assumptions=assumptions,
        rejected=rejected,
        nogood=nogood,
        verifier_version=_FARKAS_VERIFIER_VERSION,
        problem_fingerprint=_certificate_problem_fingerprint(
            base,
            rows,
            task,
            eps_infeas,
        ),
        eps_infeas=eps_infeas,
        dtype=str(np.dtype(base.Q.dtype)),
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
    model: EventDomainModel,
    state: PartialAssignment,
    limit: int,
) -> tuple[int, ...]:
    candidates = sorted(
        (
            (
                0 if event_index < model.event_group_count else 1,
                -mask.bit_count(),
                event_index,
            )
            for event_index, mask in enumerate(state.allowed_masks)
            if mask.bit_count() > 1
        )
    )
    return tuple(event_index for _, _, event_index in candidates[:limit])


def _filter_literal_domains(
    task: EventGraphTask,
    model: EventDomainModel,
    basis: WitnessProbeBasis,
    nodes: list[_FrontierNode | None],
    runtime: _ProbeRuntime,
    config: TheorySolverConfig,
    counters: dict[str, int],
    conflicts: list[TheoryConflict],
    nogoods: list[tuple[tuple[int, int], ...]],
) -> tuple[
    set[tuple[int, int]],
    dict[tuple[int, int, int], float],
    dict[tuple[int, int, int], MapsStatus],
]:
    option_lower_bounds: dict[tuple[int, int, int], float] = {}
    option_statuses: dict[tuple[int, int, int], MapsStatus] = {}
    probed_groups: set[tuple[int, int]] = set()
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
            if runtime.prepared_rows is not None:
                selections = tuple(record.selection for record in records)
                if any(selection is None for selection in selections):
                    raise RuntimeError("prepared literal record lost its selection")
                summaries, row_sources = runtime.solve_certificates_prepared(
                    tuple(
                        selection
                        for selection in selections
                        if selection is not None
                    )
                )
            else:
                compiled = tuple(record.compiled for record in records)
                if any(item is None for item in compiled):
                    raise RuntimeError("legacy literal record lost its rows")
                row_sources = tuple(
                    item.rows for item in compiled if item is not None
                )
                summaries = runtime.solve_certificates(row_sources)
            for record, summary, row_source in zip(
                records,
                summaries,
                row_sources,
            ):
                key = (
                    record.parent_node_id,
                    record.event_index,
                    record.option_index,
                )
                if config.record_proof_trace:
                    option_statuses[key] = summary.status
                summary_bound = _valid_summary_lower_bound(summary)
                if summary_bound is not None:
                    # Later literal rounds only shrink this child domain.
                    option_lower_bounds[key] = max(
                        option_lower_bounds.get(key, -np.inf),
                        summary_bound,
                    )
                    counters["strong_branch_bound_probes"] += 1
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
                assumptions = singleton_literals(model, record.state)
                original_nogood = _nogood_from_state(record.state)
                actual_rows = _materialize_probe_rows(row_source)
                core_nogood = _farkas_core_nogood(
                    model,
                    basis,
                    record.state,
                    summary.ray_entries,
                    actual_rows,
                )
                counters["farkas_core_literals_removed"] += (
                    len(original_nogood) - len(core_nogood)
                )
                if _learn_nogood(nogoods, core_nogood):
                    counters["learned_nogoods"] += 1
                parent = nodes[record.parent_index]
                assert parent is not None
                conflicts.append(
                    _conflict_from_summary(
                        parent.state,
                        record.state,
                        assumptions,
                        rejected,
                        summary,
                        runtime.base,
                        actual_rows,
                        task,
                        config.eps_infeas,
                        core_nogood,
                    )
                )
                counters["literal_cuts"] += 1
                removed_any = True
            records.clear()

        for parent_index, node in enumerate(nodes):
            if node is None:
                continue
            for event_index in _literal_event_indices(
                model,
                node.state,
                config.literal_events_per_round,
            ):
                probed_groups.add((node.node_id, event_index))
                for option_index in range(len(model.options[event_index])):
                    if not node.state.allowed_masks[event_index] & (1 << option_index):
                        continue
                    propagation, unit_cuts, clause_conflict = _propagate_nogoods(
                        model,
                        node.state,
                        nogoods,
                        DomainProbe(event_index, 1 << option_index),
                    )
                    counters["nogood_unit_cuts"] += unit_cuts
                    counters["nogood_conflicts"] += int(clause_conflict)
                    if propagation.conflict:
                        assert pending_masks[parent_index] is not None
                        pending_masks[parent_index][event_index] &= ~(1 << option_index)
                        counters["logical_conflicts"] += 1
                        removed_any = True
                        continue
                    if runtime.prepared_rows is not None:
                        compiled = None
                        selection = normalize_witness_state_selection(
                            task,
                            runtime.prepared_rows,
                            model,
                            propagation.state,
                            probe_id=probe_serial,
                        )
                    else:
                        assignments = singleton_assignments(
                            model,
                            propagation.state,
                        )
                        obstacle_assignments = singleton_obstacle_assignments(
                            model,
                            propagation.state,
                        )
                        compiled = compile_witness_probe(
                            task,
                            basis,
                            assignments,
                            obstacle_assignments,
                            probe_id=probe_serial,
                        )
                        selection = None
                    probe_serial += 1
                    records.append(
                        _LiteralRecord(
                            parent_index,
                            node.node_id,
                            event_index,
                            option_index,
                            propagation.state,
                            compiled,
                            selection,
                        )
                    )
        flush_records()

        for parent_index, node in enumerate(nodes):
            if node is None:
                continue
            masks = pending_masks[parent_index]
            assert masks is not None
            propagation, unit_cuts, clause_conflict = _propagate_nogoods(
                model,
                PartialAssignment(tuple(masks)),
                nogoods,
            )
            counters["nogood_unit_cuts"] += unit_cuts
            counters["nogood_conflicts"] += int(clause_conflict)
            if propagation.conflict:
                counters["logical_conflicts"] += 1
                nodes[parent_index] = None
            else:
                nodes[parent_index] = _FrontierNode(
                    node.node_id,
                    node.depth,
                    propagation.state,
                    node.inherited_lower_bound,
                    node.primal_dive,
                )
        if not removed_any:
            break

    counters["strong_branch_groups"] += len(probed_groups)
    return probed_groups, option_lower_bounds, option_statuses


def _strong_branch_choice(
    model: EventDomainModel,
    node: _FrontierNode,
    parent_lower_bound: float,
    probed_groups: set[tuple[int, int]],
    option_lower_bounds: dict[tuple[int, int, int], float],
    order_quantum: float | None = None,
) -> tuple[int | None, float]:
    """Choose the probed partition with the strongest disjunctive bound."""
    candidates: list[tuple[_BoundOrderKey, int, int, int]] = []
    strongest_parent_bound = parent_lower_bound
    for node_id, group_index in probed_groups:
        if node_id != node.node_id:
            continue
        mask = node.state.allowed_masks[group_index]
        if not mask:
            continue
        child_bounds = tuple(
            max(
                parent_lower_bound,
                option_lower_bounds.get(
                    (node.node_id, group_index, option_index),
                    parent_lower_bound,
                ),
            )
            for option_index in range(len(model.options[group_index]))
            if mask & (1 << option_index)
        )
        aggregate = min(child_bounds)
        strongest_parent_bound = max(strongest_parent_bound, aggregate)
        if mask.bit_count() < 2:
            continue
        event_priority = int(group_index < model.event_group_count)
        candidates.append(
            (
                _bound_order_key(aggregate, order_quantum),
                event_priority,
                -mask.bit_count(),
                -group_index,
            )
        )
    if not candidates:
        return None, strongest_parent_bound
    best = max(candidates)
    if strongest_parent_bound <= parent_lower_bound:
        return None, strongest_parent_bound
    return -best[3], strongest_parent_bound


def _partition_probe_lower_bound(
    node: _FrontierNode,
    probe: DomainProbe,
    parent_lower_bound: float,
    option_lower_bounds: dict[tuple[int, int, int], float],
) -> float:
    option_bounds = tuple(
        option_lower_bounds.get(
            (node.node_id, probe.event_index, option_index),
            parent_lower_bound,
        )
        for option_index in range(
            node.state.allowed_masks[probe.event_index].bit_length()
        )
        if probe.keep_mask & (1 << option_index)
    )
    if not option_bounds:
        raise ValueError("branch partition contains no active option")
    return max(parent_lower_bound, min(option_bounds))


def _guided_partition_domain(
    node: _FrontierNode,
    group_index: int,
    parent_lower_bound: float,
    option_lower_bounds: dict[tuple[int, int, int], float],
    order_quantum: float | None,
) -> tuple[DomainProbe, DomainProbe]:
    mask = node.state.allowed_masks[group_index]
    option_indices = tuple(
        option_index
        for option_index in range(mask.bit_length())
        if mask & (1 << option_index)
    )
    if len(option_indices) < 2:
        raise ValueError("guided partition requires an unresolved group")
    preferred = min(
        option_indices,
        key=lambda option_index: (
            _bound_order_key(
                option_lower_bounds.get(
                    (node.node_id, group_index, option_index),
                    parent_lower_bound,
                ),
                order_quantum,
            ),
            option_index,
        ),
    )
    singleton = 1 << preferred
    return (
        DomainProbe(group_index, singleton),
        DomainProbe(group_index, mask ^ singleton),
    )


def _validate_leaf_candidate(
    task: EventGraphTask,
    base: BaseQP,
    rows: NodeRows,
    result: MapsResult,
    tolerance: float,
    require_continuous_obstacles: bool,
) -> TrajectoryValidation | None:
    if _maps_status(result) not in (
        MapsStatus.QP_CONVERGED,
        MapsStatus.VALIDATED_FEASIBLE,
    ):
        return None
    return _validate_primal_candidate(
        task,
        base,
        rows,
        result,
        tolerance,
        require_continuous_obstacles,
    )


def _validate_primal_candidate(
    task: EventGraphTask,
    base: BaseQP,
    rows: NodeRows,
    result: MapsResult,
    tolerance: float,
    require_continuous_obstacles: bool,
) -> TrajectoryValidation | None:
    """Validate a finite primal point without trusting solver status or duals."""
    qp_validation = validate_qp_result(base, rows, result, tolerance=tolerance)
    if not qp_validation.valid:
        return None
    validation = validate_trajectory(
        task,
        np.asarray(jax.device_get(result.x)),
        np.asarray(jax.device_get(result.u)),
        base,
        tolerance=tolerance,
        require_continuous_obstacles=require_continuous_obstacles,
    )
    return validation if validation.valid else None


def _obstacle_choice_margin(
    task: EventGraphTask,
    assignment: ObstacleFaceAssignment,
    point: np.ndarray,
) -> float:
    obstacle = next(
        item for item in task.obstacles if item.name == assignment.obstacle_name
    )
    center = np.asarray(obstacle.centers[assignment.knot], dtype=np.float64)
    half = (
        np.asarray(obstacle.half_extent, dtype=np.float64)
        + obstacle.margin
        + task.certification_margin
    )
    face = ObstacleFace(assignment.face)
    if face == ObstacleFace.LEFT:
        return float(center[0] - half[0] - point[0])
    if face == ObstacleFace.RIGHT:
        return float(point[0] - center[0] - half[0])
    if face == ObstacleFace.BELOW:
        return float(
            min(
                center[1] - half[1] - point[1],
                point[0] - center[0] + half[0],
                center[0] + half[0] - point[0],
            )
        )
    return float(
        min(
            point[1] - center[1] - half[1],
            point[0] - center[0] + half[0],
            center[0] + half[0] - point[0],
        )
    )


def _rounded_obstacle_completion(
    task: EventGraphTask,
    model: EventDomainModel,
    state: PartialAssignment,
    trajectory,
    fallback_face: ObstacleFace | None,
) -> tuple[ObstacleFaceAssignment, ...]:
    position = np.asarray(jax.device_get(trajectory), dtype=np.float64)[
        :, list(task.position_indices)
    ]
    result: list[ObstacleFaceAssignment] = []
    for group_index in range(model.event_group_count, len(model.options)):
        mask = state.allowed_masks[group_index]
        options = model.options[group_index]
        first = options[0]
        assert isinstance(first, ObstacleFaceAssignment)
        point = position[first.knot]
        margins = {
            ObstacleFace(option.face): _obstacle_choice_margin(
                task,
                option,
                point,
            )
            for option in options
        }
        candidates = tuple(
            option
            for option_index, option in enumerate(options)
            if mask & (1 << option_index)
        )
        if not candidates:
            raise ValueError("cannot round an empty obstacle domain")
        preferred = next(
            (
                option
                for option in candidates
                if fallback_face is not None
                and option.face == int(fallback_face)
            ),
            None,
        )
        best_margin = max(margins[ObstacleFace(option.face)] for option in candidates)
        if preferred is not None and best_margin < 0.0:
            chosen = preferred
        else:
            chosen = max(
                candidates,
                key=lambda option: (
                    margins[ObstacleFace(option.face)],
                    -option.face,
                ),
            )
        result.append(chosen)
    return tuple(result)


def _literal_rows_satisfied(
    rows: NodeRows,
    state: np.ndarray,
    control: np.ndarray,
    tolerance: float,
) -> bool:
    C = np.asarray(jax.device_get(rows.C), dtype=np.float64)
    D = np.asarray(jax.device_get(rows.D), dtype=np.float64)
    active = np.asarray(jax.device_get(rows.active), dtype=bool)
    lower = np.asarray(jax.device_get(rows.lb), dtype=np.float64)
    upper = np.asarray(jax.device_get(rows.ub), dtype=np.float64)
    if (
        state.shape != (C.shape[0], C.shape[-1])
        or control.shape != (D.shape[0], D.shape[-1])
        or not np.all(np.isfinite(state))
        or not np.all(np.isfinite(control))
    ):
        return False
    values = np.einsum("tmi,ti->tm", C, state) + np.einsum(
        "tmi,ti->tm",
        D,
        control,
    )
    satisfied = (values >= lower - tolerance) & (values <= upper + tolerance)
    return bool(np.all(np.where(active, satisfied, True)))


def _complete_satisfied_state(
    model: EventDomainModel,
    state: PartialAssignment,
    nogoods: list[tuple[tuple[int, int], ...]],
) -> PartialAssignment | None:
    """Find one support- and no-good-consistent singleton completion."""

    def visit(candidate: PartialAssignment) -> PartialAssignment | None:
        propagation, _, _ = _propagate_nogoods(model, candidate, nogoods)
        if propagation.conflict:
            return None
        unresolved = tuple(
            (
                mask.bit_count(),
                int(group_index >= model.event_group_count),
                group_index,
            )
            for group_index, mask in enumerate(propagation.state.allowed_masks)
            if mask.bit_count() > 1
        )
        if not unresolved:
            return propagation.state
        _, _, group_index = min(unresolved)
        mask = propagation.state.allowed_masks[group_index]
        for option_index in range(len(model.options[group_index])):
            bit = 1 << option_index
            if not mask & bit:
                continue
            child_masks = list(propagation.state.allowed_masks)
            child_masks[group_index] = bit
            completed = visit(PartialAssignment(tuple(child_masks)))
            if completed is not None:
                return completed
        return None

    return visit(state)


def _inspect_relaxation_candidate(
    task: EventGraphTask,
    base: BaseQP,
    model: EventDomainModel,
    basis: WitnessProbeBasis,
    state: PartialAssignment,
    nogoods: list[tuple[tuple[int, int], ...]],
    result: MapsResult,
    tolerance: float,
    require_continuous_obstacles: bool,
    accept_validated_max_iter_primals: bool,
    probe_id: int,
) -> tuple[_RelaxationCandidate | None, int | None]:
    status = _maps_status(result)
    if (
        status == MapsStatus.MAX_ITER
        and not accept_validated_max_iter_primals
    ):
        return None, None
    if status not in (
        MapsStatus.QP_CONVERGED,
        MapsStatus.MAX_ITER,
        MapsStatus.VALIDATED_FEASIBLE,
    ):
        return None, None
    trajectory = np.asarray(jax.device_get(result.x), dtype=np.float64)
    control = np.asarray(jax.device_get(result.u), dtype=np.float64)
    groups = basis.event_groups + basis.obstacle_groups
    if basis.event_order != model.event_order or len(groups) != len(model.options):
        return None, None
    satisfied_masks: list[int] = []
    for group_index, (group, options) in enumerate(zip(groups, model.options)):
        expected_keys = tuple(
            (option.witness, option.alternative)
            if isinstance(option, EventAssignment)
            else (option.face,)
            for option in options
        )
        expected_group_name = (
            f"event:{model.group_names[group_index]}"
            if group_index < model.event_group_count
            else model.group_names[group_index]
        )
        if (
            len(group) != len(options)
            or any(
                choice.group_name != expected_group_name
                for choice in group
            )
            or tuple(choice.choice_key for choice in group) != expected_keys
        ):
            return None, None
        allowed_mask = state.allowed_masks[group_index]
        satisfied_mask = 0
        for option_index, choice in enumerate(group):
            bit = 1 << option_index
            if allowed_mask & bit and _literal_rows_satisfied(
                choice.rows,
                trajectory,
                control,
                tolerance,
            ):
                satisfied_mask |= bit
        if not satisfied_mask:
            return (
                None,
                group_index if allowed_mask.bit_count() > 1 else None,
            )
        satisfied_masks.append(satisfied_mask)

    completed_state = _complete_satisfied_state(
        model,
        PartialAssignment(tuple(satisfied_masks)),
        nogoods,
    )
    if completed_state is None:
        branch_hint = next(
            (
                group_index
                for group_index, mask in enumerate(state.allowed_masks)
                if mask.bit_count() > 1
            ),
            None,
        )
        return None, branch_hint
    assignments = singleton_assignments(model, completed_state)
    obstacle_assignments = singleton_obstacle_assignments(model, completed_state)

    completed = compile_witness_probe(
        task,
        basis,
        assignments,
        obstacle_assignments,
        probe_id=probe_id,
    )
    validation = _validate_primal_candidate(
        task,
        base,
        completed.rows,
        result,
        tolerance,
        require_continuous_obstacles,
    )
    if validation is None:
        return None, None
    return (
        _RelaxationCandidate(
            assignments,
            obstacle_assignments,
            validation,
        ),
        None,
    )


def _literal_allowed(
    model: EventDomainModel,
    state: PartialAssignment,
    literal: TheoryLiteral,
) -> bool:
    for group_index, options in enumerate(model.options):
        for option_index, option in enumerate(options):
            if option == literal:
                return bool(state.allowed_masks[group_index] & (1 << option_index))
    return False


def _route_primal_seeds(
    base: BaseQP,
    task: EventGraphTask,
    limit: int,
) -> tuple[CompiledSchedule, ...]:
    """Build heuristic complete leaves; these seeds never remove a domain value."""
    if not task.obstacles or limit <= 0:
        return ()
    maximum_half_height = max(
        obstacle.half_extent[1] + obstacle.margin
        for obstacle in task.obstacles
    )
    wide_bias = maximum_half_height + 0.25
    routes = (
        RouteSeed("theory-direct", 0.0),
        RouteSeed("theory-soft-upper", 0.5 * wide_bias),
        RouteSeed("theory-soft-lower", -0.5 * wide_bias),
        RouteSeed("theory-wide-upper", wide_bias),
        RouteSeed("theory-wide-lower", -wide_bias),
    )
    Q_terminal = np.asarray(jax.device_get(base.Q[-1]), dtype=np.float64)
    q_terminal = np.asarray(jax.device_get(base.q[-1]), dtype=np.float64)
    try:
        terminal_reference = np.linalg.lstsq(
            0.5 * (Q_terminal + Q_terminal.T),
            -q_terminal,
            rcond=None,
        )[0]
    except np.linalg.LinAlgError:
        terminal_reference = np.asarray(jax.device_get(base.c[0]), dtype=np.float64)
    if not np.all(np.isfinite(terminal_reference)):
        terminal_reference = np.asarray(jax.device_get(base.c[0]), dtype=np.float64)
    try:
        schedules = produce_schedules(
            task,
            routes,
            initial_state=np.asarray(jax.device_get(base.c[0]), dtype=np.float64),
            terminal_position=terminal_reference[list(task.position_indices)],
            limit=limit,
        ).schedules
    except ValueError:
        return ()
    seeds: list[CompiledSchedule] = []
    for schedule in schedules:
        try:
            compiled = compile_schedule(base, task, schedule)
        except ValueError:
            continue
        seeds.append(compiled)
    return tuple(seeds)


def _validate_exact_base(base: BaseQP) -> None:
    validate_base_qp(base)
    arrays = (base.Q, base.q, base.R, base.r, base.M, base.A, base.B, base.c)
    if any(np.dtype(array.dtype) != np.dtype(np.float64) for array in arrays):
        raise TypeError("exact STL theory solving requires a fully float64 BaseQP")


def _assert_prepared_base_compatible(reference: BaseQP, base: BaseQP) -> None:
    for name in ("Q", "q", "R", "r", "M", "A", "B", "c"):
        expected = getattr(reference, name)
        actual = getattr(base, name)
        if actual.shape != expected.shape:
            raise ValueError(
                f"prepared STL base field {name} changed shape: "
                f"expected {expected.shape}, got {actual.shape}"
            )
        if np.dtype(actual.dtype) != np.dtype(expected.dtype):
            raise TypeError(
                f"prepared STL base field {name} changed dtype: "
                f"expected {expected.dtype}, got {actual.dtype}"
            )
    for name in ("Q", "R", "M", "A", "B"):
        expected_array = getattr(reference, name)
        actual_array = getattr(base, name)
        if actual_array is expected_array:
            continue
        expected, actual = jax.device_get((expected_array, actual_array))
        if not np.array_equal(np.asarray(actual), np.asarray(expected)):
            raise ValueError(
                f"prepared STL base field {name} is static and cannot change"
            )


@dataclass(frozen=True)
class PreparedTheoryProblem:
    """Reusable structural data for repeated exact solves of one STL task."""

    task: EventGraphTask
    config: TheorySolverConfig
    domain_model: EventDomainModel
    basis: WitnessProbeBasis
    prepared_rows: PreparedWitnessRows | None
    _runtime_templates: _PreparedRuntimeTemplates = field(repr=False)
    _base_template: BaseQP = field(repr=False)

    def solve(
        self,
        base: BaseQP,
        objective_offset: float | None = None,
    ) -> TheorySolveResult:
        """Solve with fresh search state and optionally updated affine terms."""
        _validate_exact_base(base)
        _assert_prepared_base_compatible(self._base_template, base)
        config = (
            self.config
            if objective_offset is None
            else replace(self.config, objective_offset=objective_offset)
        )
        return _solve_event_stl_miqp_impl(
            base,
            self.task,
            config,
            prepared_problem=self,
            runtime_templates=self._runtime_templates,
        )


def prepare_event_stl_miqp(
    base: BaseQP,
    task: EventGraphTask,
    config: TheorySolverConfig | None = None,
) -> PreparedTheoryProblem:
    """Prepare immutable structural data for repeated exact STL MIQP solves."""
    config = TheorySolverConfig() if config is None else config
    _validate_exact_base(base)
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    prepared_rows = (
        prepare_witness_rows(basis, model)
        if config.prepared_node_rows
        else None
    )
    runtime = _ProbeRuntime(
        base,
        task,
        basis,
        config,
        {},
        prepared_rows=prepared_rows,
    )
    runtime.synchronize_setup()
    return PreparedTheoryProblem(
        task=task,
        config=config,
        domain_model=model,
        basis=basis,
        prepared_rows=prepared_rows,
        _runtime_templates=_PreparedRuntimeTemplates(
            metric=runtime.metric,
            factor=runtime.factor,
            dual_factor=runtime.dual_factor,
            strong_convexity=runtime.strong_convexity,
            candidate_metric=runtime.candidate_metric,
            candidate_factor=runtime.candidate_factor,
            mixed_precision_available=runtime.mixed_precision_available,
        ),
        _base_template=base,
    )


def solve_event_stl_miqp(
    base: BaseQP,
    task: EventGraphTask,
    config: TheorySolverConfig | None = None,
) -> TheorySolveResult:
    """Solve the event-graph STL MIQP with exact logic branching and GPU probes.

    The exact sampled-time fragment covers temporal witnesses, target
    alternatives, precedence, dwell, always, restricted strong-until, and
    moving AABB outside-set face disjunctions. Continuous obstacle clearance is
    checked separately before a trajectory is accepted as an incumbent.
    """
    config = TheorySolverConfig() if config is None else config
    return _solve_event_stl_miqp_impl(base, task, config)


def _solve_event_stl_miqp_impl(
    base: BaseQP,
    task: EventGraphTask,
    config: TheorySolverConfig,
    *,
    prepared_problem: PreparedTheoryProblem | None = None,
    runtime_templates: _PreparedRuntimeTemplates | None = None,
) -> TheorySolveResult:
    started = time.perf_counter()
    timings = _TimingAccumulator()
    trace_recorder = _AnytimeTraceRecorder(
        enabled=config.record_anytime_trace,
        max_points=config.anytime_trace_max_points,
        started=started,
        objective_offset=config.objective_offset,
    )
    proof_recorder = _ProofTraceRecorder(
        enabled=config.record_proof_trace,
        max_points=config.proof_trace_max_points,
    )
    _validate_exact_base(base)
    counters = {
        "nodes_created": 1,
        "nodes_processed": 0,
        "logical_conflicts": 0,
        "certificate_prunes": 0,
        "bound_prunes": 0,
        "literal_probes": 0,
        "literal_cuts": 0,
        "strong_branch_bound_probes": 0,
        "strong_branch_groups": 0,
        "strong_branch_bound_prunes": 0,
        "farkas_core_literals_removed": 0,
        "learned_nogoods": 0,
        "nogood_unit_cuts": 0,
        "nogood_conflicts": 0,
        "primal_heuristic_attempts": 0,
        "primal_heuristic_successes": 0,
        "primal_guide_polishes": 0,
        "primal_leaf_polishes": 0,
        "primal_screen_candidates": 0,
        "primal_screen_batches": 0,
        "route_primal_rescue_batches": 0,
        "route_primal_rescue_lanes": 0,
        "route_primal_rescue_validated_max_iter": 0,
        "route_primal_rescue_successes": 0,
        "relaxation_completion_validated_max_iter": 0,
        "relaxation_completion_attempts": 0,
        "relaxation_completion_polishes": 0,
        "relaxation_completion_successes": 0,
        "relaxation_completion_closures": 0,
        "violation_branch_choices": 0,
        "leaf_attempts": 0,
        "validated_leaves": 0,
        "numerical_conflicts": 0,
        "probe_batches": 0,
        "probe_lanes": 0,
        "prepared_batches": 0,
        "prepared_lanes": 0,
        "padded_lanes": 0,
        "materialization_replays": 0,
        "probe_metadata_transfers": 0,
        "fp32_candidate_batches": 0,
        "fp32_candidate_lanes": 0,
        "fp64_bound_verifications": 0,
        "fp64_certificate_verifications": 0,
        "fp64_probe_recoveries": 0,
        "exact_polish_batches": 0,
        "exact_polish_lanes": 0,
        "fp32_polish_batches": 0,
        "fp32_polish_lanes": 0,
        "fp32_polish_accepted_lanes": 0,
        "fp32_polish_factor_failures": 0,
        "fp32_polish_numerical_rejections": 0,
        "fp32_polish_primal_rejections": 0,
        "fp32_polish_bound_rejections": 0,
        "fp64_polish_recovery_batches": 0,
        "fp64_polish_recoveries": 0,
        "frontier_waves": 0,
        "max_frontier_size": 1,
        "max_wave_nodes": 0,
        "branch_bundles_created": 0,
        "deferred_child_admissions": 0,
        "max_deferred_children": 0,
        "adaptive_partition_switches": 0,
        "compacted_branch_bundles": 0,
        "compacted_deferred_children": 0,
        "admission_budget_increases": 0,
        "admission_budget_decreases": 0,
        "min_child_admission_budget": min(
            config.effective_child_admission_budget,
            config.effective_frontier_wave_size,
        ),
        "max_child_admission_budget": min(
            config.effective_child_admission_budget,
            config.effective_frontier_wave_size,
        ),
        "numerical_nodes_parked": 0,
        "numerical_nodes_with_valid_bounds": 0,
        "first_valid_incumbent_ms": None,
        "first_valid_incumbent_search_ms": None,
        "first_valid_incumbent_nodes": None,
        "incumbent_updates": 0,
        "anytime_trace_points": 0,
        "anytime_trace_truncated": False,
    }
    trace_recorder.record(
        "solve_start",
        incumbent_source=None,
        frontier_wave=0,
        nodes_processed=0,
        frontier_size=0,
        incumbent_updates=0,
        objective=np.inf,
        lower_bound=-np.inf,
    )
    conflicts: list[TheoryConflict] = []
    nogoods: list[tuple[tuple[int, int], ...]] = []
    model = (
        build_event_domain_model(task, base=base)
        if prepared_problem is None
        else prepared_problem.domain_model
    )
    root_state = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        np.asarray(jax.device_get(base.c[0]), dtype=np.float64),
    )
    root_state = restrict_reachable_domains(
        model,
        task,
        root_state,
        base,
    )
    root = propagate_domains(model, root_state)
    if root.conflict:
        counters["logical_conflicts"] += 1
        elapsed_seconds = time.perf_counter() - started
        timings.setup_seconds = elapsed_seconds
        trace_recorder.record(
            "solve_end",
            incumbent_source=None,
            frontier_wave=0,
            nodes_processed=0,
            frontier_size=0,
            incumbent_updates=0,
            objective=np.inf,
            lower_bound=np.inf,
            relative_gap=0.0,
        )
        anytime_trace = trace_recorder.finish()
        counters["anytime_trace_points"] = (
            0 if anytime_trace is None else len(anytime_trace.points)
        )
        counters["anytime_trace_truncated"] = bool(
            anytime_trace is not None and anytime_trace.truncated
        )
        proof_trace = proof_recorder.finish()
        stats = TheorySolveStats(
            **counters,
            unresolved_leaves=0,
            **_timing_breakdown_ms(timings, elapsed_seconds),
            elapsed_ms=1e3 * elapsed_seconds,
        )
        return TheorySolveResult(
            TheorySolveStatus.INFEASIBLE,
            np.inf,
            np.inf,
            0.0,
            (),
            (),
            None,
            None,
            (),
            stats,
            anytime_trace,
            proof_trace,
        )

    basis = (
        compile_witness_probe_basis(base, task)
        if prepared_problem is None
        else prepared_problem.basis
    )
    prepared_rows = (
        (
            prepare_witness_rows(basis, model)
            if prepared_problem is None
            else prepared_problem.prepared_rows
        )
        if config.prepared_node_rows
        else None
    )
    runtime = _ProbeRuntime(
        base,
        task,
        basis,
        config,
        counters,
        timings,
        prepared_rows=prepared_rows,
        templates=runtime_templates,
    )
    order_quantum = config.effective_bound_order_quantum
    active_partition_strategy = (
        "categorical"
        if config.branch_partition_strategy == "adaptive"
        else config.branch_partition_strategy
    )
    frontier: list[_FrontierHeapItem] = []
    serial = 0
    root_node = _FrontierNode(
        0,
        0,
        root.state,
        -np.inf,
        config.branch_partition_strategy == "hybrid",
    )
    heappush(frontier, _frontier_heap_item(root_node, serial, order_quantum))
    next_node_id = 1
    deferred_children_open = 0
    child_admission_budget = min(
        config.effective_child_admission_budget,
        config.effective_frontier_wave_size,
    )
    incumbent_objective = np.inf
    incumbent_assignments: tuple[EventAssignment, ...] = ()
    incumbent_obstacle_assignments: tuple[ObstacleFaceAssignment, ...] = ()
    incumbent_result: MapsResult | None = None
    incumbent_validation: TrajectoryValidation | None = None
    unresolved: list[float] = []
    closed_partition_bounds: list[float] = []
    current_trace_lower_bound = -np.inf

    def record_incumbent_update(source: str) -> None:
        counters["incumbent_updates"] += 1
        if counters["first_valid_incumbent_nodes"] is None:
            now = time.perf_counter()
            counters["first_valid_incumbent_ms"] = 1e3 * (now - started)
            if trace_recorder.search_started is not None:
                counters["first_valid_incumbent_search_ms"] = 1e3 * (
                    now - trace_recorder.search_started
                )
            counters["first_valid_incumbent_nodes"] = counters["nodes_processed"]
        trace_recorder.record(
            "incumbent_update",
            incumbent_source=source,
            frontier_wave=counters["frontier_waves"],
            nodes_processed=counters["nodes_processed"],
            frontier_size=len(frontier),
            incumbent_updates=counters["incumbent_updates"],
            objective=incumbent_objective,
            lower_bound=current_trace_lower_bound,
            deferred_children=deferred_children_open,
            numerical_parked_total=counters["numerical_nodes_parked"],
            fp64_recovery_total=counters["fp64_probe_recoveries"],
            unresolved_count=len(unresolved),
            closed_count=len(closed_partition_bounds),
        )
    route_primal_seeds = _route_primal_seeds(
        base,
        task,
        (
            config.primal_heuristic_candidates
            if (
                config.primal_heuristic_attempts > 0
                or config.route_primal_rescue_lanes > 0
            )
            else 0
        ),
    )
    runtime.synchronize_setup()
    _block_until_ready_tree(tuple(seed.rows for seed in route_primal_seeds))
    timings.setup_seconds = time.perf_counter() - started
    trace_recorder.mark_search_started()
    trace_recorder.record(
        "search_start",
        incumbent_source=None,
        frontier_wave=0,
        nodes_processed=0,
        frontier_size=len(frontier),
        incumbent_updates=0,
        objective=np.inf,
        lower_bound=-np.inf,
        deferred_children=deferred_children_open,
        admission_budget=child_admission_budget,
        next_admission_budget=child_admission_budget,
    )

    route_primal_seeds = tuple(
        seed
        for seed in route_primal_seeds
        if all(
            _literal_allowed(model, root.state, assignment)
            for assignment in seed.schedule.assignments
        )
    )
    if route_primal_seeds and (
        config.primal_heuristic_attempts > 0
        or config.route_primal_rescue_lanes > 0
    ):
        screened_routes = runtime.screen_route_candidates(route_primal_seeds)
        route_scores = original_candidate_scores(
            base,
            tuple(seed.rows for seed in route_primal_seeds),
            screened_routes,
            residual_weight=config.maps.screen_residual_weight,
        )
        ranked_routes = tuple(
            int(index)
            for index in np.argsort(route_scores, kind="stable")
            if np.isfinite(route_scores[index])
        )
        if config.route_primal_rescue_lanes > 0:
            rescue_indices = ranked_routes[:config.route_primal_rescue_lanes]
            rescue_results = runtime.rescue_route_primals(
                tuple(route_primal_seeds[index].rows for index in rescue_indices),
                tuple(
                    jax.tree.map(
                        lambda value, index=index: value[index],
                        screened_routes,
                    )
                    for index in rescue_indices
                ),
            )
            rescue_incumbent = None
            for route_index, rescue_result in zip(
                rescue_indices,
                rescue_results,
            ):
                if rescue_result is None:
                    continue
                rescue_status = _maps_status(rescue_result)
                if (
                    rescue_status == MapsStatus.MAX_ITER
                    and not config.accept_validated_max_iter_primals
                ):
                    continue
                if rescue_status not in (
                    MapsStatus.QP_CONVERGED,
                    MapsStatus.MAX_ITER,
                    MapsStatus.VALIDATED_FEASIBLE,
                ):
                    continue
                seed = route_primal_seeds[route_index]
                with timings.validation():
                    obstacle_candidate = _rounded_obstacle_completion(
                        task,
                        model,
                        root.state,
                        rescue_result.x,
                        None,
                    )
                    exact_rows = compile_witness_probe(
                        task,
                        basis,
                        seed.schedule.assignments,
                        obstacle_candidate,
                        probe_id=-(route_index + 1),
                    ).rows
                    rescue_validation = _validate_primal_candidate(
                        task,
                        base,
                        exact_rows,
                        rescue_result,
                        config.maps.original_tolerance,
                        config.require_continuous_obstacle_validation,
                    )
                if rescue_validation is None:
                    continue
                counters["route_primal_rescue_successes"] += 1
                if rescue_status == MapsStatus.MAX_ITER:
                    counters["route_primal_rescue_validated_max_iter"] += 1
                with timings.validation():
                    objective_error = _host_float(
                        quadratic_objective_roundoff_bound(
                            base,
                            rescue_result.x,
                            rescue_result.u,
                        )
                    )
                    objective_upper = (
                        _host_float(rescue_result.objective) + objective_error
                    )
                if not np.isfinite(objective_upper):
                    continue
                if (
                    rescue_incumbent is None
                    or objective_upper < rescue_incumbent[0]
                ):
                    rescue_incumbent = (
                        objective_upper,
                        seed,
                        obstacle_candidate,
                        rescue_result,
                        rescue_validation,
                    )
            if (
                rescue_incumbent is not None
                and rescue_incumbent[0] < incumbent_objective
            ):
                (
                    incumbent_objective,
                    rescue_seed,
                    incumbent_obstacle_assignments,
                    rescue_result,
                    incumbent_validation,
                ) = rescue_incumbent
                incumbent_assignments = rescue_seed.schedule.assignments
                incumbent_result = rescue_result._replace(
                    status=jnp.asarray(
                        MapsStatus.VALIDATED_FEASIBLE,
                        dtype=jnp.int32,
                    )
                )
                record_incumbent_update("route_primal_rescue")

        for route_index in ranked_routes:
            if (
                counters["primal_heuristic_attempts"]
                >= config.primal_heuristic_attempts
            ):
                break
            seed = route_primal_seeds[route_index]
            screened_lane = jax.tree.map(
                lambda value: value[route_index],
                screened_routes,
            )
            counters["primal_heuristic_attempts"] += 1
            counters["primal_guide_polishes"] += 1
            guide_evaluation = runtime.polish(seed.rows, screened_lane)
            guide_result = guide_evaluation.probe.result
            if _maps_status(guide_result) not in (
                MapsStatus.QP_CONVERGED,
                MapsStatus.VALIDATED_FEASIBLE,
            ):
                continue
            with timings.validation():
                obstacle_candidate = _rounded_obstacle_completion(
                    task,
                    model,
                    root.state,
                    guide_result.x,
                    None,
                )
                exact_rows = compile_witness_probe(
                    task,
                    basis,
                    seed.schedule.assignments,
                    obstacle_candidate,
                    probe_id=-(counters["primal_heuristic_attempts"] + 1),
                ).rows
                heuristic_validation = _validate_leaf_candidate(
                    task,
                    base,
                    exact_rows,
                    guide_result,
                    config.maps.original_tolerance,
                    config.require_continuous_obstacle_validation,
                )
            heuristic_result = guide_result
            if heuristic_validation is None and config.use_exact_leaf_polish:
                counters["primal_leaf_polishes"] += 1
                leaf_evaluation = runtime.polish(
                    exact_rows,
                    guide_result,
                    primal_only=True,
                )
                heuristic_result = leaf_evaluation.probe.result
                with timings.validation():
                    heuristic_validation = _validate_leaf_candidate(
                        task,
                        base,
                        exact_rows,
                        heuristic_result,
                        config.maps.original_tolerance,
                        config.require_continuous_obstacle_validation,
                    )
            if heuristic_validation is None:
                continue
            with timings.validation():
                objective_error = _host_float(
                    quadratic_objective_roundoff_bound(
                        base,
                        heuristic_result.x,
                        heuristic_result.u,
                    )
                )
                objective_upper = (
                    _host_float(heuristic_result.objective) + objective_error
                )
            if not np.isfinite(objective_upper):
                continue
            counters["primal_heuristic_successes"] += 1
            if objective_upper < incumbent_objective:
                incumbent_objective = objective_upper
                incumbent_assignments = seed.schedule.assignments
                incumbent_obstacle_assignments = obstacle_candidate
                incumbent_result = heuristic_result._replace(
                    status=jnp.asarray(
                        MapsStatus.VALIDATED_FEASIBLE,
                        dtype=jnp.int32,
                    )
                )
                incumbent_validation = heuristic_validation
                record_incumbent_update("route_heuristic")
            break
        del screened_routes, route_scores, ranked_routes
    route_primal_seeds = ()

    while frontier and counters["nodes_processed"] < config.max_nodes:
        if config.record_anytime_trace:
            current_trace_lower_bound = _anytime_partition_lower_bound(
                frontier,
                unresolved,
                closed_partition_bounds,
                incumbent_objective,
            )
        parked_before_wave = counters["numerical_nodes_parked"]
        recoveries_before_wave = counters["fp64_probe_recoveries"]
        strong_probes_before_wave = counters["strong_branch_bound_probes"]
        strong_prunes_before_wave = counters["strong_branch_bound_prunes"]
        bound_prunes_before_wave = counters["bound_prunes"]
        counters["frontier_waves"] += 1
        counters["max_frontier_size"] = max(
            counters["max_frontier_size"],
            len(frontier),
        )
        page: list[_FrontierNode | None] = []
        remaining_capacity = config.max_nodes - counters["nodes_processed"]
        wave_capacity = min(
            config.effective_frontier_wave_size,
            remaining_capacity,
        )
        wave_admission_budget = min(child_admission_budget, wave_capacity)
        deferred_admission_attempts = 0
        held_bundles: list[_FrontierHeapItem] = []
        while frontier and len(page) < wave_capacity:
            priority_key, entry_serial, entry = heappop(frontier)
            priority = entry.inherited_lower_bound
            allowance = (
                _objective_allowance(
                    incumbent_objective,
                    config.objective_tolerance,
                    config.objective_offset,
                )
                if np.isfinite(incumbent_objective)
                else 0.0
            )
            if (
                np.isfinite(incumbent_objective)
                and priority >= incumbent_objective - allowance
            ):
                partition_count = (
                    len(entry.branches)
                    if isinstance(entry, _BranchBundle)
                    else 1
                )
                counters["bound_prunes"] += partition_count
                closed_partition_bounds.append(priority)
                if isinstance(entry, _BranchBundle):
                    deferred_children_open -= len(entry.branches)
                continue
            if not isinstance(entry, _BranchBundle):
                page.append(entry)
                continue
            if (
                deferred_admission_attempts
                >= wave_admission_budget
            ):
                held_bundles.append((priority_key, entry_serial, entry))
                continue

            branch, continuation = entry.admit_one()
            deferred_admission_attempts += 1
            deferred_children_open -= 1
            counters["deferred_child_admissions"] += 1
            if continuation is not None:
                serial += 1
                heappush(
                    frontier,
                    _frontier_heap_item(continuation, serial, order_quantum),
                )
            propagation, unit_cuts, clause_conflict = _propagate_nogoods(
                model,
                entry.state,
                nogoods,
                branch.probe,
            )
            counters["nogood_unit_cuts"] += unit_cuts
            counters["nogood_conflicts"] += int(clause_conflict)
            if propagation.conflict:
                counters["logical_conflicts"] += 1
                continue
            child = _FrontierNode(
                next_node_id,
                entry.child_depth,
                propagation.state,
                branch.inherited_lower_bound,
                branch.primal_dive,
            )
            next_node_id += 1
            counters["nodes_created"] += 1
            page.append(child)
        for held in held_bundles:
            heappush(frontier, held)
        counters["max_wave_nodes"] = max(counters["max_wave_nodes"], len(page))

        for page_index, node in enumerate(page):
            if node is None or not nogoods:
                continue
            propagation, unit_cuts, clause_conflict = _propagate_nogoods(
                model,
                node.state,
                nogoods,
            )
            counters["nogood_unit_cuts"] += unit_cuts
            counters["nogood_conflicts"] += int(clause_conflict)
            if propagation.conflict:
                counters["logical_conflicts"] += 1
                page[page_index] = None
            else:
                page[page_index] = _FrontierNode(
                    node.node_id,
                    node.depth,
                    propagation.state,
                    node.inherited_lower_bound,
                    node.primal_dive,
                )

        (
            probed_groups,
            strong_option_bounds,
            strong_option_statuses,
        ) = _filter_literal_domains(
            task,
            model,
            basis,
            page,
            runtime,
            config,
            counters,
            conflicts,
            nogoods,
        )
        active_nodes = [node for node in page if node is not None]
        if runtime.prepared_rows is not None:
            node_selections = tuple(
                normalize_witness_state_selection(
                    task,
                    runtime.prepared_rows,
                    model,
                    node.state,
                    probe_id=node.node_id,
                )
                for node in active_nodes
            )
            legacy_rows: tuple[NodeRows, ...] = ()
        else:
            node_selections = ()
            legacy_rows = tuple(
                compile_witness_probe(
                    task,
                    basis,
                    singleton_assignments(model, node.state),
                    singleton_obstacle_assignments(model, node.state),
                    probe_id=node.node_id,
                ).rows
                for node in active_nodes
            )
        remaining_primal_lanes = (
            config.primal_heuristic_attempts
            - counters["primal_heuristic_attempts"]
            if not np.isfinite(incumbent_objective)
            else 0
        )
        remaining_completion_lanes = (
            config.relaxation_completion_attempts
            - counters["relaxation_completion_attempts"]
        )
        completion_node_ids: set[int] = set()
        need_full_list: list[bool] = []
        for node in active_nodes:
            leaf = all(
                mask.bit_count() == 1 for mask in node.state.allowed_masks
            )
            need_primal = not leaf and remaining_primal_lanes > 0
            unresolved_events = sum(
                mask.bit_count() > 1
                for mask in node.state.allowed_masks[:model.event_group_count]
            )
            need_completion = (
                not leaf
                and remaining_completion_lanes > 0
                and unresolved_events
                <= config.relaxation_completion_max_unresolved_events
            )
            if need_completion:
                completion_node_ids.add(node.node_id)
            need_full_list.append(leaf or need_primal or need_completion)
            remaining_primal_lanes -= int(need_primal)
            remaining_completion_lanes -= int(need_completion)
        need_full = tuple(need_full_list)
        if runtime.prepared_rows is not None:
            evaluations, probe_row_sources = runtime.solve_prepared(
                node_selections,
                need_full,
            )
        else:
            evaluations = runtime.solve(legacy_rows, need_full)
            probe_row_sources = legacy_rows
        wave_partition_lifts: list[float] = []
        wave_branch_points = 0
        if config.record_proof_trace:
            wave_node_qp_converged = sum(
                evaluation.status == MapsStatus.QP_CONVERGED
                for evaluation in evaluations
            )
            wave_node_max_iter = sum(
                evaluation.status == MapsStatus.MAX_ITER
                for evaluation in evaluations
            )
            wave_node_other_status = (
                len(evaluations)
                - wave_node_qp_converged
                - wave_node_max_iter
            )
            wave_node_valid_bounds = sum(
                _valid_lower_bound(evaluation) is not None
                for evaluation in evaluations
            )

        completion_inspections: dict[
            int,
            tuple[
                tuple[tuple[tuple[int, int], ...], ...],
                _RelaxationCandidate | None,
                int | None,
            ],
        ] = {}
        prepolished_completions: dict[int, _ProbeEvaluation] = {}
        remaining_completion_polishes = (
            config.relaxation_completion_polish_attempts
            - counters["relaxation_completion_polishes"]
        )
        if remaining_completion_polishes > 1:
            polish_specs: list[
                tuple[_FrontierNode, NodeRows, _ProbeEvaluation]
            ] = []
            for node, row_source, evaluation in zip(
                active_nodes,
                probe_row_sources,
                evaluations,
            ):
                if (
                    node.node_id not in completion_node_ids
                    or evaluation.probe is None
                    or _is_certified_infeasible(evaluation)
                ):
                    continue
                preliminary_bound = node.inherited_lower_bound
                valid_bound = _valid_lower_bound(evaluation)
                if valid_bound is not None:
                    preliminary_bound = max(preliminary_bound, valid_bound)
                if (
                    np.isfinite(incumbent_objective)
                    and preliminary_bound
                    >= incumbent_objective
                    - _objective_allowance(
                        incumbent_objective,
                        config.objective_tolerance,
                        config.objective_offset,
                    )
                ):
                    continue
                with timings.validation():
                    candidate, violation_group = _inspect_relaxation_candidate(
                        task,
                        base,
                        model,
                        basis,
                        node.state,
                        nogoods,
                        evaluation.probe.result,
                        config.maps.original_tolerance,
                        config.require_continuous_obstacle_validation,
                        config.accept_validated_max_iter_primals,
                        node.node_id,
                    )
                completion_inspections[node.node_id] = (
                    tuple(nogoods),
                    candidate,
                    violation_group,
                )
                if candidate is not None or violation_group is not None:
                    continue
                with timings.validation():
                    actual_rows = _materialize_probe_rows(row_source)
                    needs_polish = not validate_qp_result(
                        base,
                        actual_rows,
                        evaluation.probe.result,
                        tolerance=config.maps.original_tolerance,
                    ).valid
                if needs_polish:
                    polish_specs.append((node, actual_rows, evaluation))
                if len(polish_specs) >= remaining_completion_polishes:
                    break
            if len(polish_specs) > 1:
                polished = runtime.polish_batch(
                    tuple(rows for _, rows, _ in polish_specs),
                    tuple(
                        evaluation.probe.result
                        for _, _, evaluation in polish_specs
                    ),
                )
                counters["relaxation_completion_polishes"] += len(polish_specs)
                prepolished_completions = {
                    node.node_id: evaluation
                    for (node, _, _), evaluation in zip(polish_specs, polished)
                }

        for node, row_source, evaluation in zip(
            active_nodes,
            probe_row_sources,
            evaluations,
        ):
            counters["nodes_processed"] += 1
            assumptions = singleton_literals(model, node.state)
            if _is_certified_infeasible(evaluation):
                counters["certificate_prunes"] += 1
                assert evaluation.probe is not None
                ray_entries = _sparse_ray(evaluation.probe.certificate.ray)
                original_nogood = _nogood_from_state(node.state)
                actual_rows = _materialize_probe_rows(row_source)
                core_nogood = _farkas_core_nogood(
                    model,
                    basis,
                    node.state,
                    ray_entries,
                    actual_rows,
                )
                counters["farkas_core_literals_removed"] += (
                    len(original_nogood) - len(core_nogood)
                )
                if _learn_nogood(nogoods, core_nogood):
                    counters["learned_nogoods"] += 1
                conflicts.append(
                    _conflict_from_evaluation(
                        "node-farkas",
                        node.state,
                        assumptions,
                        None,
                        evaluation,
                        base,
                        actual_rows,
                        task,
                        config.eps_infeas,
                        core_nogood,
                    )
                )
                continue

            numerical_bound = _valid_lower_bound(evaluation)
            expansion_evaluation = evaluation
            if (
                evaluation.status in _NUMERICAL_PROBE_STATUSES
                and numerical_bound is not None
            ):
                counters["numerical_nodes_with_valid_bounds"] += 1
            node_lower_bound = node.inherited_lower_bound
            if numerical_bound is not None:
                node_lower_bound = max(node_lower_bound, numerical_bound)
            qp_relaxation_lower_bound = node_lower_bound
            branch_group, node_lower_bound = _strong_branch_choice(
                model,
                node,
                node_lower_bound,
                probed_groups,
                strong_option_bounds,
                order_quantum,
            )
            branch_source = (
                "strong_bound" if branch_group is not None else "default"
            )
            if (
                np.isfinite(incumbent_objective)
                and node_lower_bound
                >= incumbent_objective
                - _objective_allowance(
                    incumbent_objective,
                    config.objective_tolerance,
                    config.objective_offset,
                )
            ):
                counters["bound_prunes"] += 1
                closed_partition_bounds.append(node_lower_bound)
                continue

            leaf = all(mask.bit_count() == 1 for mask in node.state.allowed_masks)
            if (
                not leaf
                and node.node_id in completion_node_ids
                and evaluation.probe is not None
            ):
                counters["relaxation_completion_attempts"] += 1
                cached_inspection = completion_inspections.get(node.node_id)
                if (
                    cached_inspection is not None
                    and cached_inspection[0] == tuple(nogoods)
                ):
                    _, relaxation_candidate, violation_group = cached_inspection
                else:
                    with timings.validation():
                        relaxation_candidate, violation_group = (
                            _inspect_relaxation_candidate(
                                task,
                                base,
                                model,
                                basis,
                                node.state,
                                nogoods,
                                evaluation.probe.result,
                                config.maps.original_tolerance,
                                config.require_continuous_obstacle_validation,
                                config.accept_validated_max_iter_primals,
                                node.node_id,
                            )
                        )
                candidate_result = evaluation.probe.result
                prepolished_evaluation = prepolished_completions.get(
                    node.node_id
                )
                should_polish_completion = False
                if (
                    relaxation_candidate is None
                    and violation_group is None
                    and (
                        prepolished_evaluation is not None
                        or counters["relaxation_completion_polishes"]
                        < config.relaxation_completion_polish_attempts
                    )
                ):
                    with timings.validation():
                        actual_rows = _materialize_probe_rows(row_source)
                        should_polish_completion = not validate_qp_result(
                            base,
                            actual_rows,
                            candidate_result,
                            tolerance=config.maps.original_tolerance,
                        ).valid
                if should_polish_completion:
                    polished_evaluation = prepolished_evaluation
                    if polished_evaluation is None:
                        counters["relaxation_completion_polishes"] += 1
                        polished_evaluation = runtime.polish(
                            actual_rows,
                            candidate_result,
                        )
                    candidate_result = polished_evaluation.probe.result
                    if _is_unverified_numerical(expansion_evaluation):
                        expansion_evaluation = polished_evaluation
                    polished_bound = _valid_lower_bound(polished_evaluation)
                    if polished_bound is not None:
                        node_lower_bound = max(node_lower_bound, polished_bound)
                    with timings.validation():
                        relaxation_candidate, violation_group = (
                            _inspect_relaxation_candidate(
                                task,
                                base,
                                model,
                                basis,
                                node.state,
                                nogoods,
                                candidate_result,
                                config.maps.original_tolerance,
                                config.require_continuous_obstacle_validation,
                                config.accept_validated_max_iter_primals,
                                node.node_id,
                            )
                        )
                    if (
                        np.isfinite(incumbent_objective)
                        and node_lower_bound
                        >= incumbent_objective
                        - _objective_allowance(
                            incumbent_objective,
                            config.objective_tolerance,
                            config.objective_offset,
                        )
                    ):
                        counters["bound_prunes"] += 1
                        closed_partition_bounds.append(node_lower_bound)
                        continue
                if (
                    config.use_violation_branching
                    and violation_group is not None
                ):
                    branch_group = violation_group
                    branch_source = "violation"
                    counters["violation_branch_choices"] += 1
                if relaxation_candidate is not None:
                    with timings.validation():
                        objective_error = _host_float(
                            quadratic_objective_roundoff_bound(
                                base,
                                candidate_result.x,
                                candidate_result.u,
                            )
                        )
                        objective_upper = (
                            _host_float(candidate_result.objective) + objective_error
                        )
                    if np.isfinite(objective_upper):
                        if _maps_status(candidate_result) == MapsStatus.MAX_ITER:
                            counters[
                                "relaxation_completion_validated_max_iter"
                            ] += 1
                        counters["relaxation_completion_successes"] += 1
                        if objective_upper < incumbent_objective:
                            incumbent_objective = objective_upper
                            incumbent_assignments = relaxation_candidate.assignments
                            incumbent_obstacle_assignments = (
                                relaxation_candidate.obstacle_assignments
                            )
                            incumbent_result = candidate_result._replace(
                                status=jnp.asarray(
                                    MapsStatus.VALIDATED_FEASIBLE,
                                    dtype=jnp.int32,
                                )
                            )
                            incumbent_validation = relaxation_candidate.validation
                            record_incumbent_update("relaxation_completion")
                        allowance = _objective_allowance(
                            objective_upper,
                            config.objective_tolerance,
                            config.objective_offset,
                        )
                        if node_lower_bound > objective_upper + allowance:
                            counters["numerical_conflicts"] += 1
                            unresolved.append(-np.inf)
                            continue
                        if _gap_closed(
                            objective_upper,
                            node_lower_bound,
                            config.objective_tolerance,
                            config.objective_offset,
                        ):
                            counters["relaxation_completion_closures"] += 1
                            closed_partition_bounds.append(node_lower_bound)
                            continue
            if (
                not leaf
                and not np.isfinite(incumbent_objective)
                and counters["primal_heuristic_attempts"]
                < config.primal_heuristic_attempts
                and evaluation.probe is not None
            ):
                event_completion = preferred_event_completion(model, node.state)
                heuristic_specs: list[
                    tuple[
                        tuple[EventAssignment, ...],
                        tuple[ObstacleFaceAssignment, ...] | None,
                        NodeRows | None,
                    ]
                ] = []
                if event_completion is not None:
                    modes: tuple[ObstacleFace | None, ...] = (
                        (None, ObstacleFace.ABOVE, ObstacleFace.BELOW)
                        if task.obstacles
                        else (None,)
                    )
                    with timings.validation():
                        heuristic_specs.extend(
                            (
                                event_completion,
                                _rounded_obstacle_completion(
                                    task,
                                    model,
                                    node.state,
                                    evaluation.probe.result.x,
                                    fallback_face,
                                ),
                                None,
                            )
                            for fallback_face in modes
                        )
                tried_completions: set[
                    tuple[
                        tuple[EventAssignment, ...],
                        tuple[ObstacleFaceAssignment, ...],
                    ]
                ] = set()
                for event_candidate, obstacle_candidate, guide_rows in heuristic_specs:
                    if (
                        counters["primal_heuristic_attempts"]
                        >= config.primal_heuristic_attempts
                    ):
                        break
                    warm_start = evaluation.probe.result
                    if guide_rows is not None:
                        counters["primal_guide_polishes"] += 1
                        guide_evaluation = runtime.polish(
                            guide_rows,
                            warm_start,
                            primal_only=True,
                        )
                        warm_start = guide_evaluation.probe.result
                        with timings.validation():
                            obstacle_candidate = _rounded_obstacle_completion(
                                task,
                                model,
                                node.state,
                                warm_start.x,
                                None,
                            )
                    assert obstacle_candidate is not None
                    completion_key = (event_candidate, obstacle_candidate)
                    if completion_key in tried_completions:
                        continue
                    tried_completions.add(completion_key)
                    heuristic_rows = compile_witness_probe(
                        task,
                        basis,
                        event_candidate,
                        obstacle_candidate,
                        probe_id=-(counters["primal_heuristic_attempts"] + 1),
                    ).rows
                    counters["primal_heuristic_attempts"] += 1
                    counters["primal_leaf_polishes"] += 1
                    heuristic_evaluation = runtime.polish(
                        heuristic_rows,
                        warm_start,
                        primal_only=True,
                    )
                    heuristic_candidate = heuristic_evaluation.probe.result
                    with timings.validation():
                        heuristic_validation = _validate_leaf_candidate(
                            task,
                            base,
                            heuristic_rows,
                            heuristic_candidate,
                            config.maps.original_tolerance,
                            config.require_continuous_obstacle_validation,
                        )
                    if heuristic_validation is None:
                        continue
                    with timings.validation():
                        objective_error = _host_float(
                            quadratic_objective_roundoff_bound(
                                base,
                                heuristic_candidate.x,
                                heuristic_candidate.u,
                            )
                        )
                        objective_upper = (
                            _host_float(heuristic_candidate.objective)
                            + objective_error
                        )
                    if not np.isfinite(objective_upper):
                        continue
                    counters["primal_heuristic_successes"] += 1
                    incumbent_objective = objective_upper
                    incumbent_assignments = event_candidate
                    incumbent_obstacle_assignments = obstacle_candidate
                    incumbent_result = heuristic_candidate._replace(
                        status=jnp.asarray(
                            MapsStatus.VALIDATED_FEASIBLE,
                            dtype=jnp.int32,
                        )
                    )
                    incumbent_validation = heuristic_validation
                    record_incumbent_update("primal_heuristic")
                    break
            if leaf:
                counters["leaf_attempts"] += 1
                candidate_evaluation = evaluation
                if candidate_evaluation.probe is None:
                    raise RuntimeError("leaf probe was not materialized")
                candidate = candidate_evaluation.probe.result
                actual_rows = _materialize_probe_rows(row_source)
                with timings.validation():
                    validation = _validate_leaf_candidate(
                        task,
                        base,
                        actual_rows,
                        candidate,
                        config.maps.original_tolerance,
                        config.require_continuous_obstacle_validation,
                    )
                candidate_bound = _valid_lower_bound(candidate_evaluation)
                if validation is None and config.use_exact_leaf_polish:
                    candidate_evaluation = runtime.polish(actual_rows, candidate)
                    candidate = candidate_evaluation.probe.result
                    with timings.validation():
                        validation = _validate_leaf_candidate(
                            task,
                            base,
                            actual_rows,
                            candidate,
                            config.maps.original_tolerance,
                            config.require_continuous_obstacle_validation,
                        )
                    candidate_bound = _valid_lower_bound(candidate_evaluation)
                if candidate_bound is not None:
                    node_lower_bound = max(node_lower_bound, candidate_bound)
                objective_upper = np.inf
                if validation is not None:
                    counters["validated_leaves"] += 1
                    with timings.validation():
                        objective_error = _host_float(
                            quadratic_objective_roundoff_bound(
                                base,
                                candidate.x,
                                candidate.u,
                            )
                        )
                        objective_upper = (
                            _host_float(candidate.objective) + objective_error
                        )
                    if objective_upper < incumbent_objective:
                        incumbent_objective = objective_upper
                        incumbent_assignments = singleton_assignments(
                            model,
                            node.state,
                        )
                        incumbent_obstacle_assignments = (
                            singleton_obstacle_assignments(model, node.state)
                        )
                        incumbent_result = candidate._replace(
                            status=jnp.asarray(
                                MapsStatus.VALIDATED_FEASIBLE,
                                dtype=jnp.int32,
                            )
                        )
                        incumbent_validation = validation
                        record_incumbent_update("leaf")
                if (
                    validation is None
                    or not np.isfinite(objective_upper)
                    or not np.isfinite(node_lower_bound)
                ):
                    unresolved.append(node_lower_bound)
                else:
                    allowance = _objective_allowance(
                        objective_upper,
                        config.objective_tolerance,
                        config.objective_offset,
                    )
                    if node_lower_bound > objective_upper + allowance:
                        counters["numerical_conflicts"] += 1
                        unresolved.append(-np.inf)
                    elif _gap_closed(
                        objective_upper,
                        node_lower_bound,
                        config.objective_tolerance,
                        config.objective_offset,
                    ):
                        closed_partition_bounds.append(node_lower_bound)
                    else:
                        unresolved.append(node_lower_bound)
                continue

            if _is_unverified_numerical(expansion_evaluation):
                counters["numerical_nodes_parked"] += 1
                unresolved.append(node_lower_bound)
                continue

            if branch_group is None:
                resolved_branch_group = branch_domain(
                    model,
                    node.state,
                )[0].event_index
            else:
                resolved_branch_group = branch_group
            guided_primal_dive = (
                active_partition_strategy == "hybrid"
                and node.primal_dive
                and resolved_branch_group < model.event_group_count
            )
            if (
                active_partition_strategy == "balanced"
                or (
                    active_partition_strategy == "hybrid"
                    and not guided_primal_dive
                )
            ):
                actual_partition_strategy = "balanced"
                branch_probes = partition_domain(
                    model,
                    node.state,
                    resolved_branch_group,
                )
            elif (
                active_partition_strategy == "guided"
                or guided_primal_dive
            ):
                actual_partition_strategy = "guided"
                branch_probes = _guided_partition_domain(
                    node,
                    resolved_branch_group,
                    node_lower_bound,
                    strong_option_bounds,
                    order_quantum,
                )
            else:
                actual_partition_strategy = "categorical"
                branch_probes = branch_domain(
                    model,
                    node.state,
                    resolved_branch_group,
                )
            resolved_branch_group = branch_probes[0].event_index
            child_bounds: list[float] | None = (
                [] if config.record_proof_trace else None
            )
            child_bound_prunes = 0
            deferred_branches: list[_DeferredBranch] = []
            for branch_probe in branch_probes:
                child_lower_bound = _partition_probe_lower_bound(
                    node,
                    branch_probe,
                    node_lower_bound,
                    strong_option_bounds,
                )
                if child_bounds is not None:
                    child_bounds.append(child_lower_bound)
                if (
                    np.isfinite(incumbent_objective)
                    and child_lower_bound
                    >= incumbent_objective
                    - _objective_allowance(
                        incumbent_objective,
                        config.objective_tolerance,
                        config.objective_offset,
                    )
                ):
                    counters["bound_prunes"] += 1
                    counters["strong_branch_bound_prunes"] += 1
                    if config.record_proof_trace:
                        child_bound_prunes += 1
                    closed_partition_bounds.append(child_lower_bound)
                    continue
                deferred_branches.append(
                    _DeferredBranch(
                        branch_probe,
                        child_lower_bound,
                        (
                            guided_primal_dive
                            and branch_probe.keep_mask
                            == branch_probes[0].keep_mask
                        ),
                    )
                )

            if config.record_proof_trace:
                assert child_bounds is not None
                child_bound_array = np.asarray(child_bounds, dtype=np.float64)
                selected_option_indices = tuple(
                    option_index
                    for option_index in range(
                        node.state.allowed_masks[
                            resolved_branch_group
                        ].bit_length()
                    )
                    if node.state.allowed_masks[resolved_branch_group]
                    & (1 << option_index)
                )
                selected_statuses = tuple(
                    strong_option_statuses.get(
                        (node.node_id, resolved_branch_group, option_index)
                    )
                    for option_index in selected_option_indices
                )
                partition_lift = float(
                    np.min(child_bound_array) - qp_relaxation_lower_bound
                )
                wave_partition_lifts.append(partition_lift)
                wave_branch_points += 1
                proof_recorder.record_branch(
                    frontier_wave=counters["frontier_waves"],
                    node_id=node.node_id,
                    depth=node.depth,
                    unresolved_event_groups=sum(
                        mask.bit_count() > 1
                        for mask in node.state.allowed_masks[
                            :model.event_group_count
                        ]
                    ),
                    unresolved_obstacle_groups=sum(
                        mask.bit_count() > 1
                        for mask in node.state.allowed_masks[
                            model.event_group_count:
                        ]
                    ),
                    remaining_options=_remaining_discrete_options(node.state),
                    inherited_lower_bound=float(node.inherited_lower_bound),
                    qp_status=evaluation.status,
                    qp_lower_bound=(
                        None
                        if numerical_bound is None
                        else float(numerical_bound)
                    ),
                    partition_lower_bound=float(node_lower_bound),
                    branch_source=branch_source,
                    partition_strategy=actual_partition_strategy,
                    primal_dive=node.primal_dive,
                    branch_group=resolved_branch_group,
                    branch_group_kind=(
                        "event"
                        if resolved_branch_group < model.event_group_count
                        else "obstacle"
                    ),
                    branch_option_count=len(branch_probes),
                    strong_bound_options=sum(
                        (
                            node.node_id,
                            resolved_branch_group,
                            option_index,
                        )
                        in strong_option_bounds
                        for option_index in selected_option_indices
                    ),
                    strong_qp_converged=sum(
                        status == MapsStatus.QP_CONVERGED
                        for status in selected_statuses
                    ),
                    strong_max_iter=sum(
                        status == MapsStatus.MAX_ITER
                        for status in selected_statuses
                    ),
                    child_bound_min=float(np.min(child_bound_array)),
                    child_bound_median=float(np.median(child_bound_array)),
                    child_bound_max=float(np.max(child_bound_array)),
                    child_bound_prunes=child_bound_prunes,
                )

            if deferred_branches:
                ordered_branches = _ordered_deferred_branches(
                    deferred_branches,
                    order_quantum,
                )
                bundle = _BranchBundle(
                    node.node_id,
                    node.depth + 1,
                    node.state,
                    ordered_branches,
                )
                counters["branch_bundles_created"] += 1
                deferred_children_open += len(ordered_branches)
                counters["max_deferred_children"] = max(
                    counters["max_deferred_children"],
                    deferred_children_open,
                )
                serial += 1
                heappush(
                    frontier,
                    _frontier_heap_item(bundle, serial, order_quantum),
                )

        if (
            config.branch_partition_strategy == "adaptive"
            and active_partition_strategy == "categorical"
            and counters["frontier_waves"] >= 2
        ):
            strong_probes = counters["strong_branch_bound_probes"]
            strong_prunes = counters["strong_branch_bound_prunes"]
            wave_strong_probes = strong_probes - strong_probes_before_wave
            remaining_node_budget = config.max_nodes - counters["nodes_processed"]
            if _should_compact_categorical_frontier(
                frontier_waves=counters["frontier_waves"],
                deferred_children=deferred_children_open,
                remaining_node_budget=remaining_node_budget,
                wave_capacity=wave_capacity,
                strong_probes=strong_probes,
                strong_prunes=strong_prunes,
                wave_strong_probes=wave_strong_probes,
                active_nodes=len(active_nodes),
                device_batch_size=config.effective_device_batch_size,
            ):
                compacted_bundles, removed_children = (
                    _compact_frontier_branch_bundles(
                        frontier,
                        order_quantum,
                    )
                )
                if compacted_bundles:
                    active_partition_strategy = "balanced"
                    deferred_children_open -= removed_children
                    counters["adaptive_partition_switches"] += 1
                    counters["compacted_branch_bundles"] += compacted_bundles
                    counters["compacted_deferred_children"] += removed_children

        if (
            config.adaptive_child_admission
            and frontier
            and counters["nodes_processed"] < config.max_nodes
        ):
            next_budget = _next_child_admission_budget(
                child_admission_budget,
                config.effective_child_admission_budget,
                wave_capacity,
                len(active_nodes),
                deferred_children_open,
                counters["numerical_nodes_parked"] - parked_before_wave,
            )
            counters["admission_budget_increases"] += int(
                next_budget > child_admission_budget
            )
            counters["admission_budget_decreases"] += int(
                next_budget < child_admission_budget
            )
            child_admission_budget = next_budget
            counters["min_child_admission_budget"] = min(
                counters["min_child_admission_budget"],
                child_admission_budget,
            )
            counters["max_child_admission_budget"] = max(
                counters["max_child_admission_budget"],
                child_admission_budget,
            )

        if config.record_anytime_trace:
            wave_lower_bound = _anytime_partition_lower_bound(
                frontier,
                unresolved,
                closed_partition_bounds,
                incumbent_objective,
            )
            trace_recorder.record(
                "wave_end",
                incumbent_source=None,
                frontier_wave=counters["frontier_waves"],
                nodes_processed=counters["nodes_processed"],
                frontier_size=len(frontier),
                incumbent_updates=counters["incumbent_updates"],
                objective=incumbent_objective,
                lower_bound=wave_lower_bound,
                wave_page_nodes=len(page),
                active_nodes=len(active_nodes),
                deferred_children=deferred_children_open,
                admission_budget=wave_admission_budget,
                next_admission_budget=child_admission_budget,
                numerical_parked_delta=(
                    counters["numerical_nodes_parked"] - parked_before_wave
                ),
                numerical_parked_total=counters["numerical_nodes_parked"],
                fp64_recovery_delta=(
                    counters["fp64_probe_recoveries"] - recoveries_before_wave
                ),
                fp64_recovery_total=counters["fp64_probe_recoveries"],
                unresolved_count=len(unresolved),
                closed_count=len(closed_partition_bounds),
            )
        if config.record_proof_trace:
            (
                proof_lower_bound,
                lower_bound_source,
                source_node_id,
                source_depth,
                source_remaining_options,
                source_bundle_children,
            ) = _proof_partition_lower_bound_source(
                frontier,
                unresolved,
                closed_partition_bounds,
                incumbent_objective,
            )
            proof_recorder.record_wave(
                frontier_wave=counters["frontier_waves"],
                partition_strategy=active_partition_strategy,
                nodes_processed=counters["nodes_processed"],
                frontier_size=len(frontier),
                lower_bound=proof_lower_bound,
                lower_bound_source=lower_bound_source,
                source_node_id=source_node_id,
                source_depth=source_depth,
                source_remaining_options=source_remaining_options,
                source_bundle_children=source_bundle_children,
                node_qp_converged=wave_node_qp_converged,
                node_max_iter=wave_node_max_iter,
                node_other_status=wave_node_other_status,
                node_valid_bounds=wave_node_valid_bounds,
                branch_points=wave_branch_points,
                zero_partition_lift_branches=sum(
                    abs(lift) <= 1e-9 for lift in wave_partition_lifts
                ),
                strong_bound_probes_delta=(
                    counters["strong_branch_bound_probes"]
                    - strong_probes_before_wave
                ),
                strong_bound_prunes_delta=(
                    counters["strong_branch_bound_prunes"]
                    - strong_prunes_before_wave
                ),
                bound_prunes_delta=(
                    counters["bound_prunes"] - bound_prunes_before_wave
                ),
                deferred_children=deferred_children_open,
            )

    allowance = (
        _objective_allowance(
            incumbent_objective,
            config.objective_tolerance,
            config.objective_offset,
        )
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
            abs(incumbent_objective + config.objective_offset),
        )
    elif status == TheorySolveStatus.INFEASIBLE:
        relative_gap = 0.0
    else:
        relative_gap = np.inf
    _block_until_ready_tree(incumbent_result)
    trace_recorder.record(
        "solve_end",
        incumbent_source=None,
        frontier_wave=counters["frontier_waves"],
        nodes_processed=counters["nodes_processed"],
        frontier_size=len(frontier),
        incumbent_updates=counters["incumbent_updates"],
        objective=incumbent_objective,
        lower_bound=global_lower_bound,
        relative_gap=relative_gap,
        deferred_children=deferred_children_open,
        admission_budget=child_admission_budget,
        next_admission_budget=child_admission_budget,
        numerical_parked_total=counters["numerical_nodes_parked"],
        fp64_recovery_total=counters["fp64_probe_recoveries"],
        unresolved_count=len(unresolved),
        closed_count=len(closed_partition_bounds),
    )
    anytime_trace = trace_recorder.finish()
    proof_trace = proof_recorder.finish()
    counters["anytime_trace_points"] = (
        0 if anytime_trace is None else len(anytime_trace.points)
    )
    counters["anytime_trace_truncated"] = bool(
        anytime_trace is not None and anytime_trace.truncated
    )
    elapsed_seconds = time.perf_counter() - started
    stats = TheorySolveStats(
        **counters,
        unresolved_leaves=len(unresolved),
        **_timing_breakdown_ms(timings, elapsed_seconds),
        elapsed_ms=1e3 * elapsed_seconds,
    )
    return TheorySolveResult(
        status=status,
        objective=incumbent_objective,
        lower_bound=global_lower_bound,
        relative_gap=relative_gap,
        assignments=incumbent_assignments,
        obstacle_assignments=incumbent_obstacle_assignments,
        trajectory=incumbent_result,
        validation=incumbent_validation,
        conflicts=tuple(conflicts),
        stats=stats,
        anytime_trace=anytime_trace,
        proof_trace=proof_trace,
    )

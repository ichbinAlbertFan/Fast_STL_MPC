# Exact STL solver algorithm and implementation record

Date: 2026-07-31

Implementation snapshot before the BCFS diagnostic: `e624b72`

## 1. Purpose and authority

This file is the canonical end-to-end record of the exact event-graph STL
solver implemented in this repository.  It records how the
mathematical problem, finite logical compilation, continuous QP relaxations,
verified lower bounds, segment-factor method, branch-and-bound search,
incumbent validation, accelerator batching, and experimental configurations
fit together.

This compact source distribution retains this consolidated record and
`RESULTS.md`.  The annotated tag `exact-stl-research-release-2026-07-31`
preserves the complete derivation notes, milestones, protocols, raw benchmark
cohorts, and development evidence.  Source code and focused tests remain the
executable definition whenever prose and implementation differ.

## 2. Meaning of “exact”

The solver is exact with respect to its finite sampled-time logical fragment:

- every discrete alternative is represented by a finite categorical domain;
- propagation only removes options that have no legal completion under a
  proved support relation;
- every branch operation is a disjoint and complete partition;
- every lower-bound prune uses a conservative bound on the original node
  relaxation;
- every accepted incumbent satisfies the original trajectory validator;
- a complete exhausted search proves optimality to the configured objective
  tolerance.

The continuous numerical claim is **conservatively verified in FP64**, not a
formal machine proof.  The implementation explicitly subtracts roundoff
allowances and stationarity corrections, but XLA operations are not enclosed
in directed interval arithmetic.

`NODE_LIMIT` and `NUMERICAL_UNKNOWN` are honest incomplete outcomes.  A finite
incumbent in either status is feasible, but it is not claimed globally
optimal.  A numerical lane without a verified lower bound or infeasibility
certificate is retained as unresolved; it is never silently deleted.

## 3. Supported problem

### 3.1 Continuous dynamics and objective

For horizon \(T\), the stored `BaseQP` has states
\(x_0,\ldots,x_T\), controls \(u_0,\ldots,u_{T-1}\), and dynamics

\[
x_0=c_0,\qquad
x_{k+1}=A_kx_k+B_ku_k+c_{k+1}.
\]

The raw quadratic objective is

\[
\begin{aligned}
J_{\rm raw}(x,u)
={}&
\sum_{k=0}^{T}
\left(
\frac12x_k^\top Q_kx_k+q_k^\top x_k
\right)\\
&+
\sum_{k=0}^{T-1}
\left(
\frac12u_k^\top R_ku_k+r_k^\top u_k
+
x_k^\top M_ku_k
\right).
\end{aligned}
\]

`BaseQP` requires exactly symmetric \(Q_k,R_k\) and consistent time-chain
shapes.  Exact STL solving additionally requires every `BaseQP` array to be
FP64.

One node stores stage-local rows

\[
\ell_{k,j}\leq C_{k,j}x_k+D_{k,j}u_k\leq r_{k,j}.
\]

The terminal control rows are structurally zero.  No flow variables or dense
cross-time logical rows are introduced into the QP kernel.

### 3.2 Full-objective constants

The research scenes use a tracking/control objective

\[
J_{\rm full}(x,u)=
\sum_{k=0}^{T}\frac12(x_k-g)^\top Q_k(x_k-g)
+
\sum_{k=0}^{T-1}\frac12u_k^\top R_ku_k.
\]

The raw `BaseQP` stores \(q_k=-Q_kg\) and omits

\[
\Gamma=\sum_{k=0}^{T}\frac12g^\top Q_kg.
\]

The solver internally compares raw objectives.  `objective_offset=Gamma`
changes the objective tolerance allowance and relative-gap denominator but
does not change the optimizer.  Experiment records expose both raw and
full-objective values.  Comparisons must use the full-objective convention:

\[
\operatorname{gap}
=
\frac{\max(0,U_{\rm raw}-L_{\rm raw})}
{\max(1,|U_{\rm raw}+\Gamma|)}.
\]

The segment module has the stricter current contract

\[
Q_k\succeq0,\qquad R_k\succ0,\qquad M_k=0,\qquad r_k=0,\qquad q_k=-Q_kg.
\]

If this structure cannot be verified, segment preparation fails clearly; the
base exact BnB remains a separate algorithm.

### 3.3 Exact STL fragment

The implemented `EventGraphTask` supports:

| Construct | Implemented semantics |
|---|---|
| Linear predicate | \(\ell\leq Hx_k\leq r\) at sampled knots |
| Bounded event | choose a predicate alternative and witness in an integer window |
| Dwell | selected event predicate holds at `witness:witness+dwell` |
| Precedence DAG | successor witness is at least predecessor witness + predecessor dwell + `min_gap` |
| Always | a convex predicate holds at every knot |
| Atomic strong-until | guard holds on `[start, target_witness)` and the named target event occurs at/after `start` |
| Moving/static AABB | one outside-set cell is selected for every obstacle and knot |
| Control/velocity limits | symmetric componentwise physical bounds |

The four obstacle cells are a nonoverlapping-style cover of the expanded AABB
outside set:

- left: \(p_x\leq c_x-h_x\);
- right: \(p_x\geq c_x+h_x\);
- below: \(c_x-h_x\leq p_x\leq c_x+h_x\) and
  \(p_y\leq c_y-h_y\);
- above: the same x-span and \(p_y\geq c_y+h_y\).

The expansion includes obstacle margin and task certification margin.

`certification_margin` is part of the compiled optimization instance, not a
solver feasibility tolerance.  For predicate row \(h^\top x\in[\ell,r]\), the
compiler uses

\[
h^\top x\in
[\ell+\eta\lVert h\rVert_2,\ r-\eta\lVert h\rVert_2],
\]

where \(\eta\) is the task margin.  Obstacle half extents are expanded by the
same task margin.  Complete-leaf QP validation checks these tightened rows.
The separate formula evaluator reports robustness against the original
predicate bounds; it does not enlarge the compiled feasible set.

Not implemented as an exact fragment:

- arbitrary nested STL syntax or general negation;
- arbitrary trigger-response formulas;
- general nested until;
- nonlinear dynamics;
- general non-axis-aligned obstacle unions;
- continuous-time obstacle certification for an unrecognized dynamics model.

Continuous obstacle validation currently recognizes the exact planar
zero-order-hold double integrator with linearly interpolated obstacle centers.
Unsupported continuous dynamics fail closed when continuous clearance is
required.

## 4. Finite logical compilation

### 4.1 Event options

For event group \(i\), one option is

\[
o=(\tau,a),
\]

where \(\tau\) is an integer witness and \(a\) is a predicate-alternative
index.  Dwell is an event property and is therefore implicit in every option
of that group.

Witnesses run from

\[
\max(\text{window lower},\text{strong-until start})
\quad\text{through}\quad
\text{window upper}.
\]

The center-out/preferred-time ordering is only an enumeration heuristic; it
does not change the domain.  Alternative order is rotated by witness rank for
deterministic diversity, again without deleting options.

For precedence edge \(i\rightarrow j\), option pair
\((o_i,o_j)\) is legal only if

\[
\tau_j\geq\tau_i+h_i+\delta_{ij},
\]

where \(h_i\) is predecessor dwell and \(\delta_{ij}\) is `min_gap`.

### 4.2 Logic groups

The domain model contains:

1. one categorical group per temporal event;
2. one four-option categorical group per `(obstacle, knot)`.

`PartialAssignment.allowed_masks[g]` is a bit mask of options still allowed in
group \(g\).  A singleton mask means the literal is fixed.  A nonsingleton
mask is a disjunction, not an averaged or relaxed literal.

### 4.3 Mandatory and optional QP rows

The compiler creates:

- mandatory rows for always predicates and physical limits;
- one fixed-layout row block per event option;
- one fixed-layout row block per obstacle-cell option.

A partial BnB node includes mandatory rows and singleton literal rows only.
Every unresolved group is omitted.  Therefore its QP feasible set contains
every complete child feasible set.

`PreparedWitnessRows` stores the fixed layout, row ownership, per-option
values, activity masks, and option offsets on the accelerator.  A node then
needs only an array of option indices, where `-1` means unresolved.  Prepared
and legacy row compilation are tested to be byte-equivalent.

Complete route schedules used for primal guidance may additionally use a
continuous obstacle corridor with inter-sample padding and face-switch rows.
Those guide rows may be stricter than a final leaf.  They only generate upper
bound candidates and never prune.

## 5. Domain theory and propagation

### 5.1 Support graph

An `EdgeSupport` stores both directions of a binary compatibility relation:

\[
S_{ij}(o_i)\subseteq D_j,\qquad
S_{ji}(o_j)\subseteq D_i.
\]

Support edges include:

- exact scalar precedence compatibility;
- optional event-pair reachability from outward-rounded affine boxes;
- same-knot compatibility between different obstacle cells;
- consecutive-knot obstacle-cell reachability for an exactly matched bounded
  double integrator.

Event reachability is a deletion test only when the implementation can prove
the outward enclosure.  LTV matrices and affine offsets are taken from the
stored `BaseQP`; unsupported special structure is not assumed.

### 5.2 Root restrictions

Before search:

1. obstacle faces at knot zero contradicted by fixed \(x_0\) are removed;
2. reachable state boxes remove event predicates that cannot intersect;
3. binary arc consistency reaches a fixpoint;
4. event-option consistency checks that each remaining option participates in
   at least one precedence completion.

All interval operations used for deletion are outward rounded.

### 5.3 Node propagation

For a node state \(D\) and optional branch probe:

1. intersect the selected group mask with the probe mask;
2. run binary support fixpoint;
3. run the exact greedy completion check for the scalar precedence fragment;
4. test every remaining event option for at least one completion;
5. return the propagated masks, removed literals, and conflict flag.

An empty mask is a logical conflict.  Propagation never adds an option.

### 5.4 Complete partitions

The implemented partition types are:

- categorical: one child per remaining option;
- balanced: split the ordered option set into two disjoint masks;
- guided: isolate the option with the best verified lookahead bound;
- hybrid: guided primal-dive branch plus balanced proof branches;
- adaptive: begin categorical and switch to balanced if deferred frontier
  pressure is high and strong-bound pruning is weak.

For every type, child masks are disjoint and their union is the parent mask.
The partition strategy changes search order and granularity, not the covered
logical set.

## 6. Continuous node relaxation

### 6.1 Shared-metric MAPS/RSS probe

Nodes with the same fixed row capacity are solved in batches by the underlying
MAPS/RSS time-chain QP kernel.  A family Gershgorin envelope supplies a shared
metric factor, while every lane retains its own rows, primal/dual state, and
certificate candidate.

Three capacities are independent:

- `frontier_wave_size`: nodes selected from the best-bound frontier;
- `device_batch_size`: accelerator page width;
- `child_admission_budget`: deferred categorical children admitted per wave.

Padding duplicates only the tensor lane shape; padded lanes are not search
partitions and are excluded from logical counters.

The underlying `MapsStatus` values have deliberately separate meanings:

| Status | Exact-search interpretation |
|---|---|
| `SCREENED` | ranking/screening output only |
| `QP_CONVERGED` | solver convergence; bounds/certificates are still independently interpreted |
| `VALIDATED_FEASIBLE` | primal accepted by original validation, not a convergence proof |
| `MAX_ITER` | candidate stopped at budget; may contribute independently verified evidence |
| `UNKNOWN_NUMERICAL` | no trusted solver conclusion |
| `INVALID_ENVELOPE` | shared metric assumption failed |
| `MODEL_INVALID` | malformed or unsupported numerical model |
| `UNKNOWN_SCP` | outer nonlinear/SCP status not proved |
| `QP_INFEASIBLE` | solver indication only; pruning still requires the verified Farkas certificate |

### 6.2 Verified dual lower bound

For a node relaxation \(P_N\), an ADMM/MAPS multiplier is only a candidate.
The FP64 evaluator recomputes a conservative Lagrangian lower bound against
the original \(A,B,c,C,D,\ell,r\), bounded controls, dual factor, and a
roundoff-deflated strong-convexity constant.  It subtracts:

- the stationarity-residual correction;
- an explicit floating-point roundoff allowance.

Only `valid=True` contributes to pruning.  `MAX_ITER` may still contribute if
this independent bound verification succeeds.

### 6.3 Infeasibility certificate

A Farkas ray is accepted only after FP64 verification on the original node
rows and control domain.  An accepted conflict records:

- parent domain masks and singleton assumptions;
- sparse normalized ray entries;
- support, correction, residual, and roundoff values;
- tolerance, dtype, verifier version, and problem fingerprint.

Zero-ray literals may be removed from a learned core only after fixed-layout
row ownership and actual compiled-row equality are checked.  A mismatch keeps
the original conjunction.

### 6.4 Mixed precision

Optional FP32 kernels may generate:

- probe multipliers and ray candidates;
- exact-Gram polish candidates.

FP32 objective, status, bound, or certificate is never an exact-search
decision.  Every accepted contribution is recomputed or validated on the
original FP64 problem.  Invalid lanes are gathered into an FP64 recovery
batch.  If recovery also yields no verified evidence, the partition remains
unresolved.

## 7. Lower-bound hierarchy

For node \(N\), the solver combines legal lower bounds with a maximum:

\[
L(N)=\max\{
L_{\rm inherited},
L_{\rm nodeQP},
L_{\rm unary},
L_{\rm additive},
L_{\rm transition},
L_{\rm segment},
L_{\rm conditional}
\}.
\]

Unavailable or unverified components are omitted.  A component can strengthen
the search but can never weaken another component at the same node.

### 7.1 Node-QP bound

The QP containing mandatory and singleton rows is a relaxation of the union of
all node completions.  Its verified dual value is therefore a node lower
bound.

### 7.2 Full-objective unary table

For event group \(i\) and option \(o\), solve a full-objective QP that fixes
only \(o\) in addition to the root relaxation.  Let its verified value be
\(b_i(o)\).  For active domain \(D_i\),

\[
L_i(D_i)=\min_{o\in D_i}b_i(o).
\]

Every full leaf satisfies every event group, hence

\[
L_{\rm unary}(D)=\max_i L_i(D_i).
\]

If an option lane has no valid improvement, the verified root relaxation bound
is used.  Certified infeasible options receive \(+\infty\).

### 7.3 Additive root tables

Choose positive stage weights \(w_{i,k}\) satisfying

\[
\sum_iw_{i,k}=1
\]

for every state and control objective stage.  The implementation provides:

- uniform weights;
- window weights, which emphasize stages covered by the currently allowed
  witness/dwell intervals and retain a positive floor elsewhere.

Each event group receives its partitioned objective \(J_i\), and its option
table lower-bounds

\[
\min_{o\in D_i}J_i(o).
\]

Because the objectives partition the original objective,

\[
L_{\rm additive}(D)
=
\sum_i\min_{o\in D_i}b_i^{\rm part}(o)
\]

is legal.  Different additive schemes are alternative lower bounds; their
maximum is used.

### 7.4 Full-horizon transition reference

For a precedence chain, the older reference method partitions every objective
stage among start, adjacent transition, and terminal factors using positive
weights that sum to one.  Each factor still solves a full-horizon QP while
fixing one or two event options.  Chain min-sum DP combines the tables.

This method proved the value of pairwise transition information, but it
requires \(O(|D_i||D_j|)\) full-horizon QPs.  It is retained behind
`root_transition_bounds` as a correctness/ablation reference and is not the
final scaling method.

### 7.5 Conditional unary/additive refresh

The optional conditional refresh selects a bounded number of proof-critical
frontier states and recomputes:

- the node base relaxation;
- a bounded set of option-conditioned full-objective lanes;
- corresponding additive lanes.

Unrefreshed options retain their root-table values.  Every result is combined
with its fallback through `max`, and node bounds never decrease.  This is a
generic frontier mechanism, not a scene-specific rule.

## 8. Compressed local segment bound

### 8.1 Objective ownership

For one chronological option path with witnesses

\[
0\leq\tau_1\leq\cdots\leq\tau_n\leq T,
\]

the factors own:

| Factor | State stages | Control stages |
|---|---|---|
| Start | \([0,\tau_1)\) | \([0,\tau_1)\) |
| Transition \(j\) | \([\tau_j,\tau_{j+1})\) | \([\tau_j,\tau_{j+1})\) |
| Terminal | \([\tau_n,T]\) | \([\tau_n,T)\) |

These intervals cover each original state/control objective stage exactly
once.  The restored tracking constant

\[
\gamma_k=\frac12g^\top Q_kg
\]

is assigned to the same owner as state stage \(k\).

Consecutive equal witnesses create an empty transition.  A first witness at
zero creates an empty start factor.  Both own zero objective and use a
certified zero lower bound.

### 8.2 Local relaxation

For positive interval \([a,b)\), the local problem keeps:

- sliced original dynamics;
- fixed \(x_0\) for a nonempty start segment;
- source-event dwell rows that lie inside the segment;
- target predicate at the right boundary;
- physical velocity and control limits;
- exactly the objective stages owned by the factor.

It omits:

- obstacles;
- always rows;
- strong-until guards not represented by the retained endpoint predicates;
- other events;
- continuity of a shared boundary state between neighboring factors;
- source dwell after the next unrelated event, when truncation is needed for
  disjoint chronological factors.

Every feasible full trajectory restricts to a feasible point of each local
problem.  The sum of local certified optima is therefore no greater than the
full-leaf objective.  Independent copies of shared position and velocity are
an explicit relaxation, not an implementation accident.

### 8.3 Free-start representation

`BaseQP` fixes its initial state, so transition and terminal segments introduce
one virtual stage:

\[
y_0=0,\qquad y_1=z_0=Iw_0.
\]

The physical boundary cost is split between virtual control and state:

\[
\begin{aligned}
&\frac12z_0^\top Q_az_0+q_a^\top z_0\\
={}&
\alpha\left(\frac12w_0^\top Q_aw_0+q_a^\top w_0\right)
+
(1-\alpha)\left(\frac12y_1^\top Q_ay_1+q_a^\top y_1\right),
\end{aligned}
\]

with implementation default \(\alpha=1/2\).  Unused augmented controls have
positive dummy regularization and zero optimum.  Projection to physical
variables is objective preserving.

### 8.4 Duration padding

Local horizons are padded to a multiple of
`root_segment_duration_bucket_size`.  Appended dynamics are zero; appended
dummy state/control variables have positive quadratic weights, zero affine
terms, and no active predicate rows.  Their unique optimum is zero.

Padding therefore preserves the local optimum exactly while reducing the
number of accelerator shapes.

### 8.5 Transition classes

A local class identifier hashes:

- factor kind;
- all numeric padded `BaseQP` arrays;
- all numeric padded `NodeRows` arrays and activity mask;
- restored objective offset.

Two raw factors share one class only if the actual shifted numerical problems
are identical.  There is no trusted user-declared LTI flag.

For an LTI, time-homogeneous objective with fixed predicate/dwell types, a
transition class is normally determined by

\[
(\text{source predicate},\text{target predicate},
\text{dwell pattern},\Delta t).
\]

If dynamics or costs depend on absolute time, the numeric fingerprint differs
and compression falls back automatically.  Soundness is unchanged.

The catalog records:

- raw factor count;
- raw transition-pair count;
- unique class count;
- transition class count;
- class use counts;
- logical pair conflicts;
- compiled shape count.

### 8.6 Eager verified class solve

The eager reference groups classes by compatible time-chain and row shape.
For every group it builds one shared metric/factor and solves fixed-size
accelerator pages.  A class receives:

- \(+\infty\) for verified infeasibility;
- the restored verified dual bound for a valid lane;
- zero for an unverified lane, justified by the restored nonnegative
  tracking/control objective.

The zero fallback is class-local.  There is no uniform full-root value copied
to every transition.

### 8.7 Separable and condensed-dual lazy seed

The optional lazy path gives every class a legal initial value before
proof-critical activation:

1. separable analytic relaxation deletes coupled dynamics/rows and minimizes
   coordinate quadratics over inferred boxes;
2. the stronger condensed-dual seed eliminates the exact local dynamics,
   runs a fixed number of projected dual updates, maps multipliers back to
   original rows, and verifies them with the original FP64 time-chain dual
   evaluator.

The initial class map is complete.  Lazy activation never treats an unsolved
edge as the same root fallback.  On a minimum DP path, unseen classes can be
solved by the eager QP kernel and updated by

\[
b_c\leftarrow\max(b_c,b_c^{\rm QP}).
\]

This mechanism is sound but the all-class condensed-dual version was slower
than the baseline on the merge-star gate.  It remains a disabled reference.

### 8.8 Duration-shared parametric LQR seed

The retained compressed method eliminates the exact local time chain once per
value-function key.  Write

\[
x=\bar x+Gu,\qquad
f(u)=\frac12u^\top Hu+g^\top u+c,\qquad H\succ0,
\]

and stack predicate/dwell boundary states:

\[
z=a+Eu.
\]

With \(u_0=-H^{-1}g\),

\[
K=EH^{-1}E^\top,\qquad z_0=a+Eu_0.
\]

A roundoff-deflated PSD approximation
\(\widehat P\preceq K^\dagger\) gives

\[
\widehat V(z)
=
\frac12z^\top\widehat Pz+\widehat p^\top z+\widehat c.
\]

The retained predicate rows imply a finite boundary box
\(\ell\leq z\leq r\).  Projected iterations find a candidate \(\bar z\), and

\[
y=-(\widehat P\bar z+\widehat p)
\]

defines a legal box-dual value

\[
\widehat c
-\frac12\bar z^\top\widehat P\bar z
-\left(r^\top y_++\ell^\top y_-\right).
\]

The iterations need not converge for validity.  The resulting coordinate
multipliers are mapped to the original finite boundary-row owners.  Final
admission is based only on the existing FP64 time-chain verifier.

The value-function key contains:

- base fingerprint;
- factor kind;
- duration;
- predicate-stage pattern.

Different predicate locations then reuse the same value function but receive
separate boundary boxes and separate verified row certificates.

### 8.9 Chain DP

For chain domains \(D_1,\ldots,D_n\), the bound is

\[
\min_{o_i\in D_i}
\left[
s(o_1)+
\sum_{i=1}^{n-1}c_i(o_i,o_{i+1})+
t(o_n)
\right].
\]

The implementation keeps the two best distinct prefixes per endpoint.  It
returns:

- minimum full-objective segment bound;
- minimizing option path;
- second distinct path value;
- second-path margin.

An invalid option pair has transition cost \(+\infty\).

### 8.10 Merge-star subset DP

If several independent obligations all precede one finish event, summing
original precedence-edge factors would charge overlapping time stages more
than once.  The star algorithm instead chooses a chronological order of the
obligations, connects that order by disjoint consecutive segments, then
connects its last obligation to the finish and adds the finish terminal
factor.

The DP state is

\[
(S,i,o_i),
\]

where \(S\) is the completed obligation subset and the path ends at option
\(o_i\).  Two best paths are retained for reporting and proof-critical
selection.

### 8.11 General precedence-DAG subset DP

For event \(j\), let predecessor mask \(P_j\) encode its direct precedence
predecessors.  From state \((S,i,o_i)\), event \(j\notin S\) is eligible only
if

\[
P_j\subseteq S.
\]

The recurrence is

\[
W(S\cup\{j\},j,o_j)
=
\min_{i,o_i}
\left[
W(S,i,o_i)+c_{ij}(o_i,o_j)
\right].
\]

Initialization includes any structurally possible first event; closure adds a
terminal factor for any structurally possible last event.  Chronology,
pairwise domain completion, and precedence remove impossible transitions.

The path set may still contain a sequence whose nonadjacent option choices
lack one common full completion.  This enlarges the relaxed path set and can
only decrease a minimization lower bound.

The cost is exponential in event count:

\[
O(2^n n^2d^2)
\]

in the worst case.  The intended regime is small \(n\) and large
time/alternative domains.  Large-event DAGs require a tree decomposition or
legal spanning-tree relaxation; the implementation does not hide this
limitation.

### 8.12 Domain and refinement monotonicity

At every BnB node, DP is rerun on the current propagated masks.  Removing
options deletes paths, so the segment bound cannot decrease.  Replacing any
class value by the maximum of legal class bounds raises all paths using that
class and also cannot decrease the DP minimum.

Root and frontier proof-critical refinement:

1. evaluate one or more current domains;
2. read each minimizing path;
3. deduplicate class IDs across paths and prior work;
4. solve at most the configured number of unseen classes;
5. update each value by `max`;
6. rerun DP and raise affected frontier keys.

The mechanism is correct.  Experiments showed that iterative local-QP
refinement did not repay its cost, so the retained parametric configuration
uses zero root refinement rounds and disables frontier refresh.

## 9. Exact branch-and-bound

### 9.1 Frontier invariant

One `_FrontierNode` stores:

- unique node ID and depth;
- propagated categorical masks;
- an inherited lower bound;
- optional primal-dive marker.

The frontier is a min-heap ordered by inherited bound, with an optional
deterministic bound bucket used only for ordering near ties.  The raw bound is
never rounded for pruning.

A categorical branch can be stored as `_BranchBundle`.  Only a bounded number
of its best children are materialized into a wave.  The bundle lower bound is
the minimum inherited bound of every deferred child.  Therefore the global
partition lower bound still accounts for all deferred partitions.

### 9.2 One frontier wave

One wave performs:

1. optional segment and unary/additive proof-critical refresh;
2. best-bound node/bundle extraction under wave and admission capacities;
3. learned no-good and bound-no-good propagation;
4. root/segment table reevaluation on propagated domains;
5. bounded literal probes and strong-bound aggregation;
6. batched node-QP solve;
7. FP64 bound/certificate interpretation;
8. bounded relaxation completion or primal attempts;
9. leaf validation, pruning, parking, or complete branching;
10. child bound construction and deferred bundle insertion;
11. global lower-bound/proof/anytime trace update.

### 9.3 Strong branching

For a probed group \(i\), let child option bounds be
\(b_i(o)\).  Because its options partition the parent,

\[
\min_{o\in D_i}b_i(o)
\]

is a parent disjunctive bound.  The strongest probed group can both raise the
parent lower bound and determine the branch group.  Child-specific verified
bounds seed the child partitions and can prune them before admission.

An option is deleted by a probe only when propagation proves conflict or an
FP64 certificate proves infeasibility.  A high objective or violated guide
trajectory alone never removes an option.

### 9.4 Learned no-goods

An infeasible conjunction yields a clause over fixed literals.  Global unit
propagation can:

- delete the final option that would complete the conjunction;
- declare a node conflicting if all clause literals are already fixed.

Optional bound no-goods store a complete domain antecedent and a verified
lower bound.  They are active only relative to the current incumbent and
objective allowance.  They do not turn an incomplete antecedent into a global
cut.

### 9.5 Numerical backpressure

Node outcomes are handled as follows:

| Numerical evidence | Search action |
|---|---|
| Verified infeasibility certificate | prune and optionally learn no-good |
| Valid FP64 lower bound | use for ordering/pruning; branch may continue even after `MAX_ITER` |
| Validated primal but no proof | may improve incumbent; partition remains open unless bounds close it |
| No valid bound/certificate | park as unresolved |
| Nonfinite or contradictory proof data | mark numerical conflict and keep a conservative unresolved bound |

The solver does not repeatedly requeue unsupported numerical states as if they
were progress.

### 9.6 Global lower bound

At termination, the partition consists of:

- frontier node/bundle bounds;
- parked unresolved bounds;
- bounds of partitions closed by certificates, objective pruning, or a
  validated gap closure.

The global lower bound is the minimum over this complete partition and is
capped by a finite incumbent.  Deferred children are represented through
their bundle minimum.

When no partitions remain open:

- finite incumbent and gap within allowance:
  `OPTIMAL_TOLERANCE`;
- no incumbent: `INFEASIBLE`;
- inconsistent or insufficient numerical evidence: `NUMERICAL_UNKNOWN`.

If an open frontier remains after `max_nodes`, status is `NODE_LIMIT`.
`OPTIMAL` remains a reserved enum value; the current numerically verified
termination path reports `OPTIMAL_TOLERANCE`.

## 10. Incumbents and upper bounds

### 10.1 Route-guided candidate

Deterministic event schedules and route anchors generate a bounded candidate
pool.  Shared family envelopes screen the pool, and only a small top set is
polished.  Route rows are guidance only.

The guide is mapped back to a complete event and obstacle assignment and then
checked on the exact leaf rows.  Failure cannot prune.

### 10.2 Relaxation completion

For a partial node, the solver can inspect its relaxation trajectory:

1. identify unresolved literal rows actually satisfied;
2. find a complete assignment consistent with domain supports and learned
   no-goods;
3. compile the complete leaf;
4. validate the candidate against the complete QP and STL task.

If valid, it is an incumbent.  If its upper bound and the partial relaxation
lower bound close the gap, the whole union below that node is closed.  This is
an exact relaxation-completion argument, not rounding-based pruning.

The committed scaling configuration restricts this mechanism to nodes with no
unresolved event groups; obstacle groups may remain unresolved.

### 10.3 Complete leaf

When every logic group is singleton, the solver materializes the original
full-horizon leaf QP.  It may polish the current candidate with an exact-Gram
factor.  A finite lower bound alone does not make the primal feasible, and a
feasible primal alone does not prove its lower bound.

### 10.4 Original trajectory validator

An incumbent must pass:

- finite shape checks;
- initial state and discrete affine dynamics;
- control and velocity limits;
- complete STL formula evaluation, including dwell, precedence, always, and
  atomic strong-until;
- sampled obstacle outside-set semantics;
- continuous obstacle clearance when required.

Continuous clearance evaluates every zero-order-hold double-integrator
segment against the linearly moving expanded AABB.  A recursive quadratic
Bezier convex-hull certificate is used between knots.  If the dynamics model
is not recognized exactly enough, continuous validation fails closed.

The accepted objective is inflated by a conservative quadratic-objective
roundoff bound before becoming the incumbent upper bound.

## 11. Prepared-problem reuse

`prepare_event_stl_miqp` prepares immutable structure for repeated solves of
one task/configuration:

- event domain model;
- fixed witness-row basis and optional prepared device rows;
- shared metric/factor templates;
- optional unary/additive/transition/segment root tables.

Every `PreparedTheoryProblem.solve` creates fresh frontier, incumbent,
no-good, trace, and counter state.  Search state is never shared between
calls.

Compatibility rules for a new `BaseQP` are:

- every field keeps the same shape and dtype;
- \(Q,R,M,A,B\) are static and must be exactly equal;
- \(q,r,c\) may change;
- runtime metric factors are rebound to the dynamic affine terms;
- initial filtering and reachability are rebuilt when needed;
- the complete root/segment table is reused only for the identical prepared
  base object and identical root domain masks; otherwise it is rebuilt.

This distinction prevents a cached certificate table from being applied to a
changed objective or initial/dynamic affine state.

The prepared object also exposes:

- warm segment numeric reconstruction timing;
- segment refinement snapshots;
- exact restoration of a snapshot before paired experiments.

## 12. CPU/GPU execution boundary

The current implementation is intentionally hybrid.

### 12.1 CPU responsibilities

- STL task validation and option construction;
- support graph and domain propagation;
- frontier heap and branch bundles;
- no-good management;
- chain/star/DAG dynamic programming;
- parametric value-function and boundary-box construction, currently NumPy;
- incumbent formula and continuous obstacle validation;
- experiment orchestration and reporting.

### 12.2 Accelerator responsibilities

- fixed-shape MAPS/RSS node probes;
- batched dual-bound and Farkas verification;
- route screening;
- heterogeneous exact-Gram polish batches;
- optional FP32 candidate generation followed by FP64 verification;
- eager/activated local segment QPs grouped by shape;
- final original-time-chain verification of analytic/parametric class
  multipliers.

The kernels use JAX `jit` and `vmap`.  The worker sets
`JAX_ENABLE_X64=true`, selects CPU or CUDA explicitly, and rejects a device
platform mismatch.

The final compressed-segment evidence is currently CPU evidence.  The code
path can dispatch existing JAX kernels to CUDA, but a compressed-CUDA timing
artifact has not yet been committed.  GPU batching is therefore an
implementation capability, not a claimed compressed-method speedup.

The next justified accelerator task is family-batched parametric class
construction, followed by the existing FP64 time-chain verification.  Moving
irregular BnB control or small subset DP tables to the GPU is lower priority
unless profiling shows they dominate.

## 13. Configuration contract

### 13.1 Base solver defaults

The `TheorySolverConfig` constructor is conservative: all optional root bound
tables, event reachability, no-goods, conditional refresh, segment bounds,
mixed precision, and traces are disabled unless explicitly requested.

Important default controls are:

| Group | Setting | Default |
|---|---|---:|
| Batching | `page_size` | 32 |
| Batching | `frontier_wave_size` | `page_size` |
| Batching | `device_batch_size` | `page_size` |
| Batching | `child_admission_budget` | frontier wave |
| Search | `max_nodes` | 10000 |
| Search | `probe_iterations` | 160 |
| Search | `branch_partition_strategy` | `adaptive` |
| Search | `objective_tolerance` | \(10^{-5}\) |
| Rows | `prepared_node_rows` | true |
| Primal | `primal_heuristic_attempts` | 4 |
| Primal | `relaxation_completion_attempts` | 64 |
| Leaf | `use_exact_leaf_polish` | true |
| Leaf | `require_continuous_obstacle_validation` | true |
| Root table | `root_option_bounds` | false |
| Full-pair reference | `root_transition_bounds` | false |
| Segment | `root_segment_bounds` | false |
| Segment seed | lazy / parametric | both false |
| Segment refinement | root rounds | 1 when segment is enabled without override |
| Segment frontier refresh | enabled | false |

Enabling constraints are validated:

- transition and segment tables require unary root tables;
- lazy and parametric segment seeds are mutually exclusive;
- frontier segment refresh requires a segment table;
- conditional refresh requires root tables and prepared node rows.

### 13.2 Retained M11 parametric configuration

The repeated M11 comparison used one fixed scene-independent configuration:

- prepared problem reuse;
- deterministic bound ordering;
- root full-objective and window-additive tables;
- event reachability;
- conditional unary/additive refresh;
- mixed-precision probe candidates with FP64 verification;
- adaptive complete partitioning;
- parametric compressed segment table;
- duration bucket size 4;
- zero segment root-refinement rounds;
- no segment frontier refinement;
- full original leaf and continuous-obstacle validation.

The only baseline/parametric difference is the independent segment feature.
This is critical for paired attribution.

### 13.3 Feature status

| Feature | Correctness status | Research decision |
|---|---|---|
| Base exact GPU/CPU BnB | retained | core solver |
| Unary/additive tables | retained | prepared baseline |
| Full-horizon pair table | correct | reference only; too many full QPs |
| Eager local segment QPs | correct | reference; class cost can dominate |
| Separable lazy seed | correct | too weak on merge |
| Condensed-dual lazy seed | correct | too expensive as all-class work |
| Parametric segment seed | correct | retained research method |
| Root QP refinement | correct | disabled; no search benefit in gate |
| Frontier segment refinement | correct | disabled; equal-proof timing negative |
| Boundary-velocity messages | diagnostic correct | rejected; insufficient tracking-cost lift |
| General-DAG subset DP | correct | retained for small event count |
| Bound no-goods | optional correct mechanism | not used in M11 paired matrix |

No feature is selected by scene name.  A future automatic segment/GPU selector
must use formula-derived quantities such as class count, compression, DP lift,
and second-path margin.

## 14. Complexity

Let:

- \(n\): event-group count;
- \(d=\max_i|D_i|\): maximum active event domain size;
- \(a\): maximum predicate alternatives per event;
- \(T\): horizon;
- \(r\): number of ordered event pairs that can be consecutive in a
  topological path.

The principal costs are:

| Component | Worst-case structural cost |
|---|---:|
| Event leaf enumeration | \(O(d^n)\) |
| Binary arc fixpoint | proportional to support-edge option pairs per pass |
| Root unary table | \(O(nd)\) full-horizon lanes |
| Full-pair transition reference | \(O(rd^2)\) full-horizon lanes |
| Raw local segment transitions | \(O(rd^2)\) short-horizon factors |
| LTI duration/predicate classes | \(O(ra^2T)\) for fixed dwell signatures |
| Chain segment DP | \(O(nd^2)\) |
| General-DAG subset DP | \(O(2^n n^2d^2)\) |
| One BnB node relaxation | one batched time-chain QP lane plus bounded lookahead |

If event windows scale with \(T\), raw pair factors scale as \(O(T^2)\) while
relative-duration classes scale as \(O(T)\) for fixed predicate/dwell types.
For LTV dynamics or time-dependent objectives, absolute-time fingerprints can
remove this compression and return to the raw worst case.

The method is not polynomial in general STL event count.  Its research value
is the combination of:

- exact finite logical search;
- GPU throughput over homogeneous convex relaxations;
- verified reusable option/segment factors;
- horizon-direction class compression;
- graph DP over small event structures.

## 15. Correctness invariants

The following invariants define the implemented research claim:

1. **Partial-row relaxation:** unresolved literal rows are omitted.
2. **Complete discrete partition:** branch children are disjoint and cover the
   parent domain.
3. **Propagation soundness:** only unsupported options are deleted.
4. **Verified pruning:** no unverified FP32/numerical value prunes.
5. **No numerical erasure:** unsupported lanes remain unresolved.
6. **Full leaf semantics:** every complete leaf uses the original full-horizon
   QP rows.
7. **Validated incumbent:** every upper bound passes original trajectory and
   obstacle validation.
8. **Objective consistency:** raw/full constants are restored consistently in
   reporting and segment ownership.
9. **Segment restriction:** every full leaf restricts to every selected local
   factor.
10. **Unique stage ownership:** local factor objectives neither omit nor
    duplicate a physical stage.
11. **Class identity:** reuse requires identical numeric local problems.
12. **Pointwise monotonicity:** node domains shrink and class updates use
    `max`, so a same-node segment bound cannot decrease.
13. **Bound composition:** the new bound is the maximum of old and new legal
    bounds.
14. **Prepared isolation:** repeated solves share immutable structure, not
    search state.
15. **Honest budget semantics:** fixed-node run-level gap is not claimed
    monotone when stronger bounds change the frontier.

## 16. Failure and fallback semantics

| Condition | Behavior |
|---|---|
| Invalid task, dimensions, dtype, or required segment objective structure | fail immediately |
| Unsupported continuous obstacle dynamics with continuous validation required | reject candidate/fail closed |
| Root logical conflict | return `INFEASIBLE` without QP search |
| Invalid class dual | use legal nonnegative zero fallback |
| Certified infeasible class | class value \(+\infty\) |
| LTV/time-varying class mismatch | create separate class; lose compression only |
| Segment graph not a chain/star | use general precedence-DAG subset catalog |
| Numerical node has no verified evidence | park unresolved |
| Node limit reached | return incumbent, global partition bound, and `NODE_LIMIT` |
| Bound exceeds validated incumbent beyond allowance | count numerical conflict; do not claim optimality |

Broad exception handling is intentionally avoided.  Structural assumptions
fail with explicit errors instead of silently switching to a different
algorithm.

## 17. Evidence summary

### 17.1 Segment compression and proof

The M11 scaling pilot contains 19 strict baseline/parametric pairs.  The
frozen repeated matrix contains:

- 8 scene/horizon cells;
- 16 prepared workers;
- 80 timed solve records;
- 40 strict repetition pairs.

Every record passed the original incumbent validator.  All admitted
parametric classes were FP64 verified, and each worker repeated identical
proof outcomes and search counters.

Representative repeated results:

| Scene | T | Class compression | Gap change | Fresh-numeric timing |
|---|---:|---:|---:|---:|
| Weaving chain | 64 | 388 / 105 = 3.70x | -7.229 pp | 1.066x speedup |
| Weaving chain | 96 | 845 / 160 = 5.28x | -7.142 pp | timing neutral |
| Warehouse DAG | 48 | 4956 / 532 = 9.32x | -14.064 pp | timing neutral |
| Warehouse DAG | 56 | 6378 / 620 = 10.29x | -18.029 pp | 1.081x speedup |
| Merge star | 48 | 6749 / 673 = 10.03x | +1.827 pp | slower |
| Merge star | 64 | 11846 / 918 = 12.90x | -26.993 pp | timing neutral |
| Moving until | 48 | 666 / 146 = 4.56x | +0.119 pp | slower |
| Moving until | 56 | 956 / 176 = 5.43x | 0.000 pp | zero-lift control |

Negative cells are part of the result.  The evidence supports a useful
research feature, not a universal speedup or unconditional default.

### 17.2 Independent numerical checks

Committed diagnostics include:

- segment DP versus exhaustive path enumeration;
- small exact BnB versus exhaustive leaf QPs;
- local factor optima versus independent OSQP;
- sum of chosen local optima versus original full-leaf OSQP;
- parametric multiplier prediction versus original time-chain FP64 verifier;
- star and general-DAG subset DP versus exhaustive chronological orders;
- validated upper bounds above segment lower bounds;
- prepared/fresh solve equivalence.

### 17.3 Regression state

The M12 split full-repository validation completed 493 passed: 363 tests
outside `test_stl_theory_solver.py` and 130 tests in that file.  The split is
retained because an earlier single long JAX/XLA process accumulated resources
near the end despite the individual tests passing.

### 17.4 Instrumentation contract

`TheorySolveStats` separates:

- setup;
- host search;
- synchronized probe-device work;
- probe metadata transfer;
- polish/refinement;
- host validation;
- total elapsed time.

Segment preparation separately records catalog, runtime/factor build,
parametric build, class verification/solve, lazy activation, root refinement,
and frontier refresh.  Structural counters distinguish raw factors, raw pairs,
unique classes, transition classes, compiled shapes, valid/infeasible/fallback
classes, actual lanes, padded device lanes, DP evaluations, and DP lifts.

The benchmark worker synchronizes device work before writing timing records.
Cold preparation, prepared warm solve, and fresh-numeric
class-work-plus-solve are not mixed into one claimed number.

Optional traces have different purposes:

- anytime trace: incumbent, partition lower bound, gap, frontier, and recovery
  state at solve start, incumbent updates, wave ends, and solve end;
- proof trace: branch-group choice, child-bound distribution, partition lift,
  numerical statuses, and the frontier source determining each wave lower
  bound.

Both traces have explicit capacity and truncation fields.  Trace truncation
does not affect search state.

## 18. Code map

| Algorithm responsibility | Source |
|---|---|
| STL task types, event options, row compiler, formula/trajectory validator | `primal_dual_ilqr/stl_event_graph.py` |
| Domain masks, reachability supports, arc consistency, complete partitions | `primal_dual_ilqr/stl_theory.py` |
| Exact BnB, GPU probe runtime, root tables, certificates, incumbents, prepared solve | `primal_dual_ilqr/stl_theory_solver.py` |
| Local QPs, objective ownership, class catalog, chain/star DP, class verification | `primal_dual_ilqr/stl_segment_bound.py` |
| Parametric boundary value, box dual, original-row multipliers | `primal_dual_ilqr/stl_parametric_lqr_bound.py` |
| Boundary-condensed event Gram, batched projected dual, device multiplier scatter | `primal_dual_ilqr/stl_boundary_condensed_bound.py` |
| General precedence-DAG catalog and subset DP | `primal_dual_ilqr/stl_dag_subset_bound.py` |
| Time-chain MAPS/RSS QP kernels and dual evaluator | `primal_dual_ilqr/maps_rss.py` |
| Affine TVLQR factors and Farkas verification | `primal_dual_ilqr/admm_tvlqr.py` |
| Benchmark worker and backend validation | `experiments/exact_stl_benchmark_worker.py` |
| Paired/repeated scaling runner | `experiments/run_exact_stl_segment_scaling.py` |
| Paired BCFS/fair scaling runner | `experiments/run_exact_stl_bcfs_scaling.py` |
| Independent BCFS strength and throughput diagnostic | `experiments/exact_stl_bcfs_diagnostic.py` |

Primary tests:

- `tests/test_stl_event_graph.py`;
- `tests/test_stl_theory.py`;
- `tests/test_stl_theory_solver.py`;
- `tests/test_exact_stl_exhaustive_reference.py`;
- `tests/test_exact_stl_segment_bound_diagnostic.py`;
- `tests/test_stl_dag_subset_bound.py`;
- `tests/test_exact_stl_benchmark_worker.py`;
- `tests/test_run_exact_stl_segment_scaling.py`.
- `tests/test_stl_boundary_condensed_bound.py`.

## 19. Evidence boundary

`RESULTS.md` is the only benchmark summary retained in the compact source
distribution.  The complete theory/decision archive, frozen protocols, raw
worker JSON, paired CSV files, negative diagnostics, environment fingerprints,
and plots remain recoverable from the annotated tag
`exact-stl-research-release-2026-07-31`.

## 20. Boundary-condensed backend and lazy BnB integration

For a fixed
`BaseQP`, it builds a universal Gram for all one-sided event-literal rows.
A node selects rows belonging to singleton event groups and runs a
fixed-budget projected dual entirely in the selected boundary space.
Mandatory physical/always rows and obstacles are deleted, making the result a
legal relaxation.  Device-side scatter maps boundary multipliers to original
row slots, after which the existing FP64 time-chain evaluator independently
validates every contribution.

The following pieces are implemented:

- dense FP64 reference Gram construction and residual check;
- scalar NumPy and padded JAX boundary solvers;
- CUDA batches at variable logical node depth;
- original-row multiplier scatter on device;
- root unary min/max aggregation;
- CPU/CUDA strength and 16/64/1024-lane throughput diagnostics.

Weaving T64, Moving T48, and Merge T48 pass the first strength/throughput
gate.  The Merge diagnostic retains a 96.27% worst-case bound ratio that does
not improve at 256 iterations, so BCFS is not an unconditional MAPS
replacement.  The next implementation must be BCFS-first with a
proof-critical MAPS fallback.  Complete leaves and incumbents continue to use
the original full time-chain problem.

After the exploratory seed-0 pilot, a numerical seed-1 protocol was frozen.
All three scenes pass its correctness, minimum/median strength, root-unary,
and 50x prepared-device throughput gates.  The diagnostic replays propagated
depth-balanced logical states; it is not claimed to be an exact BnB frontier
or an end-to-end solver speedup.  Its throughput inputs are device-resident;
host BnB scheduling, selection transfer, and row assembly were charged in the
following integration milestone.

### 20.1 Exact-BnB semantics

`TheorySolverConfig.boundary_condensed_bounds` is an independent switch,
disabled by default.  A prepared problem caches the structural condensed
family for the unchanged `BaseQP`; affine-rebound prepared solves rebuild the
family because its violation vector and unconstrained value change.

The main node path is:

1. normalize the partial domain to a prepared singleton selection;
2. select the corresponding universal event rows;
3. run 64 padded projected-dual iterations;
4. scatter the nonnegative one-sided multipliers to signed original rows;
5. call the existing batched FP64 time-chain dual evaluator;
6. form
   `max(inherited, root tables, segment, strong partition, BCFS)`;
7. prune if sufficient, otherwise retain a bound-only non-leaf evaluation;
8. fall back to MAPS for a full primal/leaf result or a rejected BCFS lane.

A bound-only evaluation carries no `MapsProbeResult`.  It uses `MAX_ITER`
status because the finite projected-dual iterate is feasible and verified but
not claimed converged.  This status is accepted for a lower bound only; no
primal point or Farkas certificate is invented.

When fallback is required, a certified MAPS infeasibility result dominates.
Otherwise the solver preserves the MAPS proof/primal object and uses the
maximum valid BCFS/MAPS lower bound.  Thus the old full leaf and validation
paths are unchanged.

### 20.2 Proof-critical literal refinement

For each literal group chosen by the existing lookahead policy, every allowed
option first receives a verified BCFS bound.  Options already fathoming the
incumbent may be removed by weak duality.  Among remaining options, the
minimum BCFS option is the only one sent to MAPS, with deterministic option
index tie breaking.  The group partition bound remains

\[
L_g = \min_{o\in D_g}\max\{L_{\rm inherited},L_{\rm BCFS}(o),
L_{\rm MAPS}(o)\},
\]

where the MAPS term is present only for the refined option.  A multi-option
child uses the minimum of its contained option bounds, so all inherited child
bounds remain valid for the union represented by that branch.

Only a retained MAPS certificate can produce a Farkas conflict.  Skipping a
noncritical certificate can lose an early infeasibility cut, but cannot make
the search incomplete: the exact logical partition is finite and every
complete leaf restores all original rows.

Literal evaluation uses macro pages of
`4 * effective_device_batch_size`.  Node pages remain at the online frontier
page size.  This distinction was added after a 128-node Weaving run showed
that 89 small BCFS pages erased the lane-cost benefit; macro paging reduced
the count to 66 and restored the speed improvement without changing any
mathematical result.

### 20.3 Instrumentation

The solver separately records:

- BCFS batches and actual lanes;
- valid and invalid FP64 verifier lanes;
- literal lanes and proof-critical literal fallbacks;
- total fallbacks and saved MAPS lanes;
- bound-only nodes, direct BCFS prunes, and direct BCFS lifts;
- BCFS family build, synchronized device, and metadata-transfer time.

`probe_lanes` continues to count expensive MAPS work.  `prepared_lanes`
includes prepared row assembly for both backends and therefore is not used as
a synonym for MAPS work.

### 20.4 Integration evidence

At a 64-node budget, final prepared-warm CUDA runs reduce MAPS lanes from
773 to 316 on Weaving, 760 to 265 on Moving, and 1053 to 185 on Merge.
Wall speedups are 1.083x, 1.059x, and 1.237x.  Weaving preserves its LB/UB;
Moving improves the lower bound at the same validated incumbent; Merge
reaches `OPTIMAL_TOLERANCE` in 17 nodes instead of exhausting 64 nodes.

The Merge result repeats on seed 1: baseline gap 7.615%, lazy gap 0.0002%,
and wall speedup 1.330x.  At 128 Weaving nodes, MAPS lanes fall from 1092 to
380 and wall time from 10.714 s to 10.102 s with identical bounds.

All accepted BCFS lanes were valid, all reported incumbents passed the
unchanged validator, and the small integrated solver matches its exhaustive
QP reference.  The compact result tables and limitations are in `RESULTS.md`;
the full negative small-page evidence is archived at the release tag.

### 20.5 Conditional-refresh interaction

The older conditional refresh and BCFS are independent.  A three-scene 2x2
ablation shows that conditional refresh has zero lifts after BCFS and does not
change the lazy status, processed nodes, LB, UB, or gap.  Disabling it removes
188/72/96 MAPS lanes on Weaving/Moving/Merge.

The tested BCFS-without-conditional configuration is 1.299x, 1.100x, and
1.439x faster than the former MAPS-with-conditional reference, with equal or
better finite-budget gap.  Against the stripped MAPS-without-conditional
baseline, Moving is slower (0.908x) but has a 1.047 percentage-point better
gap.  This negative cell prevents a universal dominance claim.

The implementation does not infer a scene type or silently disable
conditional refresh.  The recommended tested configuration disables it
explicitly; the option remains available for wider ablations.

### 20.6 Composition with segment DP

On Weaving, the complete 105-class parametric segment table raises the LB to
18.992586.  Adding BCFS preserves that LB and UB, retains 368/368 segment DP
lifts on the lazy search path, reduces MAPS lanes from 451 to 132, and changes
warm solve time from 6.909 s to 6.611 s.

On the Merge star DAG, the existing lazy segment policy builds a 673-class
catalog and activates/refines five classes in the recorded solve.  Segment
alone reaches a 5.523% gap in 64 nodes; segment+BCFS reaches
`OPTIMAL_TOLERANCE` in 17 nodes, reduces MAPS lanes from 696 to 89, and changes
warm solve time from 12.620 s to 9.793 s.

These cells establish that the lower-bound hierarchy can retain both segment
DP and BCFS contributions.  They do not establish acceptable cold
construction: Merge prepared construction is 1059--1150 s.  The current
evaluation convention excludes that construction from warm solve timing, but
the number is recorded as a serious later engineering target.

Full interaction/composition evidence is archived at the release tag.

### 20.7 Seed/horizon scaling

The frozen eight-cell CUDA matrix covers Weaving, Moving/Until, Merge, and
Warehouse DAG structures at nominal and larger horizons.  Relative to the
former MAPS+conditional reference, BCFS without conditional refresh has 8/8
prepared speed wins, a 1.263x geometric-mean speedup, and reduces MAPS lanes
from 8334 to 1151.  All 9515 BCFS lanes pass original-chain FP64 verification.

Six of eight finite-budget gaps are no worse.  Moving T48 seed2 is the
important exception: its lower bound improves, but changed option/child order
misses the reference incumbent and worsens gap from 1.392% to 13.931%.
Weaving T80 loses a small four-lift conditional contribution and worsens gap
by 0.0283 percentage points.

A causal 2x2 ablation shows that conditional refresh does not repair Moving:
BCFS+conditional spends 72 extra lanes, produces zero conditional lifts, and
returns the same poor incumbent.  On Weaving T80 it restores the small LB
lift but makes BCFS slower than the reference.  Therefore conditional refresh
is not silently re-enabled.

### 20.8 Bounded-fair child admission

`fair_child_admission_slots` is an independent, default-zero scheduling
control.  With one fair slot, each wave removes the oldest open branch bundle,
admits one of its already ordered disjoint children, and reinserts any
continuation with a new serial before filling remaining capacity by certified
best bound.

Only order changes.  Domains, inherited lower bounds, frontier minima, prune
tests, certificates, full leaves, and validation are unchanged.  No branch is
dropped: every remaining alternative stays in one continuation bundle.
Unlimited finite search therefore retains the original exact partition.

On the eight development cells, fair1 repairs the Moving seed2 incumbent
failure and improves both Warehouse incumbents.  It retains 14.05% of MAPS
work and yields a 1.205x geometric-mean speedup; 7/8 gaps are no worse.  Its
cost relative to no-fair BCFS is 4.8% geometric mean.  The retained negative
is Weaving T80, whose gap is 0.0419 percentage points worse than the
reference.

The fair rule and its value were then frozen before seed3.  The four-scene
holdout has 4/4 speed wins, 1.355x geometric-mean speedup, 4/4 gaps no worse,
and 3907/3907 valid BCFS lanes.  Moving and Merge close at 21 and 17 nodes.
Warehouse seed perturbations are small and are not overstated as a wholly
different formula.

This makes bounded fairness a supported anytime-search component, not a claim
that search-order changes monotonically improve finite-budget gaps.

Final split regression is 132 plus 367 tests, 499 passed.  Two intermediate
plotting-fixture failures were repaired by supplying explicit zero values for
the new fair-admission counters; they did not exercise the solver path.

The retained values and causal tables are in `RESULTS.md`.

## 21. Remaining work

No known implemented STL algorithm path is intentionally undocumented after
this record.  M13 packaging is complete; the remaining items are future work:

1. draft the paper from the fixed M12/M13 evidence;
2. improve segment catalog/factor construction only if required by the paper
   after the now-fixed solve-time scaling matrix;
3. replace the dense diagnostic Gram builder with the existing multi-RHS
   time-chain primitive before large-horizon claims;
4. defer external formulation baselines until they are explicitly brought
   back into scope.

Future ideas are not described as implemented algorithms.  In particular,
there is no claimed automatic formula selector, no universal large speedup,
and no polynomial general-DAG construction.  The measured end-to-end BCFS
speedups are limited to the documented cells and include negative/marginal
chain-scene evidence.

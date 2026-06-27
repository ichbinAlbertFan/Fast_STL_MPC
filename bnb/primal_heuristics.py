from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import numpy as np


PRIMAL_HEURISTIC_MODES = {
    "none",
    "round_repair",
    "topk",
    "late_topk",
    "suffix",
}


@dataclass(frozen=True)
class HeuristicCandidate:
    name: str
    branch: np.ndarray
    score: float
    meta: dict[str, Any] = field(default_factory=dict)


def _as_binary(branch: np.ndarray) -> np.ndarray:
    arr = np.asarray(branch, dtype=np.float64).reshape(-1)
    return np.clip(arr, 0.0, 1.0)


def _topk_branch_candidate(branch: np.ndarray, indices: np.ndarray, k: int) -> np.ndarray:
    candidate = np.zeros_like(branch)
    if indices.size == 0 or k <= 0:
        return candidate
    k = min(int(k), int(indices.size))
    ranked = indices[np.argsort(branch[indices])[::-1]]
    candidate[ranked[:k]] = 1.0
    return candidate


def _suffix_candidate(branch: np.ndarray, anchor: int) -> np.ndarray:
    candidate = np.zeros_like(branch)
    if candidate.size == 0:
        return candidate
    anchor = int(np.clip(anchor, 0, candidate.size - 1))
    candidate[anchor:] = 1.0
    return candidate


def _candidate_score(relaxed_branch: np.ndarray, candidate: np.ndarray) -> float:
    return float(np.dot(np.asarray(relaxed_branch, dtype=np.float64), np.asarray(candidate, dtype=np.float64)))


def _deduplicate_candidates(candidates: Iterable[HeuristicCandidate], max_candidates: int) -> list[HeuristicCandidate]:
    unique: list[HeuristicCandidate] = []
    seen: set[bytes] = set()
    for candidate in candidates:
        key = np.asarray(candidate.branch, dtype=np.int8).tobytes()
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
        if len(unique) >= max(0, int(max_candidates)):
            break
    return unique


def generate_primal_heuristic_candidates(
    relaxed_branch: np.ndarray,
    mode: str,
    *,
    topk_values: tuple[int, ...] = (1, 2, 4, 6),
    late_start: Optional[int] = None,
    max_candidates: int = 8,
) -> list[HeuristicCandidate]:
    if mode not in PRIMAL_HEURISTIC_MODES:
        raise ValueError(f"Unsupported primal heuristic mode: {mode}")
    if mode == "none":
        return []

    branch = _as_binary(relaxed_branch)
    horizon = int(branch.size)
    late_start_idx = int(horizon // 2) if late_start is None else int(np.clip(late_start, 0, max(horizon - 1, 0)))
    all_indices = np.arange(horizon, dtype=np.int32)
    late_indices = np.arange(late_start_idx, horizon, dtype=np.int32)
    candidates: list[HeuristicCandidate] = []

    if mode == "round_repair":
        rounded = np.rint(branch)
        if rounded.sum() <= 0.0 and horizon > 0:
            rounded[int(np.argmax(branch))] = 1.0
        candidates.append(
            HeuristicCandidate(
                name="round_repair",
                branch=rounded,
                score=_candidate_score(branch, rounded),
                meta={"source": "round_repair"},
            )
        )

    elif mode == "topk":
        for k in topk_values:
            cand = _topk_branch_candidate(branch, all_indices, k)
            candidates.append(
                HeuristicCandidate(
                    name=f"topk_k{k}",
                    branch=cand,
                    score=_candidate_score(branch, cand),
                    meta={"k": int(k), "window": "all"},
                )
            )

    elif mode == "late_topk":
        for k in topk_values:
            cand = _topk_branch_candidate(branch, late_indices, k)
            candidates.append(
                HeuristicCandidate(
                    name=f"late_topk_k{k}",
                    branch=cand,
                    score=_candidate_score(branch, cand),
                    meta={"k": int(k), "window_start": late_start_idx},
                )
            )

    elif mode == "suffix":
        if horizon > 0:
            anchors = [int(np.argmax(branch))]
            if late_indices.size > 0:
                late_anchor = int(late_indices[np.argmax(branch[late_indices])])
                anchors.append(late_anchor)
            for anchor in anchors:
                cand = _suffix_candidate(branch, anchor)
                candidates.append(
                    HeuristicCandidate(
                        name=f"suffix_from_{anchor}",
                        branch=cand,
                        score=_candidate_score(branch, cand),
                        meta={"anchor": int(anchor)},
                    )
                )

    return _deduplicate_candidates(candidates, max_candidates=max_candidates)

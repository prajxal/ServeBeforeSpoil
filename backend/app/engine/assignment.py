"""Optimal multi-round volunteer-order assignment with runner-up explanations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.engine.cleaning import load_clean_data
from app.engine.scoring import ScoreMatrix, compute_score_matrix, normalize_weights


@dataclass(frozen=True)
class RunnerUpCandidate:
    """Runner-up volunteer details for explaining why an order went to someone else."""

    volunteer_id: int
    total_score: float
    distance_score: float
    time_fit_score: float
    capacity_score: float
    urgency_score: float
    score_delta: float


@dataclass(frozen=True)
class AssignmentRecord:
    """Single assigned (volunteer, order) pair in a round with top-2 runner-ups."""

    round_number: int
    volunteer_id: int
    request_id: int
    total_score: float
    distance_score: float
    time_fit_score: float
    capacity_score: float
    urgency_score: float
    distance_km: float
    runner_ups: list[RunnerUpCandidate]


@dataclass(frozen=True)
class AssignmentResult:
    """Full multi-round assignment output."""

    assignments: list[AssignmentRecord]
    unassigned_request_ids: list[int]
    weights: dict[str, float]
    rounds_executed: int

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten assignments (without nested runner-up lists) into a DataFrame."""
        rows = [
            {
                "round_number": a.round_number,
                "volunteer_id": a.volunteer_id,
                "request_id": a.request_id,
                "total_score": a.total_score,
                "distance_score": a.distance_score,
                "time_fit_score": a.time_fit_score,
                "capacity_score": a.capacity_score,
                "urgency_score": a.urgency_score,
                "distance_km": a.distance_km,
                "runner_up_ids": [r.volunteer_id for r in a.runner_ups],
            }
            for a in self.assignments
        ]
        return pd.DataFrame(rows)


def _extract_top_runner_ups(
    score_matrix: ScoreMatrix,
    assigned_v_idx: int,
    order_idx: int,
    top_k: int = 2,
) -> list[RunnerUpCandidate]:
    """Return top-k alternative volunteers for order_idx ranked by total_score descending."""
    n_vols = len(score_matrix.volunteer_ids)
    assigned_score = float(score_matrix.total_score[assigned_v_idx, order_idx])

    candidates: list[tuple[float, int, int]] = []
    for v_idx in range(n_vols):
        if v_idx == assigned_v_idx:
            continue
        score = float(score_matrix.total_score[v_idx, order_idx])
        vol_id = int(score_matrix.volunteer_ids[v_idx])
        # Sort by total_score descending, then volunteer_id ascending for determinism.
        candidates.append((-score, vol_id, v_idx))

    candidates.sort()
    runner_ups: list[RunnerUpCandidate] = []
    for neg_score, vol_id, v_idx in candidates[:top_k]:
        score = -neg_score
        runner_ups.append(
            RunnerUpCandidate(
                volunteer_id=vol_id,
                total_score=round(score, 6),
                distance_score=round(float(score_matrix.distance_score[v_idx, order_idx]), 6),
                time_fit_score=round(float(score_matrix.time_fit_score[v_idx, order_idx]), 6),
                capacity_score=round(float(score_matrix.capacity_score[v_idx, order_idx]), 6),
                urgency_score=round(float(score_matrix.urgency_score[v_idx, order_idx]), 6),
                score_delta=round(assigned_score - score, 6),
            )
        )
    return runner_ups


def solve_assignments(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    max_rounds: int | None = None,
) -> AssignmentResult:
    """Solve unbalanced volunteer-order matching in rounds via linear_sum_assignment.

    Unbalanced matching strategy (50 volunteers vs. 500 orders):
    Instead of pre-filtering each batch to the top-N orders by urgency before solving
    (which makes column-constant urgency invisible inside a square 50x50 matrix), each
    dispatch round builds the full rectangular ``(n_volunteers, n_unassigned_orders)``
    cost matrix ``1.0 - total_score`` over all remaining unassigned orders and passes it
    directly to ``scipy.optimize.linear_sum_assignment``. Because ``linear_sum_assignment``
    supports rectangular matrices, each round globally selects the optimal up-to-V orders
    (letting ``urgency_score`` compete directly with distance, time fit, and capacity to
    pull urgent orders into earlier rounds) until all orders are assigned or ``max_rounds``
    is reached.
    """
    norm_weights = normalize_weights(weights)
    if volunteers_df.empty or orders_df.empty:
        return AssignmentResult(
            assignments=[],
            unassigned_request_ids=[int(r) for r in orders_df.get("request_id", [])],
            weights=norm_weights,
            rounds_executed=0,
        )

    score_matrix = compute_score_matrix(volunteers_df, orders_df, weights=norm_weights)
    remaining_cols = np.arange(len(orders_df), dtype=np.int64)

    assignments: list[AssignmentRecord] = []
    round_number = 0

    while remaining_cols.size > 0 and (max_rounds is None or round_number < max_rounds):
        round_number += 1
        cost_matrix = 1.0 - score_matrix.total_score[:, remaining_cols]
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        assigned_global_cols = remaining_cols[col_ind]

        round_records: list[AssignmentRecord] = []
        for v_idx, o_idx in zip(row_ind.tolist(), assigned_global_cols.tolist(), strict=True):
            runner_ups = _extract_top_runner_ups(score_matrix, v_idx, o_idx, top_k=2)
            round_records.append(
                AssignmentRecord(
                    round_number=round_number,
                    volunteer_id=int(score_matrix.volunteer_ids[v_idx]),
                    request_id=int(score_matrix.request_ids[o_idx]),
                    total_score=round(float(score_matrix.total_score[v_idx, o_idx]), 6),
                    distance_score=round(float(score_matrix.distance_score[v_idx, o_idx]), 6),
                    time_fit_score=round(float(score_matrix.time_fit_score[v_idx, o_idx]), 6),
                    capacity_score=round(float(score_matrix.capacity_score[v_idx, o_idx]), 6),
                    urgency_score=round(float(score_matrix.urgency_score[v_idx, o_idx]), 6),
                    distance_km=round(float(score_matrix.distance_km[v_idx, o_idx]), 4),
                    runner_ups=runner_ups,
                )
            )

        round_records.sort(key=lambda r: r.volunteer_id)
        assignments.extend(round_records)
        remaining_cols = np.delete(remaining_cols, col_ind)

    unassigned = [int(score_matrix.request_ids[idx]) for idx in remaining_cols.tolist()]
    return AssignmentResult(
        assignments=assignments,
        unassigned_request_ids=unassigned,
        weights=norm_weights,
        rounds_executed=round_number,
    )


def main() -> None:
    orders_df, volunteers_df = load_clean_data()
    result = solve_assignments(volunteers_df, orders_df)
    df = result.to_dataframe()
    perishable_ids = set(orders_df.loc[orders_df["perishable"], "request_id"].tolist())

    print(
        f"Assigned {len(result.assignments)} orders across {result.rounds_executed} rounds "
        f"(unassigned={len(result.unassigned_request_ids)})"
    )
    print(f"Mean total_score={df['total_score'].mean():.4f}, mean distance_km={df['distance_km'].mean():.2f}")

    for r_num, group in df.groupby("round_number"):
        p_count = sum(req_id in perishable_ids for req_id in group["request_id"])
        print(
            f"  Round {int(r_num):>2}: {len(group):>2} orders | "
            f"mean_total={group['total_score'].mean():.4f} | perishable={p_count:>2}"
        )

    if result.assignments:
        sample = result.assignments[0]
        print(
            f"\nSample assignment (Round {sample.round_number}): "
            f"Volunteer {sample.volunteer_id} -> Order {sample.request_id} "
            f"(total={sample.total_score:.4f}, dist={sample.distance_km:.2f} km)"
        )
        for rank, ru in enumerate(sample.runner_ups, start=1):
            print(
                f"  Runner-up #{rank}: Volunteer {ru.volunteer_id} "
                f"(total={ru.total_score:.4f}, delta={ru.score_delta:+.4f}, "
                f"dist={ru.distance_score:.3f}, time={ru.time_fit_score:.3f}, "
                f"cap={ru.capacity_score:.3f}, urg={ru.urgency_score:.3f})"
            )


if __name__ == "__main__":
    main()

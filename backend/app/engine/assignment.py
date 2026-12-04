"""Exact slot-based assignment solver and legacy greedy round-by-round baseline."""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.engine.cleaning import load_clean_data
from app.engine.scenario import ScenarioConfig, build_scenario, time_to_minutes
from app.engine.scoring import (
    PriorityMode,
    ScoreMatrix,
    SlotScoreMatrix,
    compute_score_matrix,
    compute_slot_score_matrix,
    default_weights_for_mode,
    normalize_weights,
)

INFEASIBLE_COST = 1e6
SKIP_COST = 1.0
UnassignedReason = Literal["no_feasible_slot", "outcompeted"]


@dataclass(frozen=True)
class RunnerUpCandidate:
    """Alternative volunteer candidate for explaining why an order went elsewhere."""

    volunteer_id: int
    total_score: float
    distance_score: float
    freshness_score: float
    capacity_score: float
    urgency_score: float
    score_delta: float
    slot_start: dt.time | None = None


@dataclass(frozen=True)
class SlotAssignmentRecord:
    """Single assigned (volunteer, slot, order) match with component scores and runner-ups."""

    volunteer_id: int
    request_id: int
    slot_start: dt.time
    slot_end: dt.time
    slot_index: int
    wave: int
    total_score: float
    distance_score: float
    freshness_score: float
    capacity_score: float
    urgency_score: float
    distance_km: float
    minutes_to_deadline: int
    runner_ups: list[RunnerUpCandidate]


@dataclass(frozen=True)
class UnassignedOrderRecord:
    """Unserved order with structural or competitive reason code."""

    request_id: int
    reason: UnassignedReason


@dataclass(frozen=True)
class SlotAssignmentResult:
    """Full output of the exact one-shot slot-based assignment solver."""

    assignments: list[SlotAssignmentRecord]
    unassigned: list[UnassignedOrderRecord]
    weights: dict[str, float]
    scenario_config: ScenarioConfig
    total_slots: int
    feasible_edges: int
    solve_time_ms: float
    priority_mode: PriorityMode = "strict"
    perishable_skip_penalty: float = 0.0

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten served assignments into a DataFrame for analysis."""
        rows = [
            {
                "volunteer_id": a.volunteer_id,
                "request_id": a.request_id,
                "slot_start": a.slot_start,
                "slot_index": a.slot_index,
                "wave": a.wave,
                "total_score": a.total_score,
                "distance_score": a.distance_score,
                "freshness_score": a.freshness_score,
                "capacity_score": a.capacity_score,
                "urgency_score": a.urgency_score,
                "distance_km": a.distance_km,
                "minutes_to_deadline": a.minutes_to_deadline,
                "runner_up_ids": [r.volunteer_id for r in a.runner_ups],
            }
            for a in self.assignments
        ]
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class AssignmentRecord:
    """Single assigned (volunteer, order) pair from the legacy round-by-round baseline."""

    round_number: int
    volunteer_id: int
    request_id: int
    total_score: float
    distance_score: float
    freshness_score: float
    capacity_score: float
    urgency_score: float
    distance_km: float
    runner_ups: list[RunnerUpCandidate]


@dataclass(frozen=True)
class AssignmentResult:
    """Full output from the legacy round-by-round baseline solver."""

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
                "freshness_score": a.freshness_score,
                "capacity_score": a.capacity_score,
                "urgency_score": a.urgency_score,
                "distance_km": a.distance_km,
                "runner_up_ids": [r.volunteer_id for r in a.runner_ups],
            }
            for a in self.assignments
        ]
        return pd.DataFrame(rows)


def _extract_slot_runner_ups(
    slot_matrix: SlotScoreMatrix,
    chosen_v_idx: int,
    order_idx: int,
    chosen_total: float,
    top_k: int = 2,
) -> list[RunnerUpCandidate]:
    """Return top-k alternative volunteers (at their best feasible slot for order_idx)."""
    best_per_vol: dict[int, tuple[float, int, int]] = {}
    for row_idx, (v_idx, s_idx) in enumerate(slot_matrix.active_vol_slots):
        if v_idx == chosen_v_idx or not slot_matrix.feasible[row_idx, order_idx]:
            continue
        score = float(slot_matrix.total_score[row_idx, order_idx])
        prev = best_per_vol.get(v_idx)
        # Keep highest score per volunteer, breaking ties by earlier slot_index.
        if prev is None or score > prev[0] or (score == prev[0] and s_idx < prev[1]):
            best_per_vol[v_idx] = (score, s_idx, row_idx)

    ranked: list[tuple[float, int, int, int]] = []
    for v_idx, (score, s_idx, row_idx) in best_per_vol.items():
        vol_id = int(slot_matrix.volunteer_ids[v_idx])
        ranked.append((-score, vol_id, s_idx, row_idx))
    ranked.sort()

    runner_ups: list[RunnerUpCandidate] = []
    for neg_score, vol_id, s_idx, row_idx in ranked[:top_k]:
        score = -neg_score
        runner_ups.append(
            RunnerUpCandidate(
                volunteer_id=vol_id,
                slot_start=slot_matrix.slots[s_idx][0],
                total_score=round(score, 6),
                distance_score=round(float(slot_matrix.distance_score[row_idx, order_idx]), 6),
                freshness_score=round(float(slot_matrix.freshness_score[row_idx, order_idx]), 6),
                capacity_score=round(float(slot_matrix.capacity_score[row_idx, order_idx]), 6),
                urgency_score=round(float(slot_matrix.urgency_score[row_idx, order_idx]), 6),
                score_delta=round(chosen_total - score, 6),
            )
        )
    return runner_ups


def strict_skip_penalty_for_orders(n_orders: int) -> float:
    """Penalty M = N_orders + 1 guarantees no secondary-score gain outweighs 1 spoiled perishable."""
    return float(max(0, n_orders) + 1)


def solve_slot_assignment(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    scenario_cfg: ScenarioConfig | None = None,
    perishable_skip_penalty: float | None = None,
    priority_mode: PriorityMode = "strict",
) -> SlotAssignmentResult:
    """Solve the exact global (volunteer, slot) -> order assignment via one linear_sum_assignment call.

    In ``"strict"`` mode (the default), perishable dummy skip rows carry penalty ``N_orders + 1``
    so maximizing the global objective strictly minimizes spoiled perishables before optimizing
    the weighted secondary score. In ``"balanced"`` mode, penalty is 0.0 and secondary weights
    trade off spoilage urgency directly against route/freshness/capacity criteria.
    """
    if priority_mode not in ("strict", "balanced"):
        raise ValueError(f"Unsupported priority_mode: {priority_mode!r}")

    t0 = time.perf_counter()
    cfg = scenario_cfg if scenario_cfg is not None else ScenarioConfig()
    norm_weights = normalize_weights(
        weights if weights is not None else default_weights_for_mode(priority_mode)
    )

    if not {"ready_time", "spoil_deadline", "shelf_life_min", "simulated"} <= set(
        orders_df.columns
    ):
        orders_df, volunteers_df = build_scenario(orders_df, volunteers_df, cfg)

    slot_matrix = compute_slot_score_matrix(
        volunteers_df, orders_df, cfg=cfg, weights=norm_weights
    )
    n_rows = len(slot_matrix.active_vol_slots)
    n_orders = len(orders_df)
    feasible_edges = int(slot_matrix.feasible.sum())

    if perishable_skip_penalty is not None:
        resolved_penalty = max(0.0, float(perishable_skip_penalty))
    elif priority_mode == "strict":
        resolved_penalty = strict_skip_penalty_for_orders(n_orders)
    else:
        resolved_penalty = 0.0

    if n_orders == 0:
        return SlotAssignmentResult(
            assignments=[],
            unassigned=[],
            weights=norm_weights,
            scenario_config=cfg,
            total_slots=len(slot_matrix.slots),
            feasible_edges=0,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            priority_mode=priority_mode,
            perishable_skip_penalty=resolved_penalty,
        )

    # Ensure infeasible entries always strictly dominate skipping all perishable orders.
    infeasible_cost = INFEASIBLE_COST
    if resolved_penalty > 0.0:
        infeasible_cost = max(
            INFEASIBLE_COST, (SKIP_COST + resolved_penalty + 10.0) * max(1, n_orders)
        )

    # Build (R + N) x N cost matrix: R active (v, s) rows + N per-order dummy skip rows.
    cost_matrix = np.full((n_rows + n_orders, n_orders), infeasible_cost, dtype=np.float64)
    if n_rows > 0:
        real_costs = np.where(
            slot_matrix.feasible, 1.0 - slot_matrix.total_score, infeasible_cost
        )
        cost_matrix[:n_rows, :] = real_costs
    diag_idx = np.arange(n_orders, dtype=np.int64)
    skip_costs = np.full(n_orders, SKIP_COST, dtype=np.float64)
    if resolved_penalty > 0.0:
        is_perishable = orders_df["perishable"].to_numpy(dtype=bool)
        skip_costs = np.where(is_perishable, SKIP_COST + resolved_penalty, SKIP_COST)
    cost_matrix[n_rows + diag_idx, diag_idx] = skip_costs

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    deadlines_min = [time_to_minutes(t) for t in orders_df["spoil_deadline"]]
    assignments: list[SlotAssignmentRecord] = []
    unassigned: list[UnassignedOrderRecord] = []

    for r_idx, o_idx in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        req_id = int(slot_matrix.request_ids[o_idx])
        if r_idx < n_rows and bool(slot_matrix.feasible[r_idx, o_idx]):
            v_idx, s_idx = slot_matrix.active_vol_slots[r_idx]
            slot_start, slot_end = slot_matrix.slots[s_idx]
            chosen_total = float(slot_matrix.total_score[r_idx, o_idx])
            runner_ups = _extract_slot_runner_ups(
                slot_matrix, v_idx, o_idx, chosen_total, top_k=2
            )
            minutes_left = max(0, deadlines_min[o_idx] - time_to_minutes(slot_start))
            assignments.append(
                SlotAssignmentRecord(
                    volunteer_id=int(slot_matrix.volunteer_ids[v_idx]),
                    request_id=req_id,
                    slot_start=slot_start,
                    slot_end=slot_end,
                    slot_index=s_idx,
                    wave=s_idx + 1,
                    total_score=round(chosen_total, 6),
                    distance_score=round(float(slot_matrix.distance_score[r_idx, o_idx]), 6),
                    freshness_score=round(float(slot_matrix.freshness_score[r_idx, o_idx]), 6),
                    capacity_score=round(float(slot_matrix.capacity_score[r_idx, o_idx]), 6),
                    urgency_score=round(float(slot_matrix.urgency_score[r_idx, o_idx]), 6),
                    distance_km=round(float(slot_matrix.distance_km[r_idx, o_idx]), 4),
                    minutes_to_deadline=minutes_left,
                    runner_ups=runner_ups,
                )
            )
        else:
            has_any_feasible = n_rows > 0 and bool(slot_matrix.feasible[:, o_idx].any())
            reason: UnassignedReason = (
                "outcompeted" if has_any_feasible else "no_feasible_slot"
            )
            unassigned.append(UnassignedOrderRecord(request_id=req_id, reason=reason))

    assignments.sort(key=lambda rec: (rec.slot_index, rec.volunteer_id, rec.request_id))
    unassigned.sort(key=lambda rec: rec.request_id)

    return SlotAssignmentResult(
        assignments=assignments,
        unassigned=unassigned,
        weights=norm_weights,
        scenario_config=cfg,
        total_slots=len(slot_matrix.slots),
        feasible_edges=feasible_edges,
        solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        priority_mode=priority_mode,
        perishable_skip_penalty=resolved_penalty,
    )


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
                freshness_score=round(float(score_matrix.freshness_score[v_idx, order_idx]), 6),
                capacity_score=round(float(score_matrix.capacity_score[v_idx, order_idx]), 6),
                urgency_score=round(float(score_matrix.urgency_score[v_idx, order_idx]), 6),
                score_delta=round(assigned_score - score, 6),
            )
        )
    return runner_ups


def solve_rounds_baseline(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    max_rounds: int | None = None,
    use_end_location: bool = False,
) -> AssignmentResult:
    """Legacy round-by-round matching heuristic; greedy across rounds, not globally optimal.

    Kept as a baseline for comparing against the exact one-shot slot solver. Each round
    solves a volunteer x remaining-orders rectangular linear_sum_assignment without slot-level
    capacity or hard ready/deadline feasibility enforcement.
    """
    norm_weights = normalize_weights(weights)
    if volunteers_df.empty or orders_df.empty:
        return AssignmentResult(
            assignments=[],
            unassigned_request_ids=[int(r) for r in orders_df.get("request_id", [])],
            weights=norm_weights,
            rounds_executed=0,
        )

    score_matrix = compute_score_matrix(
        volunteers_df,
        orders_df,
        weights=norm_weights,
        use_end_location=use_end_location,
    )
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
                    freshness_score=round(float(score_matrix.freshness_score[v_idx, o_idx]), 6),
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
    result = solve_slot_assignment(volunteers_df, orders_df)
    df = result.to_dataframe()
    print(
        f"Exact slot solver: served {len(result.assignments)} / {len(orders_df)} orders "
        f"({len(result.unassigned)} unserved) across {result.total_slots} slots "
        f"({result.feasible_edges} feasible edges) in {result.solve_time_ms:.2f} ms"
    )
    if not df.empty:
        print(
            f"Mean total_score={df['total_score'].mean():.4f}, "
            f"sum total_score={df['total_score'].sum():.4f}, "
            f"mean distance_km={df['distance_km'].mean():.2f}"
        )


if __name__ == "__main__":
    main()

"""Non-vacuous dispatch KPIs, slot-feasible baselines, reference bounds, and evaluation experiments."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from app.engine.assignment import (
    INFEASIBLE_COST,
    SKIP_COST,
    SlotAssignmentRecord,
    SlotAssignmentResult,
    UnassignedOrderRecord,
    UnassignedReason,
    solve_slot_assignment,
)
from app.engine.cleaning import CLEAN_DATA_DIR, load_clean_data
from app.engine.scenario import (
    TEST_SEEDS,
    TUNING_SEEDS,
    ScenarioConfig,
    build_scenario,
    build_slot_grid,
    is_volunteer_available_for_slot,
    time_to_minutes,
)
from app.engine.scoring import (
    DEFAULT_WEIGHTS,
    SOFT_TUNED_WEIGHTS,
    STRICT_BALANCED_WEIGHTS,
    STRICT_DEFAULT_WEIGHTS,
    UNTUNED_WEIGHTS,
    PriorityMode,
    SlotScoreMatrix,
    compute_slot_score_matrix,
    normalize_weights,
    proportional_urgency_weights,
)

PolicyName = Literal[
    "fifo",
    "nearest_greedy",
    "edf_basic",
    "priority_greedy",
    "random",
    "rounds_hungarian",
    "slot_lsa",
]

ALL_POLICIES: tuple[PolicyName, ...] = (
    "fifo",
    "nearest_greedy",
    "edf_basic",
    "priority_greedy",
    "random",
    "rounds_hungarian",
    "slot_lsa",
)

BENCHMARK_METHODS: tuple[str, ...] = (
    "slot_lsa_strict",
    "slot_lsa_strict_balanced",
    "slot_lsa_soft",
    "slot_lsa_untuned",
    "priority_greedy",
    "edf_basic",
    "rounds_hungarian",
    "nearest_greedy",
    "fifo",
    "random",
    "pure_distance_optimum",
    "perishable_upper_bound",
)

SOLVABLE_BENCHMARK_METHODS: tuple[str, ...] = tuple(
    m for m in BENCHMARK_METHODS if m != "perishable_upper_bound"
)

TUNING_URGENCY_CANDIDATES: tuple[float, ...] = tuple(
    round(0.20 + 0.05 * i, 2) for i in range(9)
)

SECONDARY_SENSITIVITY_WEIGHTS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4)

KPI_KEYS: tuple[str, ...] = (
    "served_pct",
    "perishable_served_pct",
    "perishable_spoiled_count",
    "mean_freshness_at_pickup",
    "mean_wait_min_perishable",
    "mean_wait_min_non_perishable",
    "mean_volunteer_km",
    "total_km",
    "slot_utilisation",
    "mean_capacity_utilisation",
    "load_gini",
)


@dataclass(frozen=True)
class EvaluationKPIs:
    """Non-vacuous operational, capacity, and equity KPIs computed from any SlotAssignmentResult."""

    served_pct: float
    perishable_served_pct: float
    perishable_spoiled_count: int
    mean_freshness_at_pickup: float
    mean_wait_min_perishable: float
    mean_wait_min_non_perishable: float
    mean_volunteer_km: float
    total_km: float
    slot_utilisation: float
    mean_capacity_utilisation: float
    load_gini: float
    total_orders: int
    total_volunteers: int
    assigned_orders: int
    unassigned_orders: int
    total_slots: int
    used_slots: int
    available_slots: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_gini(values: list[int] | np.ndarray) -> float:
    """Compute the Gini coefficient in [0, 1) over non-negative volunteer order counts."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    sorted_arr = np.sort(arr)
    indices = np.arange(1, n + 1, dtype=np.float64)
    gini = (2.0 * float(np.sum(indices * sorted_arr))) / (n * total) - (n + 1.0) / n
    return round(max(0.0, gini), 4)


def compute_evaluation_kpis(
    result: SlotAssignmentResult,
    orders_df: pd.DataFrame,
    volunteers_df: pd.DataFrame,
    cfg: ScenarioConfig | None = None,
) -> EvaluationKPIs:
    """Compute all non-vacuous operational, spoilage, distance, capacity, and fairness KPIs."""
    resolved_cfg = cfg if cfg is not None else result.scenario_config
    total_orders = int(len(orders_df))
    total_vols = int(len(volunteers_df))
    assigned_orders = len(result.assignments)
    unassigned_orders = total_orders - assigned_orders

    order_perish = {
        int(row.request_id): bool(row.perishable)
        for row in orders_df.itertuples(index=False)
    }
    order_ready = {
        int(row.request_id): time_to_minutes(row.ready_time)
        for row in orders_df.itertuples(index=False)
    }
    order_qty = {
        int(row.request_id): int(row.quantity)
        for row in orders_df.itertuples(index=False)
    }
    vol_cap = {
        int(row.volunteer_id): int(row.capacity)
        for row in volunteers_df.itertuples(index=False)
    }

    total_perishable = sum(1 for is_p in order_perish.values() if is_p)
    perishable_assignments = [
        a for a in result.assignments if order_perish.get(a.request_id, False)
    ]
    non_perishable_assignments = [
        a for a in result.assignments if not order_perish.get(a.request_id, False)
    ]
    perishable_served = len(perishable_assignments)
    perishable_spoiled = total_perishable - perishable_served

    served_pct = round(assigned_orders / total_orders * 100.0, 2) if total_orders > 0 else 0.0
    perishable_served_pct = (
        round(perishable_served / total_perishable * 100.0, 2)
        if total_perishable > 0
        else 0.0
    )
    mean_freshness_at_pickup = (
        round(sum(a.freshness_score for a in perishable_assignments) / perishable_served, 4)
        if perishable_served > 0
        else 0.0
    )

    p_waits = [
        max(0, time_to_minutes(a.slot_start) - order_ready[a.request_id])
        for a in perishable_assignments
        if a.request_id in order_ready
    ]
    np_waits = [
        max(0, time_to_minutes(a.slot_start) - order_ready[a.request_id])
        for a in non_perishable_assignments
        if a.request_id in order_ready
    ]
    mean_wait_min_perishable = round(sum(p_waits) / len(p_waits), 2) if p_waits else 0.0
    mean_wait_min_non_perishable = round(sum(np_waits) / len(np_waits), 2) if np_waits else 0.0

    total_km = round(sum(a.distance_km for a in result.assignments), 2)
    mean_volunteer_km = round(total_km / total_vols, 4) if total_vols > 0 else 0.0

    slots = build_slot_grid(
        resolved_cfg.day_start, resolved_cfg.day_end, resolved_cfg.slot_minutes
    )
    available_slots = sum(
        1
        for intervals in volunteers_df["availability"]
        for slot_start, slot_end in slots
        if is_volunteer_available_for_slot(intervals, slot_start, slot_end)
    )
    used_slots = len({(a.volunteer_id, a.slot_index) for a in result.assignments})
    slot_utilisation = (
        round(used_slots / available_slots, 4) if available_slots > 0 else 0.0
    )

    cap_ratios = [
        order_qty[a.request_id] / vol_cap[a.volunteer_id]
        for a in result.assignments
        if a.request_id in order_qty and vol_cap.get(a.volunteer_id, 0) > 0
    ]
    mean_capacity_utilisation = (
        round(sum(cap_ratios) / len(cap_ratios), 4) if cap_ratios else 0.0
    )

    vol_counts = Counter(a.volunteer_id for a in result.assignments)
    loads = [
        vol_counts.get(int(vid), 0) for vid in volunteers_df["volunteer_id"].tolist()
    ]
    load_gini = compute_gini(loads)

    return EvaluationKPIs(
        served_pct=served_pct,
        perishable_served_pct=perishable_served_pct,
        perishable_spoiled_count=perishable_spoiled,
        mean_freshness_at_pickup=mean_freshness_at_pickup,
        mean_wait_min_perishable=mean_wait_min_perishable,
        mean_wait_min_non_perishable=mean_wait_min_non_perishable,
        mean_volunteer_km=mean_volunteer_km,
        total_km=total_km,
        slot_utilisation=slot_utilisation,
        mean_capacity_utilisation=mean_capacity_utilisation,
        load_gini=load_gini,
        total_orders=total_orders,
        total_volunteers=total_vols,
        assigned_orders=assigned_orders,
        unassigned_orders=unassigned_orders,
        total_slots=len(slots),
        used_slots=used_slots,
        available_slots=available_slots,
    )


def _record_from_slot_matrix(
    slot_matrix: SlotScoreMatrix,
    row_idx: int,
    order_idx: int,
    deadlines_min: list[int],
) -> SlotAssignmentRecord:
    v_idx, s_idx = slot_matrix.active_vol_slots[row_idx]
    slot_start, slot_end = slot_matrix.slots[s_idx]
    minutes_left = max(0, deadlines_min[order_idx] - time_to_minutes(slot_start))
    return SlotAssignmentRecord(
        volunteer_id=int(slot_matrix.volunteer_ids[v_idx]),
        request_id=int(slot_matrix.request_ids[order_idx]),
        slot_start=slot_start,
        slot_end=slot_end,
        slot_index=s_idx,
        wave=s_idx + 1,
        total_score=round(float(slot_matrix.total_score[row_idx, order_idx]), 6),
        distance_score=round(float(slot_matrix.distance_score[row_idx, order_idx]), 6),
        freshness_score=round(float(slot_matrix.freshness_score[row_idx, order_idx]), 6),
        capacity_score=round(float(slot_matrix.capacity_score[row_idx, order_idx]), 6),
        urgency_score=round(float(slot_matrix.urgency_score[row_idx, order_idx]), 6),
        distance_km=round(float(slot_matrix.distance_km[row_idx, order_idx]), 4),
        minutes_to_deadline=minutes_left,
        runner_ups=[],
    )


def _build_unassigned_list(
    slot_matrix: SlotScoreMatrix,
    served_o_indices: set[int],
) -> list[UnassignedOrderRecord]:
    n_rows, n_orders = slot_matrix.feasible.shape
    unassigned: list[UnassignedOrderRecord] = []
    for o_idx in range(n_orders):
        if o_idx in served_o_indices:
            continue
        has_feasible = n_rows > 0 and bool(slot_matrix.feasible[:, o_idx].any())
        reason: UnassignedReason = "outcompeted" if has_feasible else "no_feasible_slot"
        unassigned.append(
            UnassignedOrderRecord(
                request_id=int(slot_matrix.request_ids[o_idx]),
                reason=reason,
            )
        )
    unassigned.sort(key=lambda r: r.request_id)
    return unassigned


def _rows_by_slot(slot_matrix: SlotScoreMatrix) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = {s_idx: [] for s_idx in range(len(slot_matrix.slots))}
    for row_idx, (_, s_idx) in enumerate(slot_matrix.active_vol_slots):
        grouped[s_idx].append(row_idx)
    return grouped


def _match_nearest_pairs_in_slot(
    slot_matrix: SlotScoreMatrix,
    available_rows: list[int],
    candidate_orders: list[int],
    req_ids: list[int],
    deadlines_min: list[int],
    served_orders: set[int],
    used_rows: set[int],
) -> list[SlotAssignmentRecord]:
    """Greedily match globally closest feasible (volunteer, order) pairs in a single slot."""
    if not available_rows or not candidate_orders:
        return []
    candidates: list[tuple[float, int, int, int, int]] = []
    for row_idx in available_rows:
        if row_idx in used_rows:
            continue
        vol_id = int(slot_matrix.volunteer_ids[slot_matrix.active_vol_slots[row_idx][0]])
        for o_idx in candidate_orders:
            if o_idx in served_orders:
                continue
            if bool(slot_matrix.feasible[row_idx, o_idx]):
                candidates.append(
                    (
                        float(slot_matrix.distance_km[row_idx, o_idx]),
                        vol_id,
                        req_ids[o_idx],
                        row_idx,
                        o_idx,
                    )
                )
    candidates.sort()
    matched: list[SlotAssignmentRecord] = []
    for _, _, _, row_idx, o_idx in candidates:
        if row_idx in used_rows or o_idx in served_orders:
            continue
        used_rows.add(row_idx)
        served_orders.add(o_idx)
        matched.append(_record_from_slot_matrix(slot_matrix, row_idx, o_idx, deadlines_min))
    return matched


def _assign_orders_in_order(
    slot_matrix: SlotScoreMatrix,
    available_rows: set[int],
    ordered_indices: list[int],
    deadlines_min: list[int],
    served_orders: set[int],
    rng: np.random.Generator | None = None,
) -> list[SlotAssignmentRecord]:
    """Assign each order in priority order to its nearest eligible volunteer (or random if rng)."""
    matched: list[SlotAssignmentRecord] = []
    for o_idx in ordered_indices:
        feasible_rows = [
            r for r in available_rows if bool(slot_matrix.feasible[r, o_idx])
        ]
        if not feasible_rows:
            continue
        if rng is not None:
            chosen_row = int(feasible_rows[int(rng.integers(0, len(feasible_rows)))])
        else:
            chosen_row = min(
                feasible_rows,
                key=lambda r: (
                    float(slot_matrix.distance_km[r, o_idx]),
                    int(slot_matrix.volunteer_ids[slot_matrix.active_vol_slots[r][0]]),
                ),
            )
        available_rows.remove(chosen_row)
        served_orders.add(o_idx)
        matched.append(_record_from_slot_matrix(slot_matrix, chosen_row, o_idx, deadlines_min))
    return matched


def compute_perishable_upper_bound(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    scenario_cfg: ScenarioConfig | None = None,
) -> int:
    """Maximum-cardinality bipartite matching of perishable orders to feasible (v, s) rows."""
    resolved_cfg = scenario_cfg if scenario_cfg is not None else ScenarioConfig()
    if not {"ready_time", "spoil_deadline", "shelf_life_min", "simulated"} <= set(
        orders_df.columns
    ):
        orders_df, volunteers_df = build_scenario(orders_df, volunteers_df, resolved_cfg)

    slot_matrix = compute_slot_score_matrix(volunteers_df, orders_df, cfg=resolved_cfg)
    perish_mask = orders_df["perishable"].to_numpy(dtype=bool)
    if slot_matrix.feasible.shape[0] == 0 or not bool(perish_mask.any()):
        return 0
    adj = csr_matrix(slot_matrix.feasible[:, perish_mask].astype(np.int8))
    matched = maximum_bipartite_matching(adj, perm_type="column")
    return int(np.sum(matched >= 0))


def solve_pure_distance_optimum(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    scenario_cfg: ScenarioConfig | None = None,
) -> SlotAssignmentResult:
    """Experiment-only distance floor: exact min total km over max served orders, no perishable priority."""
    t0 = time.perf_counter()
    resolved_cfg = scenario_cfg if scenario_cfg is not None else ScenarioConfig()
    if not {"ready_time", "spoil_deadline", "shelf_life_min", "simulated"} <= set(
        orders_df.columns
    ):
        orders_df, volunteers_df = build_scenario(orders_df, volunteers_df, resolved_cfg)

    slot_matrix = compute_slot_score_matrix(
        volunteers_df, orders_df, cfg=resolved_cfg, weights=STRICT_DEFAULT_WEIGHTS
    )
    n_rows, n_orders = slot_matrix.feasible.shape
    feasible_edges = int(slot_matrix.feasible.sum())

    if n_orders == 0:
        return SlotAssignmentResult(
            assignments=[],
            unassigned=[],
            weights=dict(STRICT_DEFAULT_WEIGHTS),
            scenario_config=resolved_cfg,
            total_slots=len(slot_matrix.slots),
            feasible_edges=0,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            priority_mode="balanced",
            perishable_skip_penalty=0.0,
        )

    # Normalizing by an upper bound strictly exceeding total distance over ALL orders keeps
    # sum_{(r, o) in M} (km / scale) < 1.0 = dummy skip cost, ensuring exact max cardinality
    # first and exact minimum total km second.
    if n_rows > 0:
        per_order_max = np.max(
            np.where(slot_matrix.feasible, slot_matrix.distance_km, 0.0), axis=0
        )
        scale = float(np.sum(per_order_max)) + 100.0
    else:
        scale = 100.0

    infeasible_cost = max(INFEASIBLE_COST, 100.0 * max(1, n_orders))
    cost_matrix = np.full((n_rows + n_orders, n_orders), infeasible_cost, dtype=np.float64)
    if n_rows > 0:
        cost_matrix[:n_rows, :] = np.where(
            slot_matrix.feasible, slot_matrix.distance_km / scale, infeasible_cost
        )
    diag = np.arange(n_orders, dtype=np.int64)
    cost_matrix[n_rows + diag, diag] = SKIP_COST

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    deadlines_min = [time_to_minutes(t) for t in orders_df["spoil_deadline"]]
    assignments: list[SlotAssignmentRecord] = []
    served_orders: set[int] = set()
    for r_idx, o_idx in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if r_idx < n_rows and bool(slot_matrix.feasible[r_idx, o_idx]):
            served_orders.add(o_idx)
            assignments.append(
                _record_from_slot_matrix(slot_matrix, r_idx, o_idx, deadlines_min)
            )
    assignments.sort(key=lambda rec: (rec.slot_index, rec.volunteer_id, rec.request_id))
    unassigned = _build_unassigned_list(slot_matrix, served_orders)

    return SlotAssignmentResult(
        assignments=assignments,
        unassigned=unassigned,
        weights=dict(STRICT_DEFAULT_WEIGHTS),
        scenario_config=resolved_cfg,
        total_slots=len(slot_matrix.slots),
        feasible_edges=feasible_edges,
        solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        priority_mode="balanced",
        perishable_skip_penalty=0.0,
    )


def solve_slot_lsa_strict_balanced(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    scenario_cfg: ScenarioConfig | None = None,
) -> SlotAssignmentResult:
    """Experiment-only strict priority mode combined with fixed 'Balanced criteria' weights."""
    return solve_slot_assignment(
        volunteers_df,
        orders_df,
        weights=STRICT_BALANCED_WEIGHTS,
        scenario_cfg=scenario_cfg,
        priority_mode="strict",
    )


def run_baseline_policy(
    policy: PolicyName,
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    cfg: ScenarioConfig | None = None,
    weights: Mapping[str, float] | None = None,
    random_seed: int | None = None,
    priority_mode: PriorityMode = "strict",
) -> SlotAssignmentResult:
    """Run one dispatch policy (proposed or slot-feasible baseline) under identical feasibility."""
    resolved_cfg = cfg if cfg is not None else ScenarioConfig()
    if not {"ready_time", "spoil_deadline", "shelf_life_min", "simulated"} <= set(
        orders_df.columns
    ):
        orders_df, volunteers_df = build_scenario(orders_df, volunteers_df, resolved_cfg)

    if policy == "slot_lsa":
        return solve_slot_assignment(
            volunteers_df,
            orders_df,
            weights=weights,
            scenario_cfg=resolved_cfg,
            priority_mode=priority_mode,
        )

    t0 = time.perf_counter()
    norm_weights = normalize_weights(weights)
    slot_matrix = compute_slot_score_matrix(
        volunteers_df, orders_df, cfg=resolved_cfg, weights=norm_weights
    )
    n_orders = len(orders_df)
    feasible_edges = int(slot_matrix.feasible.sum())
    deadlines_min = [time_to_minutes(t) for t in orders_df["spoil_deadline"]]
    ready_min = [time_to_minutes(t) for t in orders_df["ready_time"]]
    is_perishable = orders_df["perishable"].to_numpy(dtype=bool).tolist()
    req_ids = [int(r) for r in slot_matrix.request_ids.tolist()]

    rows_per_slot = _rows_by_slot(slot_matrix)
    served_orders: set[int] = set()
    assignments: list[SlotAssignmentRecord] = []

    rng = (
        np.random.default_rng(
            random_seed if random_seed is not None else resolved_cfg.seed
        )
        if policy == "random"
        else None
    )

    for s_idx in range(len(slot_matrix.slots)):
        slot_rows = rows_per_slot[s_idx]
        if not slot_rows:
            continue

        remaining_orders = [
            o_idx
            for o_idx in range(n_orders)
            if o_idx not in served_orders and bool(slot_matrix.feasible[slot_rows, o_idx].any())
        ]
        if not remaining_orders:
            continue

        if policy == "rounds_hungarian":
            r_arr = np.array(slot_rows, dtype=np.int64)
            o_arr = np.array(remaining_orders, dtype=np.int64)
            sub_feasible = slot_matrix.feasible[np.ix_(r_arr, o_arr)]
            sub_scores = slot_matrix.total_score[np.ix_(r_arr, o_arr)]
            n_r, n_c = sub_feasible.shape
            cost = np.full((n_r + n_c, n_c), INFEASIBLE_COST, dtype=np.float64)
            cost[:n_r, :] = np.where(sub_feasible, 1.0 - sub_scores, INFEASIBLE_COST)
            diag = np.arange(n_c, dtype=np.int64)
            cost[n_r + diag, diag] = SKIP_COST

            r_ind, c_ind = linear_sum_assignment(cost)
            for local_r, local_c in zip(r_ind.tolist(), c_ind.tolist(), strict=True):
                if local_r < n_r and bool(sub_feasible[local_r, local_c]):
                    row_idx = int(r_arr[local_r])
                    o_idx = int(o_arr[local_c])
                    served_orders.add(o_idx)
                    assignments.append(
                        _record_from_slot_matrix(slot_matrix, row_idx, o_idx, deadlines_min)
                    )
            continue

        if policy == "nearest_greedy":
            used_rows: set[int] = set()
            assignments.extend(
                _match_nearest_pairs_in_slot(
                    slot_matrix,
                    slot_rows,
                    remaining_orders,
                    req_ids,
                    deadlines_min,
                    served_orders,
                    used_rows,
                )
            )
            continue

        if policy == "priority_greedy":
            perish_orders = [o for o in remaining_orders if is_perishable[o]]
            non_perish_orders = [o for o in remaining_orders if not is_perishable[o]]
            perish_orders.sort(
                key=lambda o: (
                    deadlines_min[o],
                    min(
                        float(slot_matrix.distance_km[r, o])
                        for r in slot_rows
                        if bool(slot_matrix.feasible[r, o])
                    ),
                    req_ids[o],
                )
            )
            available_rows = set(slot_rows)
            assignments.extend(
                _assign_orders_in_order(
                    slot_matrix,
                    available_rows,
                    perish_orders,
                    deadlines_min,
                    served_orders,
                )
            )
            used_rows = set(slot_rows) - available_rows
            assignments.extend(
                _match_nearest_pairs_in_slot(
                    slot_matrix,
                    sorted(available_rows),
                    non_perish_orders,
                    req_ids,
                    deadlines_min,
                    served_orders,
                    used_rows,
                )
            )
            continue

        if policy == "fifo":
            ordered_indices = sorted(remaining_orders, key=lambda o: req_ids[o])
        elif policy == "edf_basic":
            ordered_indices = sorted(
                remaining_orders,
                key=lambda o: (deadlines_min[o], ready_min[o], req_ids[o]),
            )
        elif policy == "random":
            assert rng is not None
            perm = rng.permutation(len(remaining_orders))
            ordered_indices = [remaining_orders[int(idx)] for idx in perm]
        else:
            raise ValueError(f"Unsupported baseline policy: {policy!r}")

        available_rows = set(slot_rows)
        assignments.extend(
            _assign_orders_in_order(
                slot_matrix,
                available_rows,
                ordered_indices,
                deadlines_min,
                served_orders,
                rng=rng if policy == "random" else None,
            )
        )

    assignments.sort(key=lambda rec: (rec.slot_index, rec.volunteer_id, rec.request_id))
    unassigned = _build_unassigned_list(slot_matrix, served_orders)

    return SlotAssignmentResult(
        assignments=assignments,
        unassigned=unassigned,
        weights=norm_weights,
        scenario_config=resolved_cfg,
        total_slots=len(slot_matrix.slots),
        feasible_edges=feasible_edges,
        solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        priority_mode="balanced",
        perishable_skip_penalty=0.0,
    )


def summarize_with_t_ci(values: list[float], confidence: float = 0.95) -> dict[str, float]:
    """Compute mean, sample std, and two-sided Student's t confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci_half_width": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean = float(np.mean(arr))
    if n == 1:
        return {
            "mean": round(mean, 4),
            "std": 0.0,
            "ci_half_width": 0.0,
            "ci_low": round(mean, 4),
            "ci_high": round(mean, 4),
        }
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        half = 0.0
    else:
        t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
        half = t_crit * std / float(np.sqrt(n))
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci_half_width": round(half, 4),
        "ci_low": round(mean - half, 4),
        "ci_high": round(mean + half, 4),
    }


def compute_live_baseline_comparison(
    orders_df: pd.DataFrame,
    volunteers_df: pd.DataFrame,
    cfg: ScenarioConfig,
    weights: Mapping[str, float],
    proposed_result: SlotAssignmentResult | None = None,
    random_runs: int = 30,
    priority_mode: PriorityMode = "strict",
) -> dict[str, Any]:
    """Evaluate all 7 live policies on a single scenario (averaging 30 seeded runs for random)."""
    scen_orders, scen_vols = (
        (orders_df, volunteers_df)
        if {"ready_time", "spoil_deadline", "shelf_life_min", "simulated"} <= set(orders_df.columns)
        else build_scenario(orders_df, volunteers_df, cfg)
    )
    per_policy: dict[str, dict[str, Any]] = {}
    for policy in ALL_POLICIES:
        if policy == "random":
            runs = [
                compute_evaluation_kpis(
                    run_baseline_policy(
                        "random",
                        scen_vols,
                        scen_orders,
                        cfg=cfg,
                        weights=weights,
                        random_seed=cfg.seed + offset,
                    ),
                    scen_orders,
                    scen_vols,
                    cfg=cfg,
                ).to_dict()
                for offset in range(random_runs)
            ]
            averaged = {
                k: round(float(np.mean([r[k] for r in runs])), 4)
                for k in runs[0]
            }
            averaged["perishable_spoiled_count"] = round(averaged["perishable_spoiled_count"], 2)
            per_policy[policy] = averaged
        elif policy == "slot_lsa" and proposed_result is not None:
            per_policy[policy] = compute_evaluation_kpis(
                proposed_result, scen_orders, scen_vols, cfg=cfg
            ).to_dict()
        else:
            res = run_baseline_policy(
                policy,
                scen_vols,
                scen_orders,
                cfg=cfg,
                weights=weights,
                priority_mode=priority_mode,
            )
            per_policy[policy] = compute_evaluation_kpis(
                res, scen_orders, scen_vols, cfg=cfg
            ).to_dict()

    return {
        "scenario_id": cfg.scenario_id,
        "simulated": cfg.simulated,
        "policies": per_policy,
    }


def _proportional_urgency_weights(urgency_weight: float) -> dict[str, float]:
    return proportional_urgency_weights(urgency_weight, anchor_weights=UNTUNED_WEIGHTS)


def select_tuned_urgency_candidate(candidates_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Select optimal urgency candidate strictly from aggregated tuning-seed metrics.

    Fixed Step 7 selection rule for the retained balanced/soft mode:
    1. Find lowest mean ``perishable_spoiled_count``.
    2. Filter to candidates within 0.5 spoiled orders of that minimum.
    3. Among those, pick lowest ``mean_volunteer_km``.
    """
    if not candidates_rows:
        raise ValueError("Cannot select tuned candidate from empty tuning table")
    min_spoiled = min(float(r["mean_perishable_spoiled_count"]) for r in candidates_rows)
    near_optimal = [
        r
        for r in candidates_rows
        if float(r["mean_perishable_spoiled_count"]) <= min_spoiled + 0.5 + 1e-12
    ]
    return min(
        near_optimal,
        key=lambda r: (
            float(r["mean_volunteer_km"]),
            float(r["mean_perishable_spoiled_count"]),
            float(r["urgency_weight"]),
        ),
    )


def run_urgency_tuning(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int] | None = None,
    candidates: tuple[float, ...] = TUNING_URGENCY_CANDIDATES,
) -> dict[str, Any]:
    """Retained Step 7 balanced-mode urgency tuning strictly on TUNING_SEEDS (100..129)."""
    resolved_seeds = list(seeds) if seeds is not None else list(TUNING_SEEDS)
    if set(resolved_seeds) & set(TEST_SEEDS):
        raise ValueError("Tuning seeds must never overlap TEST_SEEDS")

    scen_pairs = [
        build_scenario(base_orders, base_vols, ScenarioConfig(mode="simulated", seed=s))
        for s in resolved_seeds
    ]
    rows: list[dict[str, Any]] = []
    for urg in candidates:
        weights = _proportional_urgency_weights(urg)
        spoiled_vals: list[float] = []
        saved_pct_vals: list[float] = []
        km_vals: list[float] = []
        fresh_vals: list[float] = []
        for idx, seed in enumerate(resolved_seeds):
            cfg = ScenarioConfig(mode="simulated", seed=seed)
            scen_o, scen_v = scen_pairs[idx]
            res = solve_slot_assignment(
                scen_v,
                scen_o,
                weights=weights,
                scenario_cfg=cfg,
                priority_mode="balanced",
            )
            kpis = compute_evaluation_kpis(res, scen_o, scen_v, cfg=cfg)
            spoiled_vals.append(float(kpis.perishable_spoiled_count))
            saved_pct_vals.append(float(kpis.perishable_served_pct))
            km_vals.append(float(kpis.mean_volunteer_km))
            fresh_vals.append(float(kpis.mean_freshness_at_pickup))

        sp_ci = summarize_with_t_ci(spoiled_vals)
        sv_ci = summarize_with_t_ci(saved_pct_vals)
        km_ci = summarize_with_t_ci(km_vals)
        fr_ci = summarize_with_t_ci(fresh_vals)
        rows.append(
            {
                "urgency_weight": float(urg),
                "weights": {k: round(v, 4) for k, v in weights.items()},
                "mean_perishable_spoiled_count": sp_ci["mean"],
                "spoiled_ci_half_width": sp_ci["ci_half_width"],
                "mean_perishable_served_pct": sv_ci["mean"],
                "saved_pct_ci_half_width": sv_ci["ci_half_width"],
                "mean_volunteer_km": km_ci["mean"],
                "km_ci_half_width": km_ci["ci_half_width"],
                "mean_freshness_at_pickup": fr_ci["mean"],
                "freshness_ci_half_width": fr_ci["ci_half_width"],
                "selected": False,
            }
        )

    chosen = select_tuned_urgency_candidate(rows)
    for row in rows:
        row["selected"] = row["urgency_weight"] == chosen["urgency_weight"]

    return {
        "tuning_seeds": resolved_seeds,
        "num_seeds": len(resolved_seeds),
        "simulated": True,
        "selection_rule": "lowest mean_volunteer_km within 0.5 spoiled of minimum mean_perishable_spoiled_count",
        "chosen_urgency_weight": chosen["urgency_weight"],
        "chosen_weights": chosen["weights"],
        "candidates": rows,
    }


def eval_benchmark_method(
    method: str,
    scen_vols: pd.DataFrame,
    scen_orders: pd.DataFrame,
    cfg: ScenarioConfig,
    upper_bound: int | None = None,
) -> dict[str, Any]:
    """Evaluate any benchmark policy or reference solver on a single built scenario."""
    total_perish = int(scen_orders["perishable"].sum())
    ub = (
        upper_bound
        if upper_bound is not None
        else compute_perishable_upper_bound(scen_vols, scen_orders, scenario_cfg=cfg)
    )

    if method == "perishable_upper_bound":
        saved_pct = round(100.0 * ub / total_perish, 2) if total_perish > 0 else 0.0
        return {
            "perishable_served_pct": saved_pct,
            "perishable_spoiled_count": float(total_perish - ub),
            "perishables_served": ub,
            "perishable_pct_of_bound": 100.0 if ub > 0 else 0.0,
        }

    if method == "slot_lsa_strict":
        res = solve_slot_assignment(
            scen_vols,
            scen_orders,
            weights=STRICT_DEFAULT_WEIGHTS,
            scenario_cfg=cfg,
            priority_mode="strict",
        )
    elif method == "slot_lsa_strict_balanced":
        res = solve_slot_lsa_strict_balanced(scen_vols, scen_orders, scenario_cfg=cfg)
    elif method == "slot_lsa_soft":
        res = solve_slot_assignment(
            scen_vols,
            scen_orders,
            weights=SOFT_TUNED_WEIGHTS,
            scenario_cfg=cfg,
            priority_mode="balanced",
        )
    elif method == "slot_lsa_untuned":
        res = solve_slot_assignment(
            scen_vols,
            scen_orders,
            weights=UNTUNED_WEIGHTS,
            scenario_cfg=cfg,
            priority_mode="balanced",
        )
    elif method == "pure_distance_optimum":
        res = solve_pure_distance_optimum(scen_vols, scen_orders, scenario_cfg=cfg)
    elif method == "random":
        res = run_baseline_policy(
            "random",
            scen_vols,
            scen_orders,
            cfg=cfg,
            weights=STRICT_DEFAULT_WEIGHTS,
            random_seed=cfg.seed + 1000,
        )
    else:
        res = run_baseline_policy(
            method,  # type: ignore[arg-type]
            scen_vols,
            scen_orders,
            cfg=cfg,
            weights=STRICT_DEFAULT_WEIGHTS,
        )

    kpis = compute_evaluation_kpis(res, scen_orders, scen_vols, cfg=cfg).to_dict()
    perish_served = total_perish - int(kpis["perishable_spoiled_count"])
    kpis["perishables_served"] = perish_served
    kpis["perishable_pct_of_bound"] = (
        round(100.0 * perish_served / ub, 2) if ub > 0 else 0.0
    )
    kpis["solve_time_ms"] = res.solve_time_ms
    return kpis


def _collect_method_runs_over_seeds(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int],
    methods: tuple[str, ...] = BENCHMARK_METHODS,
    slot_minutes: int = 30,
    shelf_life_choices: tuple[int, ...] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], list[int], int]:
    """Run all requested benchmark methods across seeds with fixed weights & mode."""
    per_method: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
    upper_bounds: list[int] = []
    avail_slots_ref = 0

    for seed in seeds:
        cfg_kwargs: dict[str, Any] = {
            "mode": "simulated",
            "seed": seed,
            "slot_minutes": slot_minutes,
        }
        if shelf_life_choices is not None:
            cfg_kwargs["shelf_life_choices"] = shelf_life_choices
        cfg = ScenarioConfig(**cfg_kwargs)
        scen_o, scen_v = build_scenario(base_orders, base_vols, cfg)
        ub = compute_perishable_upper_bound(scen_v, scen_o, scenario_cfg=cfg)
        upper_bounds.append(ub)

        for method in methods:
            kpis = eval_benchmark_method(method, scen_v, scen_o, cfg, upper_bound=ub)
            if "available_slots" in kpis:
                avail_slots_ref = int(kpis["available_slots"])
            per_method[method].append(kpis)

    return per_method, upper_bounds, avail_slots_ref


def _summarize_method_runs(
    per_method_runs: dict[str, list[dict[str, Any]]],
    methods: tuple[str, ...],
    metric_keys: tuple[str, ...],
) -> dict[str, dict[str, dict[str, float]]]:
    """Summarize each method's numeric KPIs using two-sided 95% Student's t CIs."""
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for method in methods:
        runs = per_method_runs[method]
        method_stats: dict[str, dict[str, float]] = {}
        for kpi in metric_keys:
            if not runs or kpi not in runs[0]:
                continue
            vals = [float(r[kpi]) for r in runs]
            if any(np.isnan(v) for v in vals):
                continue
            method_stats[kpi] = summarize_with_t_ci(vals)
        summary[method] = method_stats
    return summary


def compute_win_counts_and_gaps(
    per_method_runs: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute per-seed win/tie/loss counts, Wilcoxon exact tests, price of priority, and heuristic gap."""
    opponents = ("priority_greedy", "edf_basic", "rounds_hungarian", "slot_lsa_soft")
    specs = (
        ("perishable_spoiled_count", False, "Spoiled Count"),
        ("mean_volunteer_km", False, "Mean Vol km"),
        ("perishable_served_pct", True, "Perishables Saved %"),
        ("mean_freshness_at_pickup", True, "Freshness"),
    )

    win_rows: list[dict[str, Any]] = []
    wilcoxon_rows: list[dict[str, Any]] = []

    strict_runs = per_method_runs["slot_lsa_strict"]
    for opp in opponents:
        opp_runs = per_method_runs[opp]
        for kpi_key, higher_better, label in specs:
            wins = 0
            ties = 0
            losses = 0
            diffs: list[float] = []
            for r_strict, r_opp in zip(strict_runs, opp_runs, strict=True):
                diff = float(r_strict[kpi_key]) - float(r_opp[kpi_key])
                diffs.append(diff)
                if abs(diff) <= 1e-9:
                    ties += 1
                elif (higher_better and diff > 0.0) or (not higher_better and diff < 0.0):
                    wins += 1
                else:
                    losses += 1

            ci = summarize_with_t_ci(diffs)
            win_rows.append(
                {
                    "opponent": opp,
                    "metric": label,
                    "kpi_key": kpi_key,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "num_seeds": len(diffs),
                    "mean_diff": ci["mean"],
                    "ci_half_width": ci["ci_half_width"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                }
            )

            arr = np.asarray(diffs, dtype=np.float64)
            non_zero = arr[np.abs(arr) > 1e-12]
            if non_zero.size == 0:
                w_stat, p_val, rank_biserial = 0.0, 1.0, 0.0
            else:
                res = stats.wilcoxon(non_zero, alternative="two-sided", method="exact")
                w_stat = float(res.statistic)
                p_val = float(res.pvalue)
                ranks = stats.rankdata(np.abs(non_zero))
                w_plus = float(np.sum(ranks[non_zero > 0]))
                w_minus = float(np.sum(ranks[non_zero < 0]))
                total_w = w_plus + w_minus
                rank_biserial = (w_plus - w_minus) / total_w if total_w > 0 else 0.0

            wilcoxon_rows.append(
                {
                    "comparison": f"slot_lsa_strict - {opp}",
                    "kpi": kpi_key,
                    "mean_diff": ci["mean"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "ci_half_width": ci["ci_half_width"],
                    "wilcoxon_statistic": round(w_stat, 4),
                    "p_value": float(f"{p_val:.6e}"),
                    "rank_biserial_r": round(rank_biserial, 4),
                }
            )

    pure_runs = per_method_runs["pure_distance_optimum"]
    pg_runs = per_method_runs["priority_greedy"]

    pop_abs = [
        float(s["mean_volunteer_km"]) - float(p["mean_volunteer_km"])
        for s, p in zip(strict_runs, pure_runs, strict=True)
    ]
    pop_pct = [
        100.0 * (float(s["mean_volunteer_km"]) - float(p["mean_volunteer_km"])) / float(p["mean_volunteer_km"])
        for s, p in zip(strict_runs, pure_runs, strict=True)
        if float(p["mean_volunteer_km"]) > 0.0
    ]
    pop_total_abs = [
        float(s["total_km"]) - float(p["total_km"])
        for s, p in zip(strict_runs, pure_runs, strict=True)
    ]

    gap_abs = [
        float(pg["mean_volunteer_km"]) - float(s["mean_volunteer_km"])
        for s, pg in zip(strict_runs, pg_runs, strict=True)
    ]
    gap_pct = [
        100.0 * (float(pg["mean_volunteer_km"]) - float(s["mean_volunteer_km"])) / float(pg["mean_volunteer_km"])
        for s, pg in zip(strict_runs, pg_runs, strict=True)
        if float(pg["mean_volunteer_km"]) > 0.0
    ]
    gap_total_abs = [
        float(pg["total_km"]) - float(s["total_km"])
        for s, pg in zip(strict_runs, pg_runs, strict=True)
    ]

    return {
        "win_counts": win_rows,
        "wilcoxon": wilcoxon_rows,
        "price_of_priority": {
            "definition": "km(slot_lsa_strict) - km(pure_distance_optimum)",
            "mean_volunteer_km": summarize_with_t_ci(pop_abs),
            "pct_above_floor": summarize_with_t_ci(pop_pct),
            "total_km": summarize_with_t_ci(pop_total_abs),
        },
        "heuristic_gap": {
            "definition": "km(priority_greedy) - km(slot_lsa_strict)",
            "mean_volunteer_km": summarize_with_t_ci(gap_abs),
            "pct_reduction_vs_priority_greedy": summarize_with_t_ci(gap_pct),
            "total_km": summarize_with_t_ci(gap_total_abs),
        },
    }


def run_baseline_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Compare all 12 benchmark policies and references over TEST_SEEDS (mean and 95% t-CI)."""
    resolved_seeds = list(seeds) if seeds is not None else list(TEST_SEEDS)
    metric_keys = (*KPI_KEYS, "perishables_served", "perishable_pct_of_bound", "solve_time_ms")
    per_method_runs, upper_bounds, _ = _collect_method_runs_over_seeds(
        base_orders, base_vols, resolved_seeds, methods=BENCHMARK_METHODS
    )
    summary = _summarize_method_runs(per_method_runs, BENCHMARK_METHODS, metric_keys)
    comparisons = compute_win_counts_and_gaps(per_method_runs)

    return {
        "num_seeds": len(resolved_seeds),
        "seeds": resolved_seeds,
        "simulated": True,
        "methods": summary,
        "comparisons": comparisons,
        "upper_bounds": upper_bounds,
    }


def run_urgency_sweep_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """30-test-seed balanced-mode urgency sweep + strict default reference point."""
    resolved_seeds = list(seeds) if seeds is not None else list(TEST_SEEDS)
    urg_grid = sorted({round(0.1 * i, 2) for i in range(11)} | {0.25, 0.35, 0.45})
    scen_pairs = [
        build_scenario(base_orders, base_vols, ScenarioConfig(mode="simulated", seed=s))
        for s in resolved_seeds
    ]

    strict_sp: list[float] = []
    strict_km: list[float] = []
    strict_sv: list[float] = []
    strict_fr: list[float] = []
    for idx, seed in enumerate(resolved_seeds):
        cfg = ScenarioConfig(mode="simulated", seed=seed)
        so, sv = scen_pairs[idx]
        s_res = solve_slot_assignment(
            sv, so, weights=STRICT_DEFAULT_WEIGHTS, scenario_cfg=cfg, priority_mode="strict"
        )
        s_kpi = compute_evaluation_kpis(s_res, so, sv, cfg=cfg)
        strict_sp.append(float(s_kpi.perishable_spoiled_count))
        strict_km.append(float(s_kpi.mean_volunteer_km))
        strict_sv.append(float(s_kpi.perishable_served_pct))
        strict_fr.append(float(s_kpi.mean_freshness_at_pickup))

    points: list[dict[str, Any]] = []
    for urg in urg_grid:
        weights = _proportional_urgency_weights(urg)
        sp_vals: list[float] = []
        sv_vals: list[float] = []
        srv_vals: list[float] = []
        km_vals: list[float] = []
        tot_vals: list[float] = []
        fr_vals: list[float] = []
        cap_vals: list[float] = []
        for idx, seed in enumerate(resolved_seeds):
            cfg = ScenarioConfig(mode="simulated", seed=seed)
            so, sv = scen_pairs[idx]
            res = solve_slot_assignment(
                sv, so, weights=weights, scenario_cfg=cfg, priority_mode="balanced"
            )
            kpis = compute_evaluation_kpis(res, so, sv, cfg=cfg)
            sp_vals.append(float(kpis.perishable_spoiled_count))
            sv_vals.append(float(kpis.perishable_served_pct))
            srv_vals.append(float(kpis.served_pct))
            km_vals.append(float(kpis.mean_volunteer_km))
            tot_vals.append(float(kpis.total_km))
            fr_vals.append(float(kpis.mean_freshness_at_pickup))
            cap_vals.append(float(kpis.mean_capacity_utilisation))

        sp_ci = summarize_with_t_ci(sp_vals)
        sv_ci = summarize_with_t_ci(sv_vals)
        srv_ci = summarize_with_t_ci(srv_vals)
        km_ci = summarize_with_t_ci(km_vals)
        tot_ci = summarize_with_t_ci(tot_vals)
        fr_ci = summarize_with_t_ci(fr_vals)
        cap_ci = summarize_with_t_ci(cap_vals)
        points.append(
            {
                "urgency_weight": urg,
                "weights": {k: round(v, 4) for k, v in weights.items()},
                "perishable_spoiled_count": sp_ci["mean"],
                "perishable_spoiled_ci": sp_ci,
                "perishable_served_pct": sv_ci["mean"],
                "perishable_served_pct_ci": sv_ci,
                "served_pct": srv_ci["mean"],
                "served_pct_ci": srv_ci,
                "mean_volunteer_km": km_ci["mean"],
                "mean_volunteer_km_ci": km_ci,
                "total_km": tot_ci["mean"],
                "mean_freshness_at_pickup": fr_ci["mean"],
                "mean_capacity_utilisation": cap_ci["mean"],
            }
        )

    return {
        "num_seeds": len(resolved_seeds),
        "seeds": resolved_seeds,
        "simulated": True,
        "strict_reference": {
            "method": "slot_lsa_strict",
            "perishable_spoiled_count": summarize_with_t_ci(strict_sp),
            "mean_volunteer_km": summarize_with_t_ci(strict_km),
            "perishable_served_pct": summarize_with_t_ci(strict_sv),
            "mean_freshness_at_pickup": summarize_with_t_ci(strict_fr),
        },
        "points": points,
    }


def run_supply_sensitivity_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int] | None = None,
    slot_lengths: tuple[int, ...] = (15, 20, 30, 45, 60),
) -> dict[str, Any]:
    """30-test-seed slot-duration sensitivity {15, 20, 30, 45, 60} for all 12 methods."""
    resolved_seeds = list(seeds) if seeds is not None else list(TEST_SEEDS)
    supply_kpis = (*KPI_KEYS, "perishables_served", "perishable_pct_of_bound")

    rows: list[dict[str, Any]] = []
    for slot_min in slot_lengths:
        per_m, _, avail_slots = _collect_method_runs_over_seeds(
            base_orders, base_vols, resolved_seeds, methods=BENCHMARK_METHODS, slot_minutes=slot_min
        )
        summary = _summarize_method_runs(per_m, BENCHMARK_METHODS, supply_kpis)
        cfg0 = ScenarioConfig(mode="simulated", seed=resolved_seeds[0], slot_minutes=slot_min)
        n_slots = len(build_slot_grid(cfg0.day_start, cfg0.day_end, slot_min))
        rows.append(
            {
                "slot_minutes": slot_min,
                "total_slots": n_slots,
                "available_slots": avail_slots,
                "methods": summary,
            }
        )

    return {
        "num_seeds": len(resolved_seeds),
        "seeds": resolved_seeds,
        "simulated": True,
        "slot_lengths": list(slot_lengths),
        "results": rows,
    }


def run_shelf_life_sensitivity_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int] | None = None,
    multipliers: tuple[float, ...] = (0.5, 1.0, 1.5),
) -> dict[str, Any]:
    """30-test-seed shelf-life sensitivity (x0.5, x1.0, x1.5) for all 12 methods."""
    resolved_seeds = list(seeds) if seeds is not None else list(TEST_SEEDS)
    base_choices = (90, 120, 180, 240)
    shelf_kpis = (*KPI_KEYS, "perishables_served", "perishable_pct_of_bound")

    rows: list[dict[str, Any]] = []
    for mult in multipliers:
        scaled = tuple(int(round(c * mult)) for c in base_choices)
        per_m, _, _ = _collect_method_runs_over_seeds(
            base_orders,
            base_vols,
            resolved_seeds,
            methods=BENCHMARK_METHODS,
            shelf_life_choices=scaled,
        )
        summary = _summarize_method_runs(per_m, BENCHMARK_METHODS, shelf_kpis)
        rows.append(
            {
                "multiplier": mult,
                "shelf_life_choices_min": list(scaled),
                "methods": summary,
            }
        )

    return {
        "num_seeds": len(resolved_seeds),
        "seeds": resolved_seeds,
        "simulated": True,
        "results": rows,
    }


def run_ablation_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """30-test-seed component zeroing ablation on retained balanced (soft tuned) weights."""
    resolved_seeds = list(seeds) if seeds is not None else list(TEST_SEEDS)
    variants: list[tuple[str, dict[str, float]]] = [
        ("full_default", normalize_weights(SOFT_TUNED_WEIGHTS)),
        ("no_distance", normalize_weights({**SOFT_TUNED_WEIGHTS, "distance": 0.0})),
        ("no_freshness", normalize_weights({**SOFT_TUNED_WEIGHTS, "freshness": 0.0})),
        ("no_capacity", normalize_weights({**SOFT_TUNED_WEIGHTS, "capacity": 0.0})),
        ("no_urgency", normalize_weights({**SOFT_TUNED_WEIGHTS, "urgency": 0.0})),
    ]
    scen_pairs = [
        build_scenario(base_orders, base_vols, ScenarioConfig(mode="simulated", seed=s))
        for s in resolved_seeds
    ]

    runs: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in variants}
    for name, w in variants:
        for idx, seed in enumerate(resolved_seeds):
            cfg = ScenarioConfig(mode="simulated", seed=seed)
            so, sv = scen_pairs[idx]
            res = solve_slot_assignment(
                sv, so, weights=w, scenario_cfg=cfg, priority_mode="balanced"
            )
            runs[name].append(compute_evaluation_kpis(res, so, sv, cfg=cfg).to_dict())

    entries: list[dict[str, Any]] = []
    base_runs = runs["full_default"]
    for name, w in variants:
        kpis_ci = {
            k: summarize_with_t_ci([float(r[k]) for r in runs[name]])
            for k in KPI_KEYS
        }
        delta_ci = {
            k: summarize_with_t_ci(
                [float(r[k]) - float(b[k]) for r, b in zip(runs[name], base_runs, strict=True)]
            )
            for k in KPI_KEYS
        }
        entries.append(
            {
                "variant": name,
                "weights": {k: round(v, 4) for k, v in w.items()},
                "kpis": kpis_ci,
                "delta_vs_default": delta_ci,
            }
        )

    return {
        "num_seeds": len(resolved_seeds),
        "seeds": resolved_seeds,
        "simulated": True,
        "mode": "balanced",
        "variants": entries,
    }


def run_secondary_criteria_sensitivity_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int] | None = None,
    weights_grid: tuple[float, ...] = SECONDARY_SENSITIVITY_WEIGHTS,
) -> dict[str, Any]:
    """Part E: Descriptive strict-mode sensitivity on TEST_SEEDS for freshness & capacity criteria."""
    resolved_seeds = list(seeds) if seeds is not None else list(TEST_SEEDS)
    scen_pairs = [
        build_scenario(base_orders, base_vols, ScenarioConfig(mode="simulated", seed=s))
        for s in resolved_seeds
    ]

    criteria_sweeps: dict[str, list[dict[str, Any]]] = {}
    for criterion in ("freshness", "capacity"):
        criterion_runs: list[list[dict[str, Any]]] = []
        for w_val in weights_grid:
            w = {"distance": max(0.0, 1.0 - w_val), "freshness": 0.0, "capacity": 0.0, "urgency": 0.0}
            w[criterion] = w_val
            norm_w = normalize_weights(w)
            per_seed: list[dict[str, Any]] = []
            for idx, seed in enumerate(resolved_seeds):
                cfg = ScenarioConfig(mode="simulated", seed=seed)
                so, sv = scen_pairs[idx]
                res = solve_slot_assignment(
                    sv, so, weights=norm_w, scenario_cfg=cfg, priority_mode="strict"
                )
                per_seed.append(compute_evaluation_kpis(res, so, sv, cfg=cfg).to_dict())
            criterion_runs.append(per_seed)

        base_runs = criterion_runs[0]
        rows: list[dict[str, Any]] = []
        benefit_key = (
            "mean_freshness_at_pickup"
            if criterion == "freshness"
            else "mean_capacity_utilisation"
        )
        for idx_w, w_val in enumerate(weights_grid):
            w = {"distance": max(0.0, 1.0 - w_val), "freshness": 0.0, "capacity": 0.0, "urgency": 0.0}
            w[criterion] = w_val
            norm_w = normalize_weights(w)
            cur_runs = criterion_runs[idx_w]

            km_ci = summarize_with_t_ci([float(r["mean_volunteer_km"]) for r in cur_runs])
            tkm_ci = summarize_with_t_ci([float(r["total_km"]) for r in cur_runs])
            sp_ci = summarize_with_t_ci([float(r["perishable_spoiled_count"]) for r in cur_runs])
            fr_ci = summarize_with_t_ci([float(r["mean_freshness_at_pickup"]) for r in cur_runs])
            cap_ci = summarize_with_t_ci([float(r["mean_capacity_utilisation"]) for r in cur_runs])
            d_km_ci = summarize_with_t_ci(
                [
                    float(r["mean_volunteer_km"]) - float(b["mean_volunteer_km"])
                    for r, b in zip(cur_runs, base_runs, strict=True)
                ]
            )
            d_tkm_ci = summarize_with_t_ci(
                [
                    float(r["total_km"]) - float(b["total_km"])
                    for r, b in zip(cur_runs, base_runs, strict=True)
                ]
            )
            d_ben_ci = summarize_with_t_ci(
                [
                    float(r[benefit_key]) - float(b[benefit_key])
                    for r, b in zip(cur_runs, base_runs, strict=True)
                ]
            )
            rows.append(
                {
                    "criterion": criterion,
                    "weight": w_val,
                    "distance_weight": round(norm_w["distance"], 4),
                    "weights": {k: round(v, 4) for k, v in norm_w.items()},
                    "mean_volunteer_km": km_ci,
                    "total_km": tkm_ci,
                    "perishable_spoiled_count": sp_ci,
                    "mean_freshness_at_pickup": fr_ci,
                    "mean_capacity_utilisation": cap_ci,
                    "delta_mean_km": d_km_ci,
                    "delta_total_km": d_tkm_ci,
                    "delta_benefit": d_ben_ci,
                }
            )
        criteria_sweeps[criterion] = rows

    return {
        "num_seeds": len(resolved_seeds),
        "seeds": resolved_seeds,
        "simulated": True,
        "weights_grid": list(weights_grid),
        "freshness": criteria_sweeps["freshness"],
        "capacity": criteria_sweeps["capacity"],
    }


def run_idle_slots_analysis(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Document slot-by-slot supply vs demand and idle slots across TEST_SEEDS under strict default."""
    resolved_seeds = list(seeds) if seeds is not None else list(TEST_SEEDS)
    cfg0 = ScenarioConfig(mode="simulated", seed=resolved_seeds[0])
    slots = build_slot_grid(cfg0.day_start, cfg0.day_end, cfg0.slot_minutes)
    per_slot: dict[int, dict[str, list[float]]] = {
        idx: {
            "avail": [],
            "newly_ready": [],
            "cum_ready": [],
            "used": [],
            "idle": [],
        }
        for idx in range(len(slots))
    }

    for seed in resolved_seeds:
        cfg = ScenarioConfig(mode="simulated", seed=seed)
        so, sv = build_scenario(base_orders, base_vols, cfg)
        res = solve_slot_assignment(
            sv, so, weights=STRICT_DEFAULT_WEIGHTS, scenario_cfg=cfg, priority_mode="strict"
        )
        used_counts = Counter(a.slot_index for a in res.assignments)
        ready_mins = [time_to_minutes(t) for t in so["ready_time"]]

        prev_s_min = -1
        for s_idx, (s_start, s_end) in enumerate(slots):
            s_min = time_to_minutes(s_start)
            avail = sum(
                1 for ivs in sv["availability"] if is_volunteer_available_for_slot(ivs, s_start, s_end)
            )
            newly_ready = sum(1 for rm in ready_mins if prev_s_min < rm <= s_min)
            cum_ready = sum(1 for rm in ready_mins if rm <= s_min)
            used = used_counts.get(s_idx, 0)
            per_slot[s_idx]["avail"].append(float(avail))
            per_slot[s_idx]["newly_ready"].append(float(newly_ready))
            per_slot[s_idx]["cum_ready"].append(float(cum_ready))
            per_slot[s_idx]["used"].append(float(used))
            per_slot[s_idx]["idle"].append(float(avail - used))
            prev_s_min = s_min

    rows: list[dict[str, Any]] = []
    for s_idx, (s_start, s_end) in enumerate(slots):
        av = int(round(per_slot[s_idx]["avail"][0]))
        nr_ci = summarize_with_t_ci(per_slot[s_idx]["newly_ready"])
        cr_ci = summarize_with_t_ci(per_slot[s_idx]["cum_ready"])
        us_ci = summarize_with_t_ci(per_slot[s_idx]["used"])
        id_ci = summarize_with_t_ci(per_slot[s_idx]["idle"])
        rows.append(
            {
                "slot_index": s_idx,
                "slot_label": f"{s_start.strftime('%H:%M')}-{s_end.strftime('%H:%M')}",
                "available_volunteers": av,
                "newly_ready_mean": nr_ci["mean"],
                "cum_ready_mean": cr_ci["mean"],
                "used_slots_mean": us_ci["mean"],
                "idle_slots_mean": id_ci["mean"],
            }
        )
    return rows


def run_evaluation_suite(
    base_orders: pd.DataFrame | None = None,
    base_vols: pd.DataFrame | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Single canonical evaluation entry point shared by evaluation.json and generate_results.py."""
    if base_orders is None or base_vols is None:
        base_orders, base_vols = load_clean_data()
    resolved_seeds = seeds if seeds is not None else list(TEST_SEEDS)

    t0 = time.perf_counter()
    baselines = run_baseline_experiment(base_orders, base_vols, resolved_seeds)
    sweep = run_urgency_sweep_experiment(base_orders, base_vols, resolved_seeds)
    supply = run_supply_sensitivity_experiment(base_orders, base_vols, resolved_seeds)
    shelf_life = run_shelf_life_sensitivity_experiment(base_orders, base_vols, resolved_seeds)
    ablation = run_ablation_experiment(base_orders, base_vols, resolved_seeds)
    secondary_sensitivity = run_secondary_criteria_sensitivity_experiment(
        base_orders, base_vols, resolved_seeds
    )
    idle_slots = run_idle_slots_analysis(base_orders, base_vols, resolved_seeds)
    tuning = run_urgency_tuning(base_orders, base_vols)

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "simulated": True,
        "num_seeds": len(resolved_seeds),
        "seeds": resolved_seeds,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "baselines": baselines,
        "sweep": sweep,
        "supply": supply,
        "shelf_life": shelf_life,
        "ablation": ablation,
        "secondary_sensitivity": secondary_sensitivity,
        "idle_slots": idle_slots,
        "tuning": tuning,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run ServeBeforeSpoil 30-test-seed evaluation suite and write evaluation.json."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=CLEAN_DATA_DIR / "evaluation.json",
        help="Output JSON path (default: backend/data/clean/evaluation.json).",
    )
    args = parser.parse_args(argv)

    report = run_evaluation_suite()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote evaluation suite ({report['num_seeds']} test seeds) "
        f"to {args.out} in {report['runtime_seconds']:.2f}s"
    )


if __name__ == "__main__":
    main()

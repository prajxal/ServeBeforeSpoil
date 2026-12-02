"""Non-vacuous dispatch KPIs, slot-feasible baselines, and reproducible evaluation experiments."""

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
    UNTUNED_WEIGHTS,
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

TUNING_URGENCY_CANDIDATES: tuple[float, ...] = tuple(
    round(0.20 + 0.05 * i, 2) for i in range(9)
)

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
    "load_gini",
)


@dataclass(frozen=True)
class EvaluationKPIs:
    """Non-vacuous operational and equity KPIs computed from any SlotAssignmentResult."""

    served_pct: float
    perishable_served_pct: float
    perishable_spoiled_count: int
    mean_freshness_at_pickup: float
    mean_wait_min_perishable: float
    mean_wait_min_non_perishable: float
    mean_volunteer_km: float
    total_km: float
    slot_utilisation: float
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
    """Compute all non-vacuous operational, spoilage, distance, and fairness KPIs."""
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
    mean_wait_min_perishable = (
        round(sum(p_waits) / len(p_waits), 2) if p_waits else 0.0
    )
    mean_wait_min_non_perishable = (
        round(sum(np_waits) / len(np_waits), 2) if np_waits else 0.0
    )

    total_km = round(sum(a.distance_km for a in result.assignments), 2)
    mean_volunteer_km = (
        round(total_km / total_vols, 4) if total_vols > 0 else 0.0
    )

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


def solve_lexi_reference(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    scenario_cfg: ScenarioConfig | None = None,
) -> SlotAssignmentResult:
    """Experiment-only lexicographic reference maximizing perishables saved first, then score."""
    penalty = float(max(1000, len(orders_df) + 100))
    return solve_slot_assignment(
        volunteers_df,
        orders_df,
        weights=weights,
        scenario_cfg=scenario_cfg,
        perishable_skip_penalty=penalty,
    )


def run_baseline_policy(
    policy: PolicyName,
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    cfg: ScenarioConfig | None = None,
    weights: Mapping[str, float] | None = None,
    random_seed: int | None = None,
) -> SlotAssignmentResult:
    """Run one dispatch policy (proposed or baseline) under identical slot & feasibility rules."""
    resolved_cfg = cfg if cfg is not None else ScenarioConfig()
    if not {"ready_time", "spoil_deadline", "shelf_life_min", "simulated"} <= set(
        orders_df.columns
    ):
        orders_df, volunteers_df = build_scenario(orders_df, volunteers_df, resolved_cfg)

    if policy == "slot_lsa":
        return solve_slot_assignment(
            volunteers_df, orders_df, weights=weights, scenario_cfg=resolved_cfg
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
            # Myopic slot-by-slot linear_sum_assignment without lookahead across future slots.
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
            # Phase 1: Perishables ordered by spoil_deadline (ties by distance) take nearest eligible volunteer.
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
            # Phase 2: Remaining eligible volunteers filled by non-perishables via global nearest-pair greedy.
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

        # Order-priority time-stepped heuristics: fifo, edf_basic (ties by ready_time, request_id), random.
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
) -> dict[str, Any]:
    """Evaluate all 6 policies on a single scenario (averaging 30 seeded runs for random)."""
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
            res = run_baseline_policy(policy, scen_vols, scen_orders, cfg=cfg, weights=weights)
            per_policy[policy] = compute_evaluation_kpis(
                res, scen_orders, scen_vols, cfg=cfg
            ).to_dict()

    return {
        "scenario_id": cfg.scenario_id,
        "simulated": cfg.simulated,
        "policies": per_policy,
    }


def _proportional_urgency_weights(urgency_weight: float) -> dict[str, float]:
    """Set urgency to urgency_weight and rescale distance/freshness/capacity proportionally."""
    return proportional_urgency_weights(urgency_weight, anchor_weights=UNTUNED_WEIGHTS)


def select_tuned_urgency_candidate(candidates_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Select optimal urgency candidate strictly from aggregated tuning-seed metrics.

    Fixed selection rule:
    1. Find the lowest mean ``perishable_spoiled_count`` among candidates.
    2. Filter to candidates within 0.5 spoiled orders of that minimum.
    3. Among those, choose the candidate with the lowest ``mean_volunteer_km``
       (tie-breaking by lower spoiled count, then lower urgency_weight).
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
    """Sweep urgency weights on TUNING_SEEDS only and apply the fixed selection rule."""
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
            res = solve_slot_assignment(scen_v, scen_o, weights=weights, scenario_cfg=cfg)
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


def run_baseline_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seeds: list[int],
) -> dict[str, Any]:
    """Experiment 1: Compare all 6 policies across 30 scenario seeds (mean and 95% t-CI)."""
    per_policy_runs: dict[PolicyName, list[dict[str, Any]]] = {p: [] for p in ALL_POLICIES}

    for seed in seeds:
        cfg = ScenarioConfig(mode="simulated", seed=seed)
        scen_orders, scen_vols = build_scenario(base_orders, base_vols, cfg)
        for policy in ALL_POLICIES:
            if policy == "random":
                # Average 30 seeded random policy rolls per scenario seed, or single roll per seed;
                # averaging 10 rolls? No, prompt asks mean of 30 runs for random and 30 seeds for CIs:
                # 1 deterministic random seed per scenario seed gives 30 independent runs across 30 seeds.
                res = run_baseline_policy(
                    policy, scen_vols, scen_orders, cfg=cfg, random_seed=seed + 1000
                )
            else:
                res = run_baseline_policy(policy, scen_vols, scen_orders, cfg=cfg)
            kpis = compute_evaluation_kpis(res, scen_orders, scen_vols, cfg=cfg).to_dict()
            per_policy_runs[policy].append(kpis)

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for policy in ALL_POLICIES:
        summary[policy] = {
            kpi: summarize_with_t_ci([float(run[kpi]) for run in per_policy_runs[policy]])
            for kpi in KPI_KEYS
        }

    return {
        "num_seeds": len(seeds),
        "seeds": seeds,
        "simulated": True,
        "methods": summary,
    }


def run_urgency_sweep_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    """Experiment 2: Urgency weight 0.0 -> 1.0 in 0.1 steps (others rescaled proportionally)."""
    cfg = ScenarioConfig(mode="simulated", seed=seed)
    scen_orders, scen_vols = build_scenario(base_orders, base_vols, cfg)

    points: list[dict[str, Any]] = []
    for step in range(11):
        urg = round(step * 0.1, 1)
        weights = _proportional_urgency_weights(urg)
        res = solve_slot_assignment(scen_vols, scen_orders, weights=weights, scenario_cfg=cfg)
        kpis = compute_evaluation_kpis(res, scen_orders, scen_vols, cfg=cfg)
        points.append(
            {
                "urgency_weight": urg,
                "weights": {k: round(v, 4) for k, v in weights.items()},
                "perishable_spoiled_count": kpis.perishable_spoiled_count,
                "perishable_served_pct": kpis.perishable_served_pct,
                "served_pct": kpis.served_pct,
                "mean_volunteer_km": kpis.mean_volunteer_km,
                "total_km": kpis.total_km,
                "mean_freshness_at_pickup": kpis.mean_freshness_at_pickup,
            }
        )

    return {
        "scenario_id": cfg.scenario_id,
        "seed": seed,
        "simulated": True,
        "points": points,
    }


def run_supply_sensitivity_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seed: int = 42,
    slot_lengths: tuple[int, ...] = (15, 20, 30, 45, 60),
) -> dict[str, Any]:
    """Experiment 3: Vary slot_minutes in {15, 20, 30, 45, 60} across all 6 policies."""
    rows: list[dict[str, Any]] = []
    for slot_min in slot_lengths:
        cfg = ScenarioConfig(mode="simulated", seed=seed, slot_minutes=slot_min)
        live = compute_live_baseline_comparison(
            base_orders, base_vols, cfg=cfg, weights=DEFAULT_WEIGHTS, random_runs=30
        )
        rows.append(
            {
                "slot_minutes": slot_min,
                "total_slots": live["policies"]["slot_lsa"]["total_slots"],
                "available_slots": live["policies"]["slot_lsa"]["available_slots"],
                "methods": {
                    policy: {
                        kpi: live["policies"][policy][kpi] for kpi in KPI_KEYS
                    }
                    for policy in ALL_POLICIES
                },
            }
        )

    return {
        "seed": seed,
        "simulated": True,
        "slot_lengths": list(slot_lengths),
        "results": rows,
    }


def run_ablation_experiment(
    base_orders: pd.DataFrame,
    base_vols: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    """Experiment 4: Zero out each of the four scoring weights in turn on slot_lsa."""
    cfg = ScenarioConfig(mode="simulated", seed=seed)
    scen_orders, scen_vols = build_scenario(base_orders, base_vols, cfg)

    variants: list[tuple[str, dict[str, float]]] = [
        ("full_default", dict(DEFAULT_WEIGHTS)),
        ("no_distance", {**DEFAULT_WEIGHTS, "distance": 0.0}),
        ("no_freshness", {**DEFAULT_WEIGHTS, "freshness": 0.0}),
        ("no_capacity", {**DEFAULT_WEIGHTS, "capacity": 0.0}),
        ("no_urgency", {**DEFAULT_WEIGHTS, "urgency": 0.0}),
    ]

    entries: list[dict[str, Any]] = []
    baseline_kpis: EvaluationKPIs | None = None
    for name, raw_weights in variants:
        norm = normalize_weights(raw_weights)
        res = solve_slot_assignment(scen_vols, scen_orders, weights=norm, scenario_cfg=cfg)
        kpis = compute_evaluation_kpis(res, scen_orders, scen_vols, cfg=cfg)
        if baseline_kpis is None:
            baseline_kpis = kpis
        entries.append(
            {
                "variant": name,
                "weights": {k: round(v, 4) for k, v in norm.items()},
                "kpis": {k: getattr(kpis, k) for k in KPI_KEYS},
                "delta_vs_default": {
                    k: round(float(getattr(kpis, k)) - float(getattr(baseline_kpis, k)), 4)
                    for k in KPI_KEYS
                },
            }
        )

    return {
        "scenario_id": cfg.scenario_id,
        "seed": seed,
        "simulated": True,
        "variants": entries,
    }


def run_evaluation_suite(
    base_orders: pd.DataFrame | None = None,
    base_vols: pd.DataFrame | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Run all 4 evaluation experiments and return the complete JSON-serializable report."""
    if base_orders is None or base_vols is None:
        base_orders, base_vols = load_clean_data()
    resolved_seeds = seeds if seeds is not None else list(TEST_SEEDS)

    t0 = time.perf_counter()
    baselines = run_baseline_experiment(base_orders, base_vols, resolved_seeds)
    sweep = run_urgency_sweep_experiment(base_orders, base_vols, seed=42)
    supply = run_supply_sensitivity_experiment(base_orders, base_vols, seed=42)
    ablation = run_ablation_experiment(base_orders, base_vols, seed=42)

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "simulated": True,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "baselines": baselines,
        "sweep": sweep,
        "supply": supply,
        "ablation": ablation,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run ServeBeforeSpoil baseline, sweep, supply, and ablation evaluations."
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
        f"Wrote evaluation suite ({len(report['baselines']['seeds'])} seeds) "
        f"to {args.out} in {report['runtime_seconds']:.2f}s"
    )


if __name__ == "__main__":
    main()

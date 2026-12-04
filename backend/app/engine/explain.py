"""Three-layer deterministic order explanations: feasibility, counterfactual opportunity cost, and contributions."""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from app.engine.assignment import (
    INFEASIBLE_COST,
    SKIP_COST,
    SlotAssignmentRecord,
    SlotAssignmentResult,
    UnassignedReason,
    strict_skip_penalty_for_orders,
)
from app.engine.scenario import (
    ScenarioConfig,
    is_volunteer_available_for_slot,
    time_to_minutes,
)
from app.engine.scoring import (
    SlotScoreMatrix,
    compute_route_distance_km,
    compute_slot_score_matrix,
)

ExplanationStatus = Literal["assigned", "unassigned"]


@dataclass(frozen=True)
class ComponentContributions:
    """Weighted component contributions (weight * component_score) summing to total_score."""

    distance: float
    freshness: float
    capacity: float
    urgency: float

    def to_dict(self) -> dict[str, float]:
        return {
            "distance": self.distance,
            "freshness": self.freshness,
            "capacity": self.capacity,
            "urgency": self.urgency,
        }


@dataclass(frozen=True)
class CounterfactualImpact:
    """Exact global opportunity cost of forcing an alternative (volunteer, slot, order) pair."""

    opportunity_cost_score: float
    delta_total_score: float
    delta_perishables_served: int
    delta_perishables_spoiled: int
    delta_mean_km: float


@dataclass(frozen=True)
class ChosenExplanation:
    """Chosen volunteer details and weighted component contributions."""

    volunteer_id: int
    slot_start: dt.time
    slot_index: int
    wave: int
    minutes_to_deadline: int
    distance_km: float
    total_score: float
    distance_score: float
    freshness_score: float
    capacity_score: float
    urgency_score: float
    contributions: ComponentContributions


@dataclass(frozen=True)
class AlternativeExplanation:
    """Alternative volunteer feasibility, contributions, and counterfactual opportunity cost."""

    rank: int
    volunteer_id: int
    slot_start: dt.time | None
    slot_index: int | None
    feasible: bool
    hard_blockers: list[str]
    total_score: float
    distance_score: float
    freshness_score: float
    capacity_score: float
    urgency_score: float
    contributions: ComponentContributions
    counterfactual: CounterfactualImpact | None


@dataclass(frozen=True)
class DisplacingOrderSummary:
    """Order currently holding a feasible slot that an unassigned order could have used."""

    request_id: int
    volunteer_id: int
    slot_start: dt.time
    slot_index: int
    perishable: bool
    total_score: float
    candidate_score_for_order: float


@dataclass(frozen=True)
class OrderExplanationData:
    """Full three-layer explanation for one order in a solved scenario run."""

    run_id: str
    request_id: int
    status: ExplanationStatus
    reason_code: UnassignedReason | None
    chosen: ChosenExplanation | None
    alternatives: list[AlternativeExplanation]
    displaced_by: list[DisplacingOrderSummary]
    summary: str
    compute_time_ms: float


def _build_contributions(
    weights: dict[str, float],
    distance_score: float,
    freshness_score: float,
    capacity_score: float,
    urgency_score: float,
) -> ComponentContributions:
    return ComponentContributions(
        distance=round(weights["distance"] * distance_score, 6),
        freshness=round(weights["freshness"] * freshness_score, 6),
        capacity=round(weights["capacity"] * capacity_score, 6),
        urgency=round(weights["urgency"] * urgency_score, 6),
    )


def compute_hard_blockers(
    availability: list[tuple[dt.time, dt.time]],
    capacity: int,
    slots: list[tuple[dt.time, dt.time]],
    slot_minutes: int,
    ready_time: dt.time,
    spoil_deadline: dt.time,
    quantity: int,
) -> list[str]:
    """Identify structural reasons why a volunteer has zero feasible slots for an order."""
    blockers: list[str] = []
    if quantity > capacity:
        blockers.append("capacity too small")

    ready_min = time_to_minutes(ready_time)
    deadline_min = time_to_minutes(spoil_deadline)

    has_any_day_slot = any(
        is_volunteer_available_for_slot(availability, s_start, s_end)
        for s_start, s_end in slots
    )
    if not has_any_day_slot:
        blockers.append("no free slot left")
        return blockers

    has_window_slot = any(
        time_to_minutes(s_start) >= ready_min
        and time_to_minutes(s_end) <= deadline_min
        and is_volunteer_available_for_slot(availability, s_start, s_end)
        for s_start, s_end in slots
    )
    if not has_window_slot:
        max_shift_end = max((time_to_minutes(e) for _, e in availability), default=-1)
        if max_shift_end < deadline_min and max_shift_end < ready_min + slot_minutes:
            blockers.append("shift ends before the deadline")
        else:
            blockers.append("not available in the ready window")

    return blockers


def solve_counterfactual(
    slot_matrix: SlotScoreMatrix,
    orders_df: pd.DataFrame,
    volunteers_df: pd.DataFrame,
    actual_result: SlotAssignmentResult,
    force_row_idx: int,
    force_order_idx: int,
) -> CounterfactualImpact:
    """Force (force_row_idx, force_order_idx) and re-solve the remaining problem exactly.

    Under strict priority mode (or any positive perishable_skip_penalty), the objective is
    ``sum(secondary_total_score) - penalty * spoiled_perishables``. Optimality guarantees
    ``actual_obj >= cf_obj`` (``opportunity_cost_score >= 0``), while ``delta_total_score``
    reports the change in secondary score only.
    """
    if not bool(slot_matrix.feasible[force_row_idx, force_order_idx]):
        raise ValueError("Cannot run counterfactual on an infeasible (volunteer, slot, order) edge")

    n_rows, n_orders = slot_matrix.feasible.shape
    n_vols = len(volunteers_df)
    order_perish = orders_df["perishable"].to_numpy(dtype=bool)
    total_perish = int(np.sum(order_perish))

    penalty = float(actual_result.perishable_skip_penalty)
    if penalty <= 0.0 and actual_result.priority_mode == "strict":
        penalty = strict_skip_penalty_for_orders(n_orders)

    vs_to_row = {vs: idx for idx, vs in enumerate(slot_matrix.active_vol_slots)}
    vol_id_to_idx = {int(v): idx for idx, v in enumerate(slot_matrix.volunteer_ids)}
    req_id_to_idx = {int(r): idx for idx, r in enumerate(slot_matrix.request_ids)}

    actual_sum = 0.0
    actual_km = 0.0
    actual_perish = 0
    for a in actual_result.assignments:
        o_idx = req_id_to_idx[a.request_id]
        v_idx = vol_id_to_idx.get(a.volunteer_id)
        r_idx = vs_to_row.get((v_idx, a.slot_index)) if v_idx is not None else None
        if r_idx is not None:
            actual_sum += float(slot_matrix.total_score[r_idx, o_idx])
            actual_km += float(slot_matrix.distance_km[r_idx, o_idx])
        else:
            actual_sum += float(a.total_score)
            actual_km += float(a.distance_km)
        if bool(order_perish[o_idx]):
            actual_perish += 1

    actual_spoiled = total_perish - actual_perish
    actual_obj = actual_sum - penalty * actual_spoiled
    actual_mean_km = actual_km / n_vols if n_vols > 0 else 0.0

    # Short-circuit if forcing the exact already-chosen (volunteer, slot, order) pair:
    # avoids tie-breaking drift on secondary metrics when total objective is tied.
    forced_v_idx, forced_s_idx = slot_matrix.active_vol_slots[force_row_idx]
    forced_vol_id = int(slot_matrix.volunteer_ids[forced_v_idx])
    forced_req_id = int(slot_matrix.request_ids[force_order_idx])
    existing = next(
        (a for a in actual_result.assignments if a.request_id == forced_req_id), None
    )
    if (
        existing is not None
        and existing.volunteer_id == forced_vol_id
        and existing.slot_index == forced_s_idx
    ):
        return CounterfactualImpact(
            opportunity_cost_score=0.0,
            delta_total_score=0.0,
            delta_perishables_served=0,
            delta_perishables_spoiled=0,
            delta_mean_km=0.0,
        )

    forced_score = float(slot_matrix.total_score[force_row_idx, force_order_idx])
    forced_km = float(slot_matrix.distance_km[force_row_idx, force_order_idx])
    forced_perish = 1 if bool(order_perish[force_order_idx]) else 0

    if n_orders == 1:
        cf_sum = forced_score
        cf_perish = forced_perish
        cf_mean_km = forced_km / n_vols if n_vols > 0 else 0.0
    else:
        rem_rows = np.delete(np.arange(n_rows, dtype=np.int64), force_row_idx)
        rem_cols = np.delete(np.arange(n_orders, dtype=np.int64), force_order_idx)
        n_rem_r = len(rem_rows)
        n_rem_c = len(rem_cols)

        infeasible_cost = INFEASIBLE_COST
        if penalty > 0.0:
            infeasible_cost = max(
                INFEASIBLE_COST, (SKIP_COST + penalty + 10.0) * max(1, n_orders)
            )

        cost = np.full(
            (n_rem_r + n_rem_c, n_rem_c), infeasible_cost, dtype=np.float64
        )
        if n_rem_r > 0:
            sub_feas = slot_matrix.feasible[np.ix_(rem_rows, rem_cols)]
            sub_scores = slot_matrix.total_score[np.ix_(rem_rows, rem_cols)]
            cost[:n_rem_r, :] = np.where(sub_feas, 1.0 - sub_scores, infeasible_cost)
        diag = np.arange(n_rem_c, dtype=np.int64)
        skip_costs = np.full(n_rem_c, SKIP_COST, dtype=np.float64)
        if penalty > 0.0:
            rem_perish = order_perish[rem_cols]
            skip_costs = np.where(rem_perish, SKIP_COST + penalty, SKIP_COST)
        cost[n_rem_r + diag, diag] = skip_costs

        r_ind, c_ind = linear_sum_assignment(cost)

        cf_sum = forced_score
        cf_km = forced_km
        cf_perish = forced_perish
        for local_r, local_c in zip(r_ind.tolist(), c_ind.tolist(), strict=True):
            if local_r < n_rem_r:
                orig_r = int(rem_rows[local_r])
                orig_c = int(rem_cols[local_c])
                if bool(slot_matrix.feasible[orig_r, orig_c]):
                    cf_sum += float(slot_matrix.total_score[orig_r, orig_c])
                    cf_km += float(slot_matrix.distance_km[orig_r, orig_c])
                    if bool(order_perish[orig_c]):
                        cf_perish += 1

        cf_mean_km = cf_km / n_vols if n_vols > 0 else 0.0

    cf_spoiled = total_perish - cf_perish
    cf_obj = cf_sum - penalty * cf_spoiled

    # Global optimality guarantees actual_obj >= cf_obj (modulo tiny fp rounding).
    raw_opp_cost = max(0.0, actual_obj - cf_obj)
    if raw_opp_cost < 1e-6:
        raw_opp_cost = 0.0
    opp_cost = round(raw_opp_cost, 6)

    raw_delta_score = cf_sum - actual_sum
    if abs(raw_delta_score) < 1e-6:
        raw_delta_score = 0.0
    delta_score = round(raw_delta_score, 6)

    delta_perish_served = int(cf_perish - actual_perish)
    delta_mean_km = round(cf_mean_km - actual_mean_km, 4)

    return CounterfactualImpact(
        opportunity_cost_score=opp_cost,
        delta_total_score=delta_score,
        delta_perishables_served=delta_perish_served,
        delta_perishables_spoiled=-delta_perish_served,
        delta_mean_km=delta_mean_km,
    )


def _format_assigned_summary(
    request_id: int,
    chosen: ChosenExplanation,
    alternatives: list[AlternativeExplanation],
) -> str:
    slot_str = chosen.slot_start.strftime("%H:%M")
    if not alternatives:
        return (
            f"Order #{request_id} was assigned to Volunteer V{chosen.volunteer_id} at {slot_str} "
            f"(score {chosen.total_score:.3f}); no other volunteer had a feasible slot."
        )

    top_alt = alternatives[0]
    if not top_alt.feasible:
        blockers_str = ", ".join(top_alt.hard_blockers)
        return (
            f"Order #{request_id} was assigned to Volunteer V{chosen.volunteer_id} at {slot_str} "
            f"(score {chosen.total_score:.3f}); next candidate V{top_alt.volunteer_id} was "
            f"hard-blocked ({blockers_str})."
        )

    assert top_alt.counterfactual is not None and top_alt.slot_start is not None
    cf = top_alt.counterfactual
    alt_slot_str = top_alt.slot_start.strftime("%H:%M")

    extra_parts: list[str] = []
    if cf.delta_perishables_spoiled > 0:
        spoil_count = cf.delta_perishables_spoiled
        plural = "s" if spoil_count != 1 else ""
        impact_phrase = f"would spoil {spoil_count} more perishable{plural}"
        if abs(cf.delta_total_score) >= 1e-4:
            extra_parts.append(f"secondary score {cf.delta_total_score:+.3f}")
    else:
        if cf.delta_total_score <= -1e-4:
            impact_phrase = f"would reduce total score by {abs(cf.delta_total_score):.3f}"
        elif cf.delta_total_score >= 1e-4:
            impact_phrase = f"would change total score by {cf.delta_total_score:+.3f}"
        else:
            impact_phrase = "would leave total score unchanged"
        if cf.delta_perishables_spoiled < 0:
            extra_parts.append(f"{cf.delta_perishables_spoiled} perishable spoiled")

    if abs(cf.delta_mean_km) >= 0.01:
        extra_parts.append(f"{cf.delta_mean_km:+.2f} km/volunteer")
    extra_text = f" ({', '.join(extra_parts)})" if extra_parts else ""

    if top_alt.total_score - chosen.total_score > 1e-4:
        return (
            f"Order #{request_id} went to V{chosen.volunteer_id} at {slot_str} "
            f"(score {chosen.total_score:.3f}) instead of individually higher-scoring "
            f"V{top_alt.volunteer_id} ({top_alt.total_score:.3f} at {alt_slot_str}) because "
            f"forcing V{top_alt.volunteer_id} {impact_phrase}{extra_text}."
        )
    return (
        f"Order #{request_id} went to V{chosen.volunteer_id} at {slot_str} "
        f"(score {chosen.total_score:.3f}), outscoring next-best V{top_alt.volunteer_id} "
        f"({top_alt.total_score:.3f} at {alt_slot_str}; forcing V{top_alt.volunteer_id} "
        f"{impact_phrase}{extra_text})."
    )


def _format_unassigned_summary(
    request_id: int,
    reason_code: UnassignedReason,
    order_row: pd.Series,
    displaced_by: list[DisplacingOrderSummary],
) -> str:
    ready_str = order_row["ready_time"].strftime("%H:%M")
    deadline_str = order_row["spoil_deadline"].strftime("%H:%M")
    qty = int(order_row["quantity"])

    if reason_code == "no_feasible_slot":
        return (
            f"Order #{request_id} remained unassigned ({reason_code}): no volunteer shift "
            f"covered a dispatch slot within {ready_str}–{deadline_str} with capacity >= {qty}."
        )

    holders = ", ".join(
        f"#{d.request_id} ({'perishable' if d.perishable else 'standard'}, score {d.total_score:.3f})"
        for d in displaced_by[:3]
    )
    if holders:
        return (
            f"Order #{request_id} remained unassigned ({reason_code}): its feasible slots were "
            f"allocated to higher-value orders ({holders})."
        )
    return f"Order #{request_id} remained unassigned ({reason_code})."


def build_order_explanation(
    run_id: str,
    order_id: int,
    orders_df: pd.DataFrame,
    volunteers_df: pd.DataFrame,
    scenario_cfg: ScenarioConfig,
    result: SlotAssignmentResult,
    slot_matrix: SlotScoreMatrix | None = None,
) -> OrderExplanationData:
    """Build a three-layer deterministic explanation for an assigned or unassigned order."""
    t0 = time.perf_counter()
    if slot_matrix is None:
        slot_matrix = compute_slot_score_matrix(
            volunteers_df, orders_df, cfg=scenario_cfg, weights=result.weights
        )

    order_matches = np.where(slot_matrix.request_ids == order_id)[0]
    if order_matches.size == 0:
        raise KeyError(f"Order request_id={order_id} not found in scenario")
    order_idx = int(order_matches[0])
    order_row = orders_df.iloc[order_idx]
    weights = result.weights

    assigned_record: SlotAssignmentRecord | None = next(
        (a for a in result.assignments if a.request_id == order_id), None
    )

    if assigned_record is not None:
        chosen_contribs = _build_contributions(
            weights,
            assigned_record.distance_score,
            assigned_record.freshness_score,
            assigned_record.capacity_score,
            assigned_record.urgency_score,
        )
        chosen_exp = ChosenExplanation(
            volunteer_id=assigned_record.volunteer_id,
            slot_start=assigned_record.slot_start,
            slot_index=assigned_record.slot_index,
            wave=assigned_record.wave,
            minutes_to_deadline=assigned_record.minutes_to_deadline,
            distance_km=assigned_record.distance_km,
            total_score=assigned_record.total_score,
            distance_score=assigned_record.distance_score,
            freshness_score=assigned_record.freshness_score,
            capacity_score=assigned_record.capacity_score,
            urgency_score=assigned_record.urgency_score,
            contributions=chosen_contribs,
        )

        # Rank feasible alternative volunteers by their best feasible edge for this order.
        best_feasible_per_vol: dict[int, tuple[float, int, int]] = {}
        for row_idx, (v_idx, s_idx) in enumerate(slot_matrix.active_vol_slots):
            vol_id = int(slot_matrix.volunteer_ids[v_idx])
            if vol_id == assigned_record.volunteer_id or not slot_matrix.feasible[row_idx, order_idx]:
                continue
            score = float(slot_matrix.total_score[row_idx, order_idx])
            prev = best_feasible_per_vol.get(v_idx)
            if prev is None or score > prev[0] or (score == prev[0] and s_idx < prev[1]):
                best_feasible_per_vol[v_idx] = (score, s_idx, row_idx)

        ranked_feasible = sorted(
            (
                (-score, int(slot_matrix.volunteer_ids[v_idx]), s_idx, row_idx, v_idx)
                for v_idx, (score, s_idx, row_idx) in best_feasible_per_vol.items()
            )
        )

        alternatives: list[AlternativeExplanation] = []
        for rank_idx, (neg_score, vol_id, s_idx, row_idx, _v_idx) in enumerate(
            ranked_feasible[:3], start=2
        ):
            d_s = round(float(slot_matrix.distance_score[row_idx, order_idx]), 6)
            f_s = round(float(slot_matrix.freshness_score[row_idx, order_idx]), 6)
            c_s = round(float(slot_matrix.capacity_score[row_idx, order_idx]), 6)
            u_s = round(float(slot_matrix.urgency_score[row_idx, order_idx]), 6)
            cf = solve_counterfactual(
                slot_matrix, orders_df, volunteers_df, result, row_idx, order_idx
            )
            alternatives.append(
                AlternativeExplanation(
                    rank=rank_idx,
                    volunteer_id=vol_id,
                    slot_start=slot_matrix.slots[s_idx][0],
                    slot_index=s_idx,
                    feasible=True,
                    hard_blockers=[],
                    total_score=round(-neg_score, 6),
                    distance_score=d_s,
                    freshness_score=f_s,
                    capacity_score=c_s,
                    urgency_score=u_s,
                    contributions=_build_contributions(weights, d_s, f_s, c_s, u_s),
                    counterfactual=cf,
                )
            )

        # If fewer than 3 feasible alternative volunteers exist, fill remaining slots with
        # hard-blocked volunteers ranked by proximity/capacity and skip counterfactuals.
        if len(alternatives) < 3:
            used_vol_ids = {assigned_record.volunteer_id} | {a.volunteer_id for a in alternatives}
            alternatives.extend(
                _hard_blocked_alternatives(
                    order_idx=order_idx,
                    order_row=order_row,
                    orders_df=orders_df,
                    volunteers_df=volunteers_df,
                    slot_matrix=slot_matrix,
                    scenario_cfg=scenario_cfg,
                    weights=weights,
                    exclude_vol_ids=used_vol_ids,
                    limit=3 - len(alternatives),
                    start_rank=len(alternatives) + 2,
                )
            )

        summary = _format_assigned_summary(order_id, chosen_exp, alternatives)
        return OrderExplanationData(
            run_id=run_id,
            request_id=order_id,
            status="assigned",
            reason_code=None,
            chosen=chosen_exp,
            alternatives=alternatives,
            displaced_by=[],
            summary=summary,
            compute_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Unassigned order path.
    unassigned_entry = next(
        (u for u in result.unassigned if u.request_id == order_id), None
    )
    reason_code: UnassignedReason = (
        unassigned_entry.reason if unassigned_entry is not None else "outcompeted"
    )

    displaced_by: list[DisplacingOrderSummary] = []
    if reason_code == "outcompeted":
        order_perish_map = {
            int(row.request_id): bool(row.perishable)
            for row in orders_df.itertuples(index=False)
        }
        assignment_by_vs = {
            (a.volunteer_id, a.slot_index): a for a in result.assignments
        }
        candidates: list[tuple[float, float, int, DisplacingOrderSummary]] = []
        for row_idx, (v_idx, s_idx) in enumerate(slot_matrix.active_vol_slots):
            if not bool(slot_matrix.feasible[row_idx, order_idx]):
                continue
            vol_id = int(slot_matrix.volunteer_ids[v_idx])
            occupant = assignment_by_vs.get((vol_id, s_idx))
            if occupant is None:
                continue
            cand_score = round(float(slot_matrix.total_score[row_idx, order_idx]), 6)
            summary_row = DisplacingOrderSummary(
                request_id=occupant.request_id,
                volunteer_id=vol_id,
                slot_start=occupant.slot_start,
                slot_index=s_idx,
                perishable=order_perish_map.get(occupant.request_id, False),
                total_score=occupant.total_score,
                candidate_score_for_order=cand_score,
            )
            candidates.append((-cand_score, -occupant.total_score, occupant.request_id, summary_row))

        candidates.sort()
        displaced_by = [item[3] for item in candidates[:3]]

    blocked_alts: list[AlternativeExplanation] = []
    if reason_code == "no_feasible_slot":
        blocked_alts = _hard_blocked_alternatives(
            order_idx=order_idx,
            order_row=order_row,
            orders_df=orders_df,
            volunteers_df=volunteers_df,
            slot_matrix=slot_matrix,
            scenario_cfg=scenario_cfg,
            weights=weights,
            exclude_vol_ids=set(),
            limit=3,
            start_rank=1,
        )

    summary = _format_unassigned_summary(order_id, reason_code, order_row, displaced_by)
    return OrderExplanationData(
        run_id=run_id,
        request_id=order_id,
        status="unassigned",
        reason_code=reason_code,
        chosen=None,
        alternatives=blocked_alts,
        displaced_by=displaced_by,
        summary=summary,
        compute_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def _hard_blocked_alternatives(
    order_idx: int,
    order_row: pd.Series,
    orders_df: pd.DataFrame,
    volunteers_df: pd.DataFrame,
    slot_matrix: SlotScoreMatrix,
    scenario_cfg: ScenarioConfig,
    weights: dict[str, float],
    exclude_vol_ids: set[int],
    limit: int,
    start_rank: int,
) -> list[AlternativeExplanation]:
    if limit <= 0:
        return []

    vo_dist_km = compute_route_distance_km(
        volunteers_df, orders_df, use_end_location=scenario_cfg.use_end_location
    )
    d_max = float(vo_dist_km.max()) if vo_dist_km.size > 0 else 0.0
    qty = int(order_row["quantity"])
    u_s = round(float(order_row["urgency_score"]), 6)

    ranked_blocked: list[tuple[float, int, AlternativeExplanation]] = []
    for v_idx, vol_row in enumerate(volunteers_df.itertuples(index=False)):
        vol_id = int(vol_row.volunteer_id)
        if vol_id in exclude_vol_ids:
            continue
        blockers = compute_hard_blockers(
            availability=vol_row.availability,
            capacity=int(vol_row.capacity),
            slots=slot_matrix.slots,
            slot_minutes=scenario_cfg.slot_minutes,
            ready_time=order_row["ready_time"],
            spoil_deadline=order_row["spoil_deadline"],
            quantity=qty,
        )
        if not blockers:
            continue

        dist = float(vo_dist_km[v_idx, order_idx])
        d_s = round(max(0.0, 1.0 - dist / d_max), 6) if d_max > 0.0 else 1.0
        cap = int(vol_row.capacity)
        c_s = round(qty / cap, 6) if cap > 0 and qty <= cap else 0.0
        f_s = 0.0
        hypothetical_total = round(
            weights["distance"] * d_s + weights["capacity"] * c_s + weights["urgency"] * u_s,
            6,
        )
        alt = AlternativeExplanation(
            rank=0,
            volunteer_id=vol_id,
            slot_start=None,
            slot_index=None,
            feasible=False,
            hard_blockers=blockers,
            total_score=hypothetical_total,
            distance_score=d_s,
            freshness_score=f_s,
            capacity_score=c_s,
            urgency_score=u_s,
            contributions=_build_contributions(weights, d_s, f_s, c_s, u_s),
            counterfactual=None,
        )
        ranked_blocked.append((-hypothetical_total, vol_id, alt))

    ranked_blocked.sort(key=lambda item: (item[0], item[1]))
    results: list[AlternativeExplanation] = []
    for idx, (_, _, alt) in enumerate(ranked_blocked[:limit]):
        results.append(
            AlternativeExplanation(
                rank=start_rank + idx,
                volunteer_id=alt.volunteer_id,
                slot_start=alt.slot_start,
                slot_index=alt.slot_index,
                feasible=alt.feasible,
                hard_blockers=alt.hard_blockers,
                total_score=alt.total_score,
                distance_score=alt.distance_score,
                freshness_score=alt.freshness_score,
                capacity_score=alt.capacity_score,
                urgency_score=alt.urgency_score,
                contributions=alt.contributions,
                counterfactual=None,
            )
        )
    return results

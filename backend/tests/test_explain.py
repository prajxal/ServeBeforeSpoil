"""Tests for three-layer order explanations: blockers, counterfactuals, brute-force checks, and unassigned orders."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from app.engine.assignment import solve_slot_assignment, strict_skip_penalty_for_orders
from app.engine.cleaning import compute_urgency_score, load_clean_data
from app.engine.explain import build_order_explanation, compute_hard_blockers, solve_counterfactual
from app.engine.scenario import ScenarioConfig, build_scenario
from app.engine.scoring import SOFT_TUNED_WEIGHTS, compute_slot_score_matrix


def _make_tiny_instance(seed: int) -> tuple[pd.DataFrame, pd.DataFrame, ScenarioConfig]:
    rng = np.random.default_rng(seed)
    cfg = ScenarioConfig(
        mode="simulated",
        seed=seed,
        day_start=dt.time(9, 0),
        day_end=dt.time(10, 30),
        slot_minutes=30,
        ready_window=(dt.time(9, 0), dt.time(9, 30)),
    )
    vols = pd.DataFrame(
        [
            {
                "volunteer_id": v + 1,
                "capacity": int(rng.integers(2, 5)),
                "start_lat": float(40.40 + rng.uniform(0.0, 0.08)),
                "start_lon": float(-80.00 + rng.uniform(0.0, 0.08)),
                "end_lat": float(40.40 + rng.uniform(0.0, 0.08)),
                "end_lon": float(-80.00 + rng.uniform(0.0, 0.08)),
                "availability": [(dt.time(9, 0), dt.time(10, 30))],
            }
            for v in range(3)
        ]
    )
    orders = pd.DataFrame(
        [
            {
                "request_id": 10 + o,
                "quantity": int(rng.integers(1, 4)),
                "perishable": bool(o % 2 == 0),
                "pickup_lat": float(40.40 + rng.uniform(0.0, 0.08)),
                "pickup_lon": float(-80.00 + rng.uniform(0.0, 0.08)),
                "pickup_earliest": dt.time(9, 0),
                "pickup_latest": dt.time(10, 30),
                "dropoff_lat": float(40.40 + rng.uniform(0.0, 0.08)),
                "dropoff_lon": float(-80.00 + rng.uniform(0.0, 0.08)),
                "dropoff_earliest": dt.time(9, 0),
                "dropoff_latest": dt.time(10, 30),
                "urgency_score": compute_urgency_score(
                    bool(o % 2 == 0), dt.time(9, 0), dt.time(10, 30)
                ),
            }
            for o in range(4)
        ]
    )
    scen_orders, scen_vols = build_scenario(orders, vols, cfg)
    return scen_orders, scen_vols, cfg


def _brute_force_best_obj(
    feasible: np.ndarray,
    total_score: np.ndarray,
    order_perish: np.ndarray,
    penalty: float,
    forced_pair: tuple[int, int] | None = None,
) -> float:
    n_rows, n_orders = feasible.shape
    total_p = int(np.sum(order_perish))
    best = float("-inf")

    def dfs(o_idx: int, used_rows: set[int], running_score: float, perish_served: int) -> None:
        nonlocal best
        if o_idx == n_orders:
            obj = running_score - penalty * (total_p - perish_served)
            if obj > best:
                best = obj
            return
        inc_p = 1 if bool(order_perish[o_idx]) else 0
        if forced_pair is not None and o_idx == forced_pair[1]:
            r_force = forced_pair[0]
            if r_force not in used_rows and feasible[r_force, o_idx]:
                used_rows.add(r_force)
                dfs(
                    o_idx + 1,
                    used_rows,
                    running_score + float(total_score[r_force, o_idx]),
                    perish_served + inc_p,
                )
                used_rows.remove(r_force)
            return

        dfs(o_idx + 1, used_rows, running_score, perish_served)
        for r_idx in range(n_rows):
            if forced_pair is not None and r_idx == forced_pair[0]:
                continue
            if r_idx not in used_rows and feasible[r_idx, o_idx]:
                used_rows.add(r_idx)
                dfs(
                    o_idx + 1,
                    used_rows,
                    running_score + float(total_score[r_idx, o_idx]),
                    perish_served + inc_p,
                )
                used_rows.remove(r_idx)

    dfs(0, set(), 0.0, 0)
    return best


class TestCounterfactualOptimalityAndExactness:
    @pytest.mark.parametrize("priority_mode", ["strict", "balanced"])
    def test_counterfactual_delta_non_negative_across_random_instances(
        self, priority_mode: str
    ) -> None:
        weights = None if priority_mode == "strict" else SOFT_TUNED_WEIGHTS
        for seed in (11, 22, 33, 44, 55):
            scen_orders, scen_vols, cfg = _make_tiny_instance(seed)
            result = solve_slot_assignment(
                scen_vols,
                scen_orders,
                weights=weights,
                scenario_cfg=cfg,
                priority_mode=priority_mode,  # type: ignore[arg-type]
            )
            mat = compute_slot_score_matrix(scen_vols, scen_orders, cfg=cfg, weights=result.weights)

            for assignment in result.assignments:
                exp = build_order_explanation(
                    run_id=f"test-{priority_mode}-{seed}",
                    order_id=assignment.request_id,
                    orders_df=scen_orders,
                    volunteers_df=scen_vols,
                    scenario_cfg=cfg,
                    result=result,
                    slot_matrix=mat,
                )
                assert exp.status == "assigned"
                assert exp.chosen is not None
                assert "counterfactual cost of -" not in exp.summary
                if any(a.feasible and a.counterfactual is not None for a in exp.alternatives):
                    assert (
                        "would reduce total score by " in exp.summary
                        or "would change total score by " in exp.summary
                        or "would leave total score unchanged" in exp.summary
                        or "would spoil " in exp.summary
                    )
                contrib_sum = sum(exp.chosen.contributions.to_dict().values())
                assert contrib_sum == pytest.approx(exp.chosen.total_score, abs=1e-4)

                for alt in exp.alternatives:
                    if alt.feasible:
                        assert alt.counterfactual is not None
                        # Strict & balanced optimality both guarantee opportunity_cost_score >= 0.
                        assert alt.counterfactual.opportunity_cost_score >= 0.0
                        if (
                            priority_mode == "balanced"
                            or alt.counterfactual.delta_perishables_spoiled <= 0
                        ):
                            assert alt.counterfactual.delta_total_score <= 0.0
                    else:
                        assert alt.counterfactual is None
                        assert len(alt.hard_blockers) >= 1

    def test_forcing_chosen_pair_gives_zero_delta(self) -> None:
        orders_df, vols_df = load_clean_data()
        cfg = ScenarioConfig()
        scen_orders, scen_vols = build_scenario(orders_df, vols_df, cfg)
        result = solve_slot_assignment(scen_vols, scen_orders, scenario_cfg=cfg)
        mat = compute_slot_score_matrix(scen_vols, scen_orders, cfg=cfg, weights=result.weights)

        first = result.assignments[0]
        v_idx = int(np.where(mat.volunteer_ids == first.volunteer_id)[0][0])
        o_idx = int(np.where(mat.request_ids == first.request_id)[0][0])
        r_idx = mat.active_vol_slots.index((v_idx, first.slot_index))

        cf = solve_counterfactual(mat, scen_orders, scen_vols, result, r_idx, o_idx)
        assert cf.opportunity_cost_score == 0.0
        assert cf.delta_total_score == 0.0
        assert cf.delta_perishables_served == 0
        assert cf.delta_perishables_spoiled == 0
        assert cf.delta_mean_km == 0.0

    @pytest.mark.parametrize("priority_mode", ["strict", "balanced"])
    def test_tiny_instance_counterfactual_matches_brute_force(
        self, priority_mode: str
    ) -> None:
        for seed in (101, 102, 103):
            scen_orders, scen_vols, cfg = _make_tiny_instance(seed=seed)
            result = solve_slot_assignment(
                scen_vols,
                scen_orders,
                scenario_cfg=cfg,
                priority_mode=priority_mode,  # type: ignore[arg-type]
            )
            mat = compute_slot_score_matrix(scen_vols, scen_orders, cfg=cfg, weights=result.weights)
            order_perish = scen_orders["perishable"].to_numpy(dtype=bool)
            penalty = (
                strict_skip_penalty_for_orders(len(scen_orders))
                if priority_mode == "strict"
                else 0.0
            )
            brute_opt = _brute_force_best_obj(
                mat.feasible, mat.total_score, order_perish, penalty, forced_pair=None
            )

            target = result.assignments[0]
            exp = build_order_explanation(
                run_id=f"tiny-bf-{priority_mode}-{seed}",
                order_id=target.request_id,
                orders_df=scen_orders,
                volunteers_df=scen_vols,
                scenario_cfg=cfg,
                result=result,
                slot_matrix=mat,
            )
            o_idx = int(np.where(mat.request_ids == target.request_id)[0][0])
            for alt in exp.alternatives:
                if not alt.feasible:
                    continue
                assert alt.slot_index is not None and alt.counterfactual is not None
                v_idx = int(np.where(mat.volunteer_ids == alt.volunteer_id)[0][0])
                r_idx = mat.active_vol_slots.index((v_idx, alt.slot_index))
                brute_forced = _brute_force_best_obj(
                    mat.feasible,
                    mat.total_score,
                    order_perish,
                    penalty,
                    forced_pair=(r_idx, o_idx),
                )
                expected_opp_cost = max(0.0, brute_opt - brute_forced)
                assert alt.counterfactual.opportunity_cost_score == pytest.approx(
                    expected_opp_cost, abs=1e-5
                )

    def test_strict_counterfactual_summary_flags_spoiled_perishable_prominently(self) -> None:
        cfg = ScenarioConfig(
            mode="dataset_as_is",
            day_start=dt.time(9, 0),
            day_end=dt.time(10, 0),
            slot_minutes=30,
        )
        # V1 available 09:00-10:00 (2 slots); V2 available only 09:00-09:30 (1 slot).
        # Order 1 (standard) expires 10:00 (09:00 or 09:30). Order 2 (perishable) expires 09:30 (only 09:00).
        # Wait: make Order 1 closer to V2? No: give 2 volunteers both at 09:00-09:30?
        # Even simpler: 1 volunteer (V1, 09:00-10:00 -> 2 slots) and 1 volunteer (V2, 09:00-09:30 -> 1 slot).
        # Give V1 09:00-09:30 only (1 slot), V2 09:00-09:30 only (1 slot), and 3 orders at 09:00-09:30:
        # Order 1 (std) very close to V2, Order 2 (perish) close to V2, Order 3 (perish) close to V1.
        # Under strict mode both perishables (#2, #3) get V2 and V1 respectively.
        # Actually with 2 volunteers x 1 slot: Order 1 (standard) is served at V1, Order 2 (perishable) at V2?
        # Wait: V1 (09:00-09:30, 1 slot) and V2 (09:00-09:30, 1 slot).
        # Order 101 (non-perishable) can use V1 or V2. Order 102 (perishable) can ONLY use V2 (cap or window).
        # No: Order 101 (non-perishable, qty=1), Order 102 (perishable, qty=1). V1 (cap=1, 09:00-09:30), V2 (cap=2, 09:00-09:30).
        # Give Order 102 (perishable) qty=2 so ONLY V2 can serve 102, while Order 101 (non-perish, qty=1) prefers V2 slightly closer!
        # In strict mode: 101 goes to V1, 102 (perishable) goes to V2. Forcing 101 onto V2 leaves 102 unserved (+1 spoiled)!
        vols = pd.DataFrame(
            [
                {
                    "volunteer_id": 1,
                    "capacity": 1,
                    "start_lat": 40.440,
                    "start_lon": -79.990,
                    "end_lat": 40.440,
                    "end_lon": -79.990,
                    "availability": [(dt.time(9, 0), dt.time(9, 30))],
                },
                {
                    "volunteer_id": 2,
                    "capacity": 2,
                    "start_lat": 40.445,
                    "start_lon": -79.990,
                    "end_lat": 40.445,
                    "end_lon": -79.990,
                    "availability": [(dt.time(9, 0), dt.time(9, 30))],
                },
            ]
        )
        orders = pd.DataFrame(
            [
                {
                    "request_id": 101,
                    "quantity": 1,
                    "perishable": False,
                    "pickup_lat": 40.445,
                    "pickup_lon": -79.990,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(9, 30),
                    "dropoff_lat": 40.445,
                    "dropoff_lon": -79.990,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(9, 30),
                    "urgency_score": 0.0,
                },
                {
                    "request_id": 102,
                    "quantity": 2,
                    "perishable": True,
                    "pickup_lat": 40.450,
                    "pickup_lon": -79.990,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(9, 30),
                    "dropoff_lat": 40.450,
                    "dropoff_lon": -79.990,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(9, 30),
                    "urgency_score": 0.5,
                },
            ]
        )
        scen_o, scen_v = build_scenario(orders, vols, cfg)
        res = solve_slot_assignment(scen_v, scen_o, scenario_cfg=cfg, priority_mode="strict")
        mat = compute_slot_score_matrix(scen_v, scen_o, cfg=cfg, weights=res.weights)

        exp = build_order_explanation("strict-spoil", 101, scen_o, scen_v, cfg, res, mat)
        assert exp.chosen is not None and exp.chosen.volunteer_id == 1
        assert exp.alternatives[0].volunteer_id == 2
        assert exp.alternatives[0].counterfactual is not None
        assert exp.alternatives[0].counterfactual.delta_perishables_spoiled == 1
        assert exp.alternatives[0].counterfactual.opportunity_cost_score > 0.0
        assert "would spoil 1 more perishable" in exp.summary


class TestHardBlockersAndUnassignedExplanations:
    def test_hard_blockers_and_unassigned_reasons(self) -> None:
        cfg = ScenarioConfig(
            mode="dataset_as_is",
            day_start=dt.time(9, 0),
            day_end=dt.time(12, 0),
            slot_minutes=60,
        )
        vols = pd.DataFrame(
            [
                {
                    "volunteer_id": 1,
                    "capacity": 2,
                    "start_lat": 40.44,
                    "start_lon": -79.99,
                    "end_lat": 40.44,
                    "end_lon": -79.99,
                    "availability": [(dt.time(9, 0), dt.time(10, 0))],
                },
                {
                    "volunteer_id": 2,
                    "capacity": 1,
                    "start_lat": 40.44,
                    "start_lon": -79.99,
                    "end_lat": 40.44,
                    "end_lon": -79.99,
                    "availability": [(dt.time(9, 0), dt.time(10, 0))],
                },
                {
                    "volunteer_id": 3,
                    "capacity": 4,
                    "start_lat": 40.44,
                    "start_lon": -79.99,
                    "end_lat": 40.44,
                    "end_lon": -79.99,
                    "availability": [(dt.time(11, 0), dt.time(12, 0))],
                },
            ]
        )
        orders = pd.DataFrame(
            [
                # Order 1: served by Vol 1 at 09:00
                {
                    "request_id": 1,
                    "quantity": 2,
                    "perishable": True,
                    "pickup_lat": 40.44,
                    "pickup_lon": -79.99,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(10, 0),
                    "dropoff_lat": 40.44,
                    "dropoff_lon": -79.99,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(10, 0),
                    "urgency_score": 0.5,
                },
                # Order 2: feasible for Vol 1 at 09:00, outcompeted by Order 1
                {
                    "request_id": 2,
                    "quantity": 2,
                    "perishable": False,
                    "pickup_lat": 40.46,
                    "pickup_lon": -79.97,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(10, 0),
                    "dropoff_lat": 40.46,
                    "dropoff_lon": -79.97,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(10, 0),
                    "urgency_score": 0.0,
                },
                # Order 3: quantity=5 -> capacity too small for all volunteers -> no_feasible_slot
                {
                    "request_id": 3,
                    "quantity": 5,
                    "perishable": True,
                    "pickup_lat": 40.44,
                    "pickup_lon": -79.99,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(12, 0),
                    "dropoff_lat": 40.44,
                    "dropoff_lon": -79.99,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(12, 0),
                    "urgency_score": 0.25,
                },
            ]
        )
        scen_orders, scen_vols = build_scenario(orders, vols, cfg)
        result = solve_slot_assignment(scen_vols, scen_orders, scenario_cfg=cfg)
        mat = compute_slot_score_matrix(scen_vols, scen_orders, cfg=cfg)

        # Assigned Order 1 has only Vol 1 feasible; Vol 2 & 3 are hard-blocked (counterfactual skipped)
        exp1 = build_order_explanation("t", 1, scen_orders, scen_vols, cfg, result, mat)
        assert exp1.status == "assigned"
        assert all(not alt.feasible and alt.counterfactual is None for alt in exp1.alternatives)
        blockers_by_vol = {alt.volunteer_id: alt.hard_blockers for alt in exp1.alternatives}
        assert "capacity too small" in blockers_by_vol[2]
        assert "not available in the ready window" in blockers_by_vol[3]

        # Outcompeted Order 2 shows Order 1 in displaced_by
        exp2 = build_order_explanation("t", 2, scen_orders, scen_vols, cfg, result, mat)
        assert exp2.status == "unassigned"
        assert exp2.reason_code == "outcompeted"
        assert len(exp2.displaced_by) == 1
        assert exp2.displaced_by[0].request_id == 1
        assert exp2.displaced_by[0].perishable is True

        # Structurally infeasible Order 3 shows no_feasible_slot and capacity blockers
        exp3 = build_order_explanation("t", 3, scen_orders, scen_vols, cfg, result, mat)
        assert exp3.status == "unassigned"
        assert exp3.reason_code == "no_feasible_slot"
        assert exp3.displaced_by == []
        assert all("capacity too small" in alt.hard_blockers for alt in exp3.alternatives)

        # Direct check of shift-ends-before-deadline blocker
        shift_blockers = compute_hard_blockers(
            availability=[(dt.time(8, 0), dt.time(10, 0))],
            capacity=4,
            slots=[(dt.time(9, 0), dt.time(10, 0)), (dt.time(10, 0), dt.time(11, 0))],
            slot_minutes=60,
            ready_time=dt.time(10, 0),
            spoil_deadline=dt.time(12, 0),
            quantity=2,
        )
        assert shift_blockers == ["shift ends before the deadline"]

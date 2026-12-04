"""Unit tests for scenario simulation, scoring, exact slot solver invariants, and baseline."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from app.engine.assignment import solve_rounds_baseline, solve_slot_assignment
from app.engine.cleaning import compute_urgency_score, load_clean_data
from app.engine.scenario import (
    ScenarioConfig,
    build_scenario,
    build_slot_grid,
    is_feasible,
    time_to_minutes,
)
from app.engine.scoring import (
    compute_score_matrix,
    compute_slot_score_matrix,
    normalize_weights,
    recompute_total_score,
)


def _make_volunteers(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _make_orders(rows: list[dict]) -> pd.DataFrame:
    enriched = []
    for row in rows:
        item = dict(row)
        if "urgency_score" not in item:
            item["urgency_score"] = compute_urgency_score(
                item["perishable"], item["pickup_earliest"], item["pickup_latest"]
            )
        enriched.append(item)
    return pd.DataFrame(enriched)


class TestScoringComponents:
    def test_component_scores_and_bounds(self) -> None:
        vols = _make_volunteers(
            [
                {
                    "volunteer_id": 1,
                    "capacity": 4,
                    "start_lat": 40.4406,
                    "start_lon": -79.9959,
                    "end_lat": 40.4406,
                    "end_lon": -79.9959,
                    "availability": [(dt.time(8, 0), dt.time(18, 0))],
                },
                {
                    "volunteer_id": 2,
                    "capacity": 1,
                    "start_lat": 40.5000,
                    "start_lon": -79.9000,
                    "end_lat": 40.5000,
                    "end_lon": -79.9000,
                    "availability": [(dt.time(18, 0), dt.time(20, 0))],
                },
            ]
        )
        orders = _make_orders(
            [
                {
                    "request_id": 100,
                    "quantity": 2,
                    "perishable": True,
                    "pickup_lat": 40.4406,
                    "pickup_lon": -79.9959,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(10, 0),
                    "dropoff_lat": 40.4500,
                    "dropoff_lon": -79.9800,
                    "dropoff_earliest": dt.time(9, 30),
                    "dropoff_latest": dt.time(17, 0),
                }
            ]
        )

        scores = compute_score_matrix(vols, orders, use_end_location=False)
        assert scores.distance_score[0, 0] == pytest.approx(1.0)
        assert scores.freshness_score[0, 0] == pytest.approx(1.0)
        assert scores.capacity_score[0, 0] == pytest.approx(0.5)
        assert scores.urgency_score[0, 0] == pytest.approx(0.5)

        assert scores.distance_score[1, 0] == pytest.approx(0.0)
        assert scores.freshness_score[1, 0] == pytest.approx(0.0)
        assert scores.capacity_score[1, 0] == pytest.approx(0.0)
        assert 0.0 <= scores.total_score.min() <= scores.total_score.max() <= 1.0

    def test_slot_freshness_and_dmax_over_all_pairs(self) -> None:
        cfg = ScenarioConfig(
            mode="dataset_as_is",
            day_start=dt.time(9, 0),
            day_end=dt.time(11, 0),
            slot_minutes=30,
            use_end_location=True,
        )
        vols = _make_volunteers(
            [
                {
                    "volunteer_id": 1,
                    "capacity": 4,
                    "start_lat": 40.44,
                    "start_lon": -79.99,
                    "end_lat": 40.44,
                    "end_lon": -79.99,
                    "availability": [(dt.time(9, 0), dt.time(11, 0))],
                },
                # Volunteer 2 is infeasible (disjoint availability) and far away -> sets d_max!
                {
                    "volunteer_id": 2,
                    "capacity": 4,
                    "start_lat": 40.60,
                    "start_lon": -79.70,
                    "end_lat": 40.60,
                    "end_lon": -79.70,
                    "availability": [(dt.time(18, 0), dt.time(20, 0))],
                },
            ]
        )
        orders = _make_orders(
            [
                {
                    "request_id": 1,
                    "quantity": 2,
                    "perishable": True,
                    "pickup_lat": 40.44,
                    "pickup_lon": -79.99,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(11, 0),
                    "dropoff_lat": 40.45,
                    "dropoff_lon": -79.98,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(11, 0),
                },
                {
                    "request_id": 2,
                    "quantity": 2,
                    "perishable": False,
                    "pickup_lat": 40.44,
                    "pickup_lon": -79.99,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(11, 0),
                    "dropoff_lat": 40.45,
                    "dropoff_lon": -79.98,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(11, 0),
                },
            ]
        )
        scen_orders, scen_vols = build_scenario(orders, vols, cfg)
        mat = compute_slot_score_matrix(scen_vols, scen_orders, cfg)

        # Only volunteer 1 has active slots (4 slots across 09:00-11:00).
        assert len(mat.active_vol_slots) == 4
        # Because d_max is computed across ALL (v, o) pairs (including infeasible Vol 2),
        # Volunteer 1's non-zero dropoff->end distance yields 0 < distance_score < 1.
        assert 0.0 < mat.distance_score[0, 0] < 1.0
        # Perishable freshness decreases from 1.0 at 09:00 across later slots; non-perishable stays 1.0.
        perish_fresh = mat.freshness_score[:, 0]
        assert perish_fresh[0] == pytest.approx(1.0)
        assert list(perish_fresh) == sorted(perish_fresh, reverse=True)
        assert perish_fresh[-1] < perish_fresh[0]
        assert np.all(mat.freshness_score[:, 1] == 1.0)

    def test_custom_weights_validation_and_recompute(self) -> None:
        with pytest.raises(ValueError):
            normalize_weights({"distance": -0.1, "freshness": 0.5, "capacity": 0.3, "urgency": 0.3})
        with pytest.raises(ValueError):
            normalize_weights({"distance": 0.0, "freshness": 0.0, "capacity": 0.0, "urgency": 0.0})
        with pytest.raises(ValueError):
            normalize_weights({"unknown": 1.0})

        vols = _make_volunteers(
            [
                {
                    "volunteer_id": 1,
                    "capacity": 2,
                    "start_lat": 40.4,
                    "start_lon": -79.9,
                    "end_lat": 40.4,
                    "end_lon": -79.9,
                    "availability": [(dt.time(8, 0), dt.time(12, 0))],
                }
            ]
        )
        orders = _make_orders(
            [
                {
                    "request_id": 1,
                    "quantity": 2,
                    "perishable": False,
                    "pickup_lat": 40.4,
                    "pickup_lon": -79.9,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(11, 0),
                    "dropoff_lat": 40.41,
                    "dropoff_lon": -79.91,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(12, 0),
                }
            ]
        )
        base = compute_score_matrix(vols, orders)
        reweighted = recompute_total_score(
            base, {"distance": 1.0, "freshness": 1.0, "capacity": 1.0, "urgency": 0.0}
        )
        assert reweighted.weights["urgency"] == 0.0
        assert reweighted.total_score[0, 0] == pytest.approx(1.0)


class TestScenarioAndSlotInvariants:
    def test_determinism_per_seed_and_input_order_invariance(self) -> None:
        orders_df, vols_df = load_clean_data()
        cfg1 = ScenarioConfig(mode="simulated", seed=42)
        cfg2 = ScenarioConfig(mode="simulated", seed=99)

        o1, v1 = build_scenario(orders_df, vols_df, cfg1)
        shuffled_orders = orders_df.sample(frac=1.0, random_state=7).reset_index(drop=True)
        o1_shuffled, _ = build_scenario(shuffled_orders, vols_df, cfg1)
        o2, _ = build_scenario(orders_df, vols_df, cfg2)

        assert o1["ready_time"].tolist() == o1_shuffled["ready_time"].tolist()
        assert o1["spoil_deadline"].tolist() == o1_shuffled["spoil_deadline"].tolist()
        assert o1["shelf_life_min"].tolist() == o1_shuffled["shelf_life_min"].tolist()
        assert o1["simulated"].all()
        assert "ready_time" not in orders_df.columns
        assert o1["ready_time"].tolist() != o2["ready_time"].tolist()

        res_a = solve_slot_assignment(v1, o1, scenario_cfg=cfg1)
        res_b = solve_slot_assignment(v1, o1_shuffled, scenario_cfg=cfg1)
        assert [(a.volunteer_id, a.request_id, a.slot_index) for a in res_a.assignments] == [
            (a.volunteer_id, a.request_id, a.slot_index) for a in res_b.assignments
        ]

    def test_dataset_as_is_mode_runs(self) -> None:
        orders_df, vols_df = load_clean_data()
        cfg = ScenarioConfig(mode="dataset_as_is")
        scen_orders, scen_vols = build_scenario(orders_df, vols_df, cfg)

        assert not scen_orders["simulated"].any()
        assert set(scen_orders["ready_time"]) == {dt.time(9, 0)}
        assert set(scen_orders["spoil_deadline"]) == {dt.time(17, 0)}
        perish_urg = set(scen_orders.loc[scen_orders["perishable"], "urgency_score"])
        assert perish_urg == {0.1111}

        result = solve_slot_assignment(scen_vols, scen_orders, scenario_cfg=cfg)
        assert result.total_slots == 16
        assert len(result.assignments) > 0
        assert len(result.assignments) + len(result.unassigned) == 500

    def test_exactness_against_brute_force_on_tiny_random_instance(self) -> None:
        rng = np.random.default_rng(123)
        cfg = ScenarioConfig(
            mode="simulated",
            seed=123,
            day_start=dt.time(9, 0),
            day_end=dt.time(11, 0),
            slot_minutes=30,
            ready_window=(dt.time(9, 0), dt.time(10, 0)),
        )

        for trial in range(3):
            vols = _make_volunteers(
                [
                    {
                        "volunteer_id": v + 1,
                        "capacity": int(rng.integers(2, 5)),
                        "start_lat": float(40.4 + rng.uniform(0.0, 0.08)),
                        "start_lon": float(-80.0 + rng.uniform(0.0, 0.08)),
                        "end_lat": float(40.4 + rng.uniform(0.0, 0.08)),
                        "end_lon": float(-80.0 + rng.uniform(0.0, 0.08)),
                        "availability": [
                            (dt.time(9, 0), dt.time(10, 30))
                            if v % 2 == 0
                            else (dt.time(9, 30), dt.time(11, 0))
                        ],
                    }
                    for v in range(3)
                ]
            )
            orders = _make_orders(
                [
                    {
                        "request_id": 10 + o,
                        "quantity": int(rng.integers(1, 4)),
                        "perishable": bool(o % 2 == 0),
                        "pickup_lat": float(40.4 + rng.uniform(0.0, 0.08)),
                        "pickup_lon": float(-80.0 + rng.uniform(0.0, 0.08)),
                        "pickup_earliest": dt.time(9, 0),
                        "pickup_latest": dt.time(11, 0),
                        "dropoff_lat": float(40.4 + rng.uniform(0.0, 0.08)),
                        "dropoff_lon": float(-80.0 + rng.uniform(0.0, 0.08)),
                        "dropoff_earliest": dt.time(9, 0),
                        "dropoff_latest": dt.time(11, 0),
                    }
                    for o in range(5)
                ]
            )
            trial_cfg = ScenarioConfig(
                mode="simulated",
                seed=100 + trial,
                day_start=cfg.day_start,
                day_end=cfg.day_end,
                slot_minutes=cfg.slot_minutes,
                ready_window=cfg.ready_window,
            )
            scen_orders, scen_vols = build_scenario(orders, vols, trial_cfg)
            result = solve_slot_assignment(scen_vols, scen_orders, scenario_cfg=trial_cfg)
            mat = compute_slot_score_matrix(scen_vols, scen_orders, trial_cfg)

            # Brute-force enumerate all valid matchings over orders (each order -> row or skipped).
            n_rows, n_orders = mat.feasible.shape
            best_brute = 0.0

            def dfs(o_idx: int, used_rows: set[int], running_sum: float) -> None:
                nonlocal best_brute
                if o_idx == n_orders:
                    if running_sum > best_brute:
                        best_brute = running_sum
                    return
                # Option 1: skip order o_idx
                dfs(o_idx + 1, used_rows, running_sum)
                # Option 2: assign to any unused feasible (volunteer, slot) row
                for r_idx in range(n_rows):
                    if r_idx not in used_rows and mat.feasible[r_idx, o_idx]:
                        used_rows.add(r_idx)
                        dfs(
                            o_idx + 1,
                            used_rows,
                            running_sum + float(mat.total_score[r_idx, o_idx]),
                        )
                        used_rows.remove(r_idx)

            dfs(0, set(), 0.0)
            solver_sum = sum(a.total_score for a in result.assignments)
            assert solver_sum == pytest.approx(best_brute, abs=1e-5)

    def test_supply_scarce_unassigned_reason_codes(self) -> None:
        cfg = ScenarioConfig(
            mode="dataset_as_is",
            day_start=dt.time(9, 0),
            day_end=dt.time(12, 0),
            slot_minutes=60,
        )
        vols = _make_volunteers(
            [
                {
                    "volunteer_id": 1,
                    "capacity": 2,
                    "start_lat": 40.44,
                    "start_lon": -79.99,
                    "end_lat": 40.44,
                    "end_lon": -79.99,
                    "availability": [(dt.time(9, 0), dt.time(10, 0))],
                }
            ]
        )
        orders = _make_orders(
            [
                # Order 1: feasible, full capacity match -> wins the single slot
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
                },
                # Order 2: feasible, lower capacity fit -> outcompeted
                {
                    "request_id": 2,
                    "quantity": 1,
                    "perishable": False,
                    "pickup_lat": 40.45,
                    "pickup_lon": -79.98,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(10, 0),
                    "dropoff_lat": 40.45,
                    "dropoff_lon": -79.98,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(10, 0),
                },
                # Order 3: ready after volunteer leaves -> no_feasible_slot
                {
                    "request_id": 3,
                    "quantity": 2,
                    "perishable": False,
                    "pickup_lat": 40.44,
                    "pickup_lon": -79.99,
                    "pickup_earliest": dt.time(11, 0),
                    "pickup_latest": dt.time(12, 0),
                    "dropoff_lat": 40.44,
                    "dropoff_lon": -79.99,
                    "dropoff_earliest": dt.time(11, 0),
                    "dropoff_latest": dt.time(12, 0),
                },
                # Order 4: exceeds volunteer capacity -> no_feasible_slot
                {
                    "request_id": 4,
                    "quantity": 5,
                    "perishable": False,
                    "pickup_lat": 40.44,
                    "pickup_lon": -79.99,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(10, 0),
                    "dropoff_lat": 40.44,
                    "dropoff_lon": -79.99,
                    "dropoff_earliest": dt.time(9, 0),
                    "dropoff_latest": dt.time(10, 0),
                },
            ]
        )
        scen_orders, scen_vols = build_scenario(orders, vols, cfg)
        result = solve_slot_assignment(scen_vols, scen_orders, scenario_cfg=cfg)

        assert [a.request_id for a in result.assignments] == [1]
        reasons = {u.request_id: u.reason for u in result.unassigned}
        assert reasons == {
            2: "outcompeted",
            3: "no_feasible_slot",
            4: "no_feasible_slot",
        }

    def test_real_foodgo_slot_assignment_invariants_and_speed(self) -> None:
        orders_df, vols_df = load_clean_data()
        cfg = ScenarioConfig()
        scen_orders, scen_vols = build_scenario(orders_df, vols_df, cfg)
        result = solve_slot_assignment(scen_vols, scen_orders, scenario_cfg=cfg)

        assert result.solve_time_ms < 2000.0
        assert result.total_slots == 16
        assert len(result.assignments) + len(result.unassigned) == 500

        vol_map = {int(r.volunteer_id): r for r in scen_vols.itertuples(index=False)}
        order_map = {int(r.request_id): r for r in scen_orders.itertuples(index=False)}
        slots = build_slot_grid(cfg.day_start, cfg.day_end, cfg.slot_minutes)

        seen_orders: set[int] = set()
        seen_vol_slots: set[tuple[int, int]] = set()
        for a in result.assignments:
            assert a.request_id not in seen_orders
            seen_orders.add(a.request_id)

            vs_key = (a.volunteer_id, a.slot_index)
            assert vs_key not in seen_vol_slots
            seen_vol_slots.add(vs_key)

            assert a.wave == a.slot_index + 1
            assert a.slot_start == slots[a.slot_index][0]
            assert a.slot_end == slots[a.slot_index][1]
            assert a.minutes_to_deadline == (
                time_to_minutes(order_map[a.request_id].spoil_deadline)
                - time_to_minutes(a.slot_start)
            )
            assert a.minutes_to_deadline >= cfg.slot_minutes

            vol = vol_map[a.volunteer_id]
            order = order_map[a.request_id]
            assert is_feasible(
                vol.availability,
                int(vol.capacity),
                (a.slot_start, a.slot_end),
                order.ready_time,
                order.spoil_deadline,
                int(order.quantity),
            )

        for u in result.unassigned:
            assert u.request_id not in seen_orders
            seen_orders.add(u.request_id)
            assert u.reason in {"no_feasible_slot", "outcompeted"}

        assert len(seen_orders) == 500


class TestLegacyBaseline:
    def test_three_by_three_baseline_and_foodgo_baseline(self) -> None:
        vols = _make_volunteers(
            [
                {
                    "volunteer_id": 1,
                    "capacity": 2,
                    "start_lat": 40.40,
                    "start_lon": -80.00,
                    "end_lat": 40.40,
                    "end_lon": -80.00,
                    "availability": [(dt.time(8, 0), dt.time(12, 0))],
                },
                {
                    "volunteer_id": 2,
                    "capacity": 4,
                    "start_lat": 40.50,
                    "start_lon": -79.90,
                    "end_lat": 40.50,
                    "end_lon": -79.90,
                    "availability": [(dt.time(12, 0), dt.time(16, 0))],
                },
                {
                    "volunteer_id": 3,
                    "capacity": 3,
                    "start_lat": 40.45,
                    "start_lon": -79.80,
                    "end_lat": 40.45,
                    "end_lon": -79.80,
                    "availability": [(dt.time(15, 0), dt.time(19, 0))],
                },
            ]
        )
        orders = _make_orders(
            [
                {
                    "request_id": 101,
                    "quantity": 4,
                    "perishable": False,
                    "pickup_lat": 40.50,
                    "pickup_lon": -79.90,
                    "pickup_earliest": dt.time(12, 0),
                    "pickup_latest": dt.time(14, 0),
                    "dropoff_lat": 40.51,
                    "dropoff_lon": -79.91,
                    "dropoff_earliest": dt.time(12, 30),
                    "dropoff_latest": dt.time(16, 0),
                },
                {
                    "request_id": 102,
                    "quantity": 3,
                    "perishable": True,
                    "pickup_lat": 40.45,
                    "pickup_lon": -79.80,
                    "pickup_earliest": dt.time(15, 0),
                    "pickup_latest": dt.time(16, 0),
                    "dropoff_lat": 40.46,
                    "dropoff_lon": -79.81,
                    "dropoff_earliest": dt.time(15, 30),
                    "dropoff_latest": dt.time(18, 30),
                },
                {
                    "request_id": 103,
                    "quantity": 2,
                    "perishable": False,
                    "pickup_lat": 40.40,
                    "pickup_lon": -80.00,
                    "pickup_earliest": dt.time(8, 0),
                    "pickup_latest": dt.time(10, 0),
                    "dropoff_lat": 40.41,
                    "dropoff_lon": -80.01,
                    "dropoff_earliest": dt.time(8, 30),
                    "dropoff_latest": dt.time(11, 30),
                },
            ]
        )

        result = solve_rounds_baseline(vols, orders)
        assert result.rounds_executed == 1
        assert result.unassigned_request_ids == []
        assert {a.volunteer_id: a.request_id for a in result.assignments} == {
            1: 103,
            2: 101,
            3: 102,
        }

        orders_df, vols_df = load_clean_data()
        full_baseline = solve_rounds_baseline(vols_df, orders_df)
        assert full_baseline.rounds_executed == 10
        assert len(full_baseline.assignments) == 500


class TestStrictVsBalancedMode:
    def test_default_strict_mode_weights_and_penalty(self) -> None:
        orders_df, vols_df = load_clean_data()
        strict_res = solve_slot_assignment(vols_df, orders_df)
        assert strict_res.priority_mode == "strict"
        assert strict_res.perishable_skip_penalty == 501.0
        assert strict_res.weights == {
            "distance": 0.9,
            "freshness": 0.1,
            "capacity": 0.0,
            "urgency": 0.0,
        }

        balanced_res = solve_slot_assignment(vols_df, orders_df, priority_mode="balanced")
        assert balanced_res.priority_mode == "balanced"
        assert balanced_res.perishable_skip_penalty == 0.0
        assert balanced_res.weights["urgency"] == pytest.approx(0.45)

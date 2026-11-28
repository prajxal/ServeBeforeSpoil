"""Unit tests for scoring components, optimal assignment, runner-ups, and weight sensitivity."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from app.engine.assignment import solve_assignments
from app.engine.cleaning import compute_urgency_score, load_clean_data
from app.engine.scoring import compute_score_matrix, normalize_weights, recompute_total_score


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

        scores = compute_score_matrix(vols, orders)
        # Volunteer 1 is co-located (distance=0 -> 1.0), fully covers [09:00, 17:00] (1.0), qty/cap=0.5.
        assert scores.distance_score[0, 0] == pytest.approx(1.0)
        assert scores.time_fit_score[0, 0] == pytest.approx(1.0)
        assert scores.capacity_score[0, 0] == pytest.approx(0.5)
        assert scores.urgency_score[0, 0] == pytest.approx(0.5)

        # Volunteer 2 is at max distance (0.0), disjoint availability (0.0), under-sized capacity (0.0).
        assert scores.distance_score[1, 0] == pytest.approx(0.0)
        assert scores.time_fit_score[1, 0] == pytest.approx(0.0)
        assert scores.capacity_score[1, 0] == pytest.approx(0.0)
        assert 0.0 <= scores.total_score.min() <= scores.total_score.max() <= 1.0

    def test_custom_weights_validation_and_recompute(self) -> None:
        with pytest.raises(ValueError):
            normalize_weights({"distance": -0.1, "time_fit": 0.5, "capacity": 0.3, "urgency": 0.3})
        with pytest.raises(ValueError):
            normalize_weights({"distance": 0.0, "time_fit": 0.0, "capacity": 0.0, "urgency": 0.0})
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
            base, {"distance": 1.0, "time_fit": 1.0, "capacity": 1.0, "urgency": 0.0}
        )
        assert reweighted.weights["urgency"] == 0.0
        assert reweighted.total_score[0, 0] == pytest.approx(1.0)


class TestToyAndSensitivityAssignment:
    def test_three_by_three_known_optimal_assignment(self) -> None:
        # Three geographically separated hubs:
        # Vol 1 @ (40.40, -80.00), cap=2, [08:00,12:00] -> matches Order 103
        # Vol 2 @ (40.50, -79.90), cap=4, [12:00,16:00] -> matches Order 101
        # Vol 3 @ (40.45, -79.80), cap=3, [15:00,19:00] -> matches Order 102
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

        result = solve_assignments(vols, orders)
        assert result.rounds_executed == 1
        assert result.unassigned_request_ids == []

        mapping = {a.volunteer_id: a.request_id for a in result.assignments}
        assert mapping == {1: 103, 2: 101, 3: 102}

        for record in result.assignments:
            assert len(record.runner_ups) == 2
            runner_ids = {ru.volunteer_id for ru in record.runner_ups}
            assert record.volunteer_id not in runner_ids
            assert record.total_score >= record.runner_ups[0].total_score >= record.runner_ups[1].total_score

    def test_urgency_weight_zero_changes_assignment(self) -> None:
        # Unbalanced 1-volunteer / 2-order case (also holds in larger batches):
        # Order 201: non-perishable (urgency=0), co-located with Vol 1 (distance_score=1.0).
        # Order 202: perishable tight 30-min window (urgency=0.6667), slightly farther away.
        vols = _make_volunteers(
            [
                {
                    "volunteer_id": 1,
                    "capacity": 2,
                    "start_lat": 40.40,
                    "start_lon": -80.00,
                    "end_lat": 40.40,
                    "end_lon": -80.00,
                    "availability": [(dt.time(8, 0), dt.time(18, 0))],
                }
            ]
        )
        orders = _make_orders(
            [
                {
                    "request_id": 201,
                    "quantity": 2,
                    "perishable": False,
                    "pickup_lat": 40.40,
                    "pickup_lon": -80.00,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(17, 0),
                    "dropoff_lat": 40.41,
                    "dropoff_lon": -80.01,
                    "dropoff_earliest": dt.time(9, 30),
                    "dropoff_latest": dt.time(17, 0),
                },
                {
                    "request_id": 202,
                    "quantity": 2,
                    "perishable": True,
                    "pickup_lat": 40.42,
                    "pickup_lon": -80.02,
                    "pickup_earliest": dt.time(9, 0),
                    "pickup_latest": dt.time(9, 30),
                    "dropoff_lat": 40.43,
                    "dropoff_lon": -80.03,
                    "dropoff_earliest": dt.time(9, 15),
                    "dropoff_latest": dt.time(17, 0),
                },
            ]
        )

        with_urgency = solve_assignments(
            vols,
            orders,
            weights={"distance": 0.25, "time_fit": 0.15, "capacity": 0.10, "urgency": 0.50},
            max_rounds=1,
        )
        without_urgency = solve_assignments(
            vols,
            orders,
            weights={"distance": 0.25, "time_fit": 0.15, "capacity": 0.10, "urgency": 0.0},
            max_rounds=1,
        )

        assert with_urgency.assignments[0].request_id == 202
        assert without_urgency.assignments[0].request_id == 201

    def test_clean_foodgo_dataset_full_assignment(self) -> None:
        orders_df, volunteers_df = load_clean_data()
        result = solve_assignments(volunteers_df, orders_df)

        assert result.rounds_executed == 10
        assert len(result.assignments) == 500
        assert result.unassigned_request_ids == []
        assert len({a.request_id for a in result.assignments}) == 500
        assert all(len(a.runner_ups) == 2 for a in result.assignments)

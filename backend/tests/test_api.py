"""Integration tests for FastAPI endpoints, scenario config, LRU run cache, and explanations."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.engine import cleaning
from app.main import app

client = TestClient(app)


def test_list_orders_paginated_and_filtered() -> None:
    resp = client.get("/orders?page=1&page_size=10")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 500
    assert data["page"] == 1
    assert data["page_size"] == 10
    assert len(data["items"]) == 10
    first = data["items"][0]
    assert {
        "request_id",
        "ready_time",
        "spoil_deadline",
        "shelf_life_min",
        "simulated",
        "urgency_score",
    } <= set(first.keys())
    assert first["simulated"] is True

    perishable_resp = client.get("/orders?page=1&page_size=200&perishable=true")
    assert perishable_resp.status_code == 200
    perishable_data = perishable_resp.json()
    assert perishable_data["total"] == 89
    assert all(item["perishable"] is True for item in perishable_data["items"])
    assert all(item["shelf_life_min"] in {90, 120, 180, 240} for item in perishable_data["items"])


def test_list_volunteers_paginated() -> None:
    resp = client.get("/volunteers?page=2&page_size=15")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 50
    assert data["page"] == 2
    assert len(data["items"]) == 15
    assert isinstance(data["items"][0]["availability"], list)
    assert {"start", "end"} <= set(data["items"][0]["availability"][0].keys())


def test_post_assignments_default_custom_and_dataset_as_is() -> None:
    # Default simulated scenario and default weights
    default_resp = client.post("/assignments")
    assert default_resp.status_code == 200
    default_data = default_resp.json()
    assert default_data["run_id"]
    assert default_data["scenario"]["mode"] == "simulated"
    assert default_data["scenario"]["simulated"] is True
    assert default_data["total_slots"] == 16
    assert default_data["feasible_edges"] > 0
    assert default_data["solve_time_ms"] < 2000.0
    assert default_data["total_assigned"] + default_data["total_unassigned"] == 500
    assert len(default_data["assignments"]) == default_data["total_assigned"]
    assert len(default_data["unassigned"]) == default_data["total_unassigned"]

    sample = default_data["assignments"][0]
    assert {
        "volunteer_id",
        "request_id",
        "slot_start",
        "slot_index",
        "wave",
        "total_score",
        "distance_score",
        "freshness_score",
        "capacity_score",
        "urgency_score",
        "distance_km",
        "minutes_to_deadline",
    } <= set(sample.keys())
    assert sample["wave"] == sample["slot_index"] + 1
    assert len(sample["runner_ups"]) <= 2

    # Custom weights + dataset_as_is scenario
    as_is_resp = client.post(
        "/assignments",
        json={
            "weights": {"distance": 0.7, "freshness": 0.2, "capacity": 0.1, "urgency": 0.0},
            "scenario": {"mode": "dataset_as_is", "slot_minutes": 60},
        },
    )
    assert as_is_resp.status_code == 200
    as_is_data = as_is_resp.json()
    assert as_is_data["run_id"] != default_data["run_id"]
    assert as_is_data["scenario"]["mode"] == "dataset_as_is"
    assert as_is_data["scenario"]["simulated"] is False
    assert as_is_data["total_slots"] == 8
    assert as_is_data["weights"]["urgency"] == 0.0

    # /orders with dataset_as_is run_id echoes non-simulated fields
    orders_as_is = client.get(f"/orders?page=1&page_size=5&run_id={as_is_data['run_id']}")
    assert orders_as_is.status_code == 200
    assert all(item["simulated"] is False for item in orders_as_is.json()["items"])

    # Restore default run as latest
    assert client.post("/assignments").status_code == 200


def test_priority_mode_roundtrip_and_distinct_run_ids() -> None:
    strict_default = client.post("/assignments")
    assert strict_default.status_code == 200
    s_data = strict_default.json()
    assert s_data["priority_mode"] == "strict"
    assert s_data["weights"] == {
        "distance": 0.9,
        "freshness": 0.1,
        "capacity": 0.0,
        "urgency": 0.0,
    }

    # Explicit same weights with balanced mode must yield a distinct run_id and echo priority_mode
    balanced_same_w = client.post(
        "/assignments",
        json={
            "priority_mode": "balanced",
            "weights": {"distance": 1.0, "freshness": 0.0, "capacity": 0.0, "urgency": 0.0},
        },
    )
    assert balanced_same_w.status_code == 200
    b_data = balanced_same_w.json()
    assert b_data["priority_mode"] == "balanced"
    assert b_data["run_id"] != s_data["run_id"]

    # Balanced default weights (when weights omitted) returns tuned urgency=0.45
    balanced_default = client.post("/assignments", json={"priority_mode": "balanced"})
    assert balanced_default.status_code == 200
    assert balanced_default.json()["weights"]["urgency"] == pytest.approx(0.45)

    m_resp = client.get(f"/metrics?run_id={s_data['run_id']}")
    assert m_resp.status_code == 200
    m_json = m_resp.json()
    assert m_json["priority_mode"] == "strict"
    assert 0.0 < m_json["mean_capacity_utilisation"] <= 1.0

    bad_mode = client.post("/assignments", json={"priority_mode": "invalid"})
    assert bad_mode.status_code == 422

    # Restore strict default as latest
    assert client.post("/assignments").status_code == 200


def test_post_assignments_invalid_weights_or_scenario_returns_422() -> None:
    bad_weights = client.post(
        "/assignments",
        json={"weights": {"distance": 0.0, "freshness": 0.0, "capacity": 0.0, "urgency": 0.0}},
    )
    assert bad_weights.status_code == 422

    bad_scenario = client.post(
        "/assignments",
        json={"scenario": {"day_start": "17:00", "day_end": "09:00"}},
    )
    assert bad_scenario.status_code == 422


def test_explain_assignment_unassigned_caching_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assign_data = client.post("/assignments").json()
    first_assigned_id = assign_data["assignments"][0]["request_id"]
    first_unassigned_id = assign_data["unassigned"][0]["request_id"]
    run_id = assign_data["run_id"]

    # 1. Assigned order explanation
    resp = client.get(f"/assignments/{first_assigned_id}/explain?run_id={run_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == run_id
    assert data["request_id"] == first_assigned_id
    assert data["status"] == "assigned"
    assert data["chosen"]["volunteer_id"] >= 1
    assert {"distance", "freshness", "capacity", "urgency"} == set(
        data["chosen"]["contributions"].keys()
    )
    assert len(data["alternatives"]) == 3
    for idx, alt in enumerate(data["alternatives"]):
        assert alt["rank"] == idx + 2
        assert alt["feasible"] is True
        assert alt["counterfactual"] is not None
        assert alt["counterfactual"]["opportunity_cost_score"] >= 0.0
    assert data["displaced_by"] == []
    assert data["summary"]

    # 2. Cached lookup by (run_id, order_id) avoids re-solving
    import app.main as main_mod

    def _fail_if_called(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Expected cached explanation to be returned without recomputing")

    monkeypatch.setattr(main_mod, "build_order_explanation", _fail_if_called)
    cached_resp = client.get(f"/assignments/{first_assigned_id}/explain?run_id={run_id}")
    assert cached_resp.status_code == 200
    assert cached_resp.json()["summary"] == data["summary"]
    monkeypatch.undo()

    # 3. Unassigned order explanation returns displaced_by slot-holders
    unassigned_resp = client.get(f"/assignments/{first_unassigned_id}/explain?run_id={run_id}")
    assert unassigned_resp.status_code == 200
    u_data = unassigned_resp.json()
    assert u_data["status"] == "unassigned"
    assert u_data["reason_code"] in {"outcompeted", "no_feasible_slot"}
    assert u_data["chosen"] is None
    assert 1 <= len(u_data["displaced_by"]) <= 3
    assert {"request_id", "perishable", "total_score"} <= set(u_data["displaced_by"][0].keys())

    # 4. Missing order or missing run_id surfaces clean 404 JSON error
    missing_order = client.get(f"/assignments/999999/explain?run_id={run_id}")
    assert missing_order.status_code == 404
    assert "detail" in missing_order.json()

    missing_run = client.get(f"/assignments/{first_assigned_id}/explain?run_id=doesnotexist")
    assert missing_run.status_code == 404
    assert "detail" in missing_run.json()


def test_metrics_endpoint_and_run_cache_lru_eviction() -> None:
    first_run = client.post(
        "/assignments",
        json={"weights": {"distance": 1.0, "freshness": 0.0, "capacity": 0.0, "urgency": 0.0}},
    ).json()
    first_run_id = first_run["run_id"]

    # Query metrics for default or explicit run_id
    metrics_resp = client.get(f"/metrics?run_id={first_run_id}")
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["run_id"] == first_run_id
    assert m["simulated"] is True
    assert 0.0 < m["served_pct"] <= 100.0
    assert 0.0 <= m["perishable_served_pct"] <= 100.0
    assert m["perishable_spoiled_count"] >= 0
    assert 0.0 <= m["mean_freshness_at_pickup"] <= 1.0
    assert m["mean_volunteer_km"] > 0.0
    assert m["total_km"] > 0.0
    assert 0.0 < m["slot_utilisation"] <= 1.0
    assert 0.0 <= m["load_gini"] < 1.0
    assert m["assigned_orders"] + m["unassigned_orders"] == 500
    assert set(m["best_baselines"].keys()) == {
        "perishable_served_pct",
        "perishable_spoiled_count",
        "served_pct",
        "mean_volunteer_km",
        "slot_utilisation",
        "mean_freshness_at_pickup",
    }

    # Push 32 more distinct runs so the 32-entry LRU evicts first_run_id.
    run_ids: list[str] = []
    for i in range(1, 33):
        r = client.post(
            "/assignments",
            json={
                "weights": {
                    "distance": 0.5,
                    "freshness": 0.1 + i * 0.01,
                    "capacity": 0.2,
                    "urgency": 0.2,
                }
            },
        )
        assert r.status_code == 200
        run_ids.append(r.json()["run_id"])

    # Evicted run returns 404, while all 32 latest runs remain cached.
    assert client.get(f"/metrics?run_id={first_run_id}").status_code == 404
    assert client.get(f"/metrics?run_id={run_ids[0]}").status_code == 200
    assert client.get(f"/metrics?run_id={run_ids[-1]}").status_code == 200

    # Restore default run as latest
    assert client.post("/assignments").status_code == 200


def test_cors_and_openapi_docs() -> None:
    cors_resp = client.options(
        "/orders",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert cors_resp.status_code == 200
    assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200

    schema_resp = client.get("/openapi.json")
    assert schema_resp.status_code == 200
    paths = schema_resp.json()["paths"]
    for route in (
        "/orders",
        "/volunteers",
        "/assignments",
        "/assignments/{order_id}/explain",
        "/metrics",
        "/evaluation/baselines",
        "/evaluation/sweep",
        "/evaluation/supply",
        "/evaluation/ablation",
        "/evaluation/live",
    ):
        assert route in paths
        for method_spec in paths[route].values():
            assert method_spec.get("summary")
            assert method_spec.get("description")


def test_evaluation_endpoints_serve_cached_json_and_live() -> None:
    baselines = client.get("/evaluation/baselines")
    assert baselines.status_code == 200
    b_data = baselines.json()
    assert b_data["num_seeds"] == 30
    assert "slot_lsa_strict" in b_data["methods"]
    assert "slot_lsa_soft" in b_data["methods"]
    assert "edf_basic" in b_data["methods"]
    assert "priority_greedy" in b_data["methods"]
    assert "rounds_hungarian_soft" in b_data["methods"]
    for hidden in (
        "pure_distance_optimum",
        "perishable_upper_bound",
        "slot_lsa_strict_balanced",
        "slot_lsa_strict_shortest",
    ):
        assert hidden not in b_data["methods"]

    sweep = client.get("/evaluation/sweep")
    assert sweep.status_code == 200
    s_data = sweep.json()
    assert s_data["num_seeds"] == 30
    assert len(s_data["points"]) == 14
    assert s_data["strict_reference"]["method"] == "slot_lsa_strict"

    supply = client.get("/evaluation/supply")
    assert supply.status_code == 200
    sup_data = supply.json()
    assert sup_data["num_seeds"] == 30
    assert sup_data["slot_lengths"] == [15, 20, 30, 45, 60]
    for hidden in (
        "pure_distance_optimum",
        "perishable_upper_bound",
        "slot_lsa_strict_balanced",
        "slot_lsa_strict_shortest",
    ):
        assert hidden not in sup_data["results"][0]["methods"]

    ablation = client.get("/evaluation/ablation")
    assert ablation.status_code == 200
    assert len(ablation.json()["variants"]) == 5

    live = client.get("/evaluation/live")
    assert live.status_code == 200
    assert set(live.json()["policies"].keys()) == {
        "fifo",
        "nearest_greedy",
        "edf_basic",
        "priority_greedy",
        "random",
        "rounds_hungarian",
        "rounds_hungarian_soft",
        "slot_lsa",
    }
    for hidden in (
        "pure_distance_optimum",
        "perishable_upper_bound",
        "slot_lsa_strict_balanced",
        "slot_lsa_strict_shortest",
    ):
        assert hidden not in live.json()["policies"]


def test_api_serves_from_tmp_dir_with_only_raw_csvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tmp_raw = tmp_path / "raw"
    tmp_clean = tmp_path / "clean"
    tmp_raw.mkdir()

    for filename in ("foodgo-orders.csv", "foodgo-volunteers.csv"):
        shutil.copy2(cleaning.RAW_DATA_DIR / filename, tmp_raw / filename)

    monkeypatch.setattr(cleaning, "RAW_DATA_DIR", tmp_raw)
    monkeypatch.setattr(cleaning, "CLEAN_DATA_DIR", tmp_clean)

    saved_state = dict(app.state._state)
    app.state._state.clear()
    try:
        with caplog.at_level(logging.WARNING, logger="app.main"):
            orders_resp = client.get("/orders?page=1&page_size=500")
            metrics_resp = client.get("/metrics")

        assert orders_resp.status_code == 200
        orders_data = orders_resp.json()
        assert orders_data["total"] == 500
        assert len(orders_data["items"]) == 500

        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["total_orders"] == 500

        assert (tmp_clean / "orders.parquet").exists()
        assert (tmp_clean / "volunteers.parquet").exists()
        assert len(caplog.records) == 1
        assert "cleaning pipeline" in caplog.records[0].message

        # Subsequent cache reload should read generated Parquet without re-running cleaning.
        caplog.clear()
        app.state._state.pop("orders_df", None)
        app.state._state.pop("volunteers_df", None)
        app.state._state.pop("run_cache", None)
        with caplog.at_level(logging.WARNING, logger="app.main"):
            second_resp = client.get("/orders?page=1&page_size=10")
        assert second_resp.status_code == 200
        assert len(caplog.records) == 0
    finally:
        app.state._state.clear()
        app.state._state.update(saved_state)

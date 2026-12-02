"""Integration tests for FastAPI endpoints, CORS, OpenAPI docs, and explanations."""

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
    assert {"request_id", "pickup_earliest", "urgency_score"} <= set(first.keys())

    perishable_resp = client.get("/orders?page=1&page_size=200&perishable=true")
    assert perishable_resp.status_code == 200
    perishable_data = perishable_resp.json()
    assert perishable_data["total"] == 89
    assert all(item["perishable"] is True for item in perishable_data["items"])


def test_list_volunteers_paginated() -> None:
    resp = client.get("/volunteers?page=2&page_size=15")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 50
    assert data["page"] == 2
    assert len(data["items"]) == 15
    assert isinstance(data["items"][0]["availability"], list)
    assert {"start", "end"} <= set(data["items"][0]["availability"][0].keys())


def test_post_assignments_default_and_custom_weights() -> None:
    # Default weights (no body)
    default_resp = client.post("/assignments")
    assert default_resp.status_code == 200
    default_data = default_resp.json()
    assert default_data["total_assigned"] == 500
    assert default_data["rounds_executed"] == 10
    assert default_data["unassigned_request_ids"] == []
    sample = default_data["assignments"][0]
    assert {"total_score", "distance_score", "time_fit_score", "capacity_score", "urgency_score"} <= set(
        sample.keys()
    )
    assert len(sample["runner_ups"]) == 2

    # Custom weights + single round
    custom_resp = client.post(
        "/assignments",
        json={
            "weights": {"distance": 0.7, "time_fit": 0.2, "capacity": 0.1, "urgency": 0.0},
            "max_rounds": 1,
        },
    )
    assert custom_resp.status_code == 200
    custom_data = custom_resp.json()
    assert custom_data["rounds_executed"] == 1
    assert custom_data["total_assigned"] == 50
    assert len(custom_data["unassigned_request_ids"]) == 450
    assert custom_data["weights"]["urgency"] == 0.0

    # Restore full default assignment for subsequent tests
    restore_resp = client.post("/assignments")
    assert restore_resp.status_code == 200


def test_post_assignments_invalid_weights_returns_422() -> None:
    resp = client.post(
        "/assignments",
        json={"weights": {"distance": 0.0, "time_fit": 0.0, "capacity": 0.0, "urgency": 0.0}},
    )
    assert resp.status_code == 422


def test_explain_assignment_and_not_found() -> None:
    client.post("/assignments")
    resp = client.get("/assignments/342/explain")
    assert resp.status_code == 200
    data = resp.json()
    assert data["request_id"] == 342
    assert data["chosen"]["volunteer_id"] >= 1
    assert len(data["runner_ups"]) == 2
    for idx, runner_up in enumerate(data["runner_ups"]):
        assert runner_up["rank"] == idx + 2
        assert f"Volunteer V{runner_up['volunteer_id']} ranked" in runner_up["reason"]

    missing = client.get("/assignments/999999/explain")
    assert missing.status_code == 404


def test_metrics_endpoint() -> None:
    client.post("/assignments")
    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["pct_orders_assigned"] == 100.0
    assert 0.0 <= data["avg_distance_score"] <= 1.0
    assert data["pct_perishable_within_pickup_window"] == 100.0
    assert data["volunteer_utilization_rate"] == 100.0
    assert 0.0 < data["avg_capacity_utilization_pct"] <= 100.0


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
    ):
        assert route in paths
        for method_spec in paths[route].values():
            assert method_spec.get("summary")
            assert method_spec.get("description")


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
        with caplog.at_level(logging.WARNING, logger="app.main"):
            second_resp = client.get("/orders?page=1&page_size=10")
        assert second_resp.status_code == 200
        assert len(caplog.records) == 0
    finally:
        app.state._state.clear()
        app.state._state.update(saved_state)

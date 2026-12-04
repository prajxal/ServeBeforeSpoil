"""Tests for Tableau CSV export row counts, columns, and ISO time formatting."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from app.engine.export import export_tableau_csvs


def test_export_tableau_csvs_counts_and_schema(tmp_path: Path) -> None:
    counts = export_tableau_csvs(out_dir=tmp_path)
    assert counts == {
        "orders_assignments.csv": 500,
        "volunteers.csv": 50,
        "slot_grid.csv": 800,
        "route_lines.csv": 987,
        "baseline_comparison.csv": 186,
        "urgency_sweep.csv": 14,
        "supply_sweep.csv": 70,
        "ablation.csv": 5,
    }

    orders_df = pd.read_csv(tmp_path / "orders_assignments.csv")
    assert set(orders_df["status"]) == {"assigned", "unassigned"}
    assert orders_df["simulated"].all()
    assert re.match(r"^\d{2}:\d{2}:\d{2}$", str(orders_df.loc[0, "ready_time"]))

    route_df = pd.read_csv(tmp_path / "route_lines.csv")
    assert set(route_df["point_order"]) == {1, 2, 3}
    assert set(route_df["point_role"]) == {"volunteer_start", "pickup", "dropoff"}

    grid_df = pd.read_csv(tmp_path / "slot_grid.csv")
    assert set(grid_df["slot_status"]) == {
        "assigned_perishable",
        "assigned_standard",
        "idle",
        "out_of_shift",
    }

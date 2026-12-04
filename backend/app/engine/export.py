"""Export tidy Tableau-ready CSV datasets from the solved default scenario and evaluation suite."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from app.engine.assignment import solve_slot_assignment
from app.engine.cleaning import CLEAN_DATA_DIR, load_clean_data
from app.engine.evaluation import KPI_KEYS, METHOD_CONFIGS, run_evaluation_suite
from app.engine.scenario import (
    ScenarioConfig,
    build_scenario,
    build_slot_grid,
    is_volunteer_available_for_slot,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXPORT_DIR = REPO_ROOT / "docs" / "tableau" / "data"


def _iso_time(val: dt.time | None) -> str:
    return val.isoformat() if val is not None else ""


def _load_or_build_evaluation(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> dict[str, Any]:
    eval_path = CLEAN_DATA_DIR / "evaluation.json"
    if eval_path.exists():
        return json.loads(eval_path.read_text(encoding="utf-8"))
    return run_evaluation_suite(base_orders, base_vols)


def export_tableau_csvs(out_dir: Path = DEFAULT_EXPORT_DIR) -> dict[str, int]:
    """Write all 8 tidy Tableau CSV files into out_dir and return {filename: row_count}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_orders, base_vols = load_clean_data()
    cfg = ScenarioConfig()
    scen_orders, scen_vols = build_scenario(base_orders, base_vols, cfg)
    result = solve_slot_assignment(
        scen_vols,
        scen_orders,
        weights=METHOD_CONFIGS["slot_lsa_strict"].weights,
        scenario_cfg=cfg,
        priority_mode="strict",
    )
    evaluation = _load_or_build_evaluation(base_orders, base_vols)

    assign_by_req = {a.request_id: a for a in result.assignments}
    reason_by_req = {u.request_id: u.reason for u in result.unassigned}
    order_by_req = {
        int(row.request_id): row for row in scen_orders.itertuples(index=False)
    }
    vol_by_id = {
        int(row.volunteer_id): row for row in scen_vols.itertuples(index=False)
    }

    # 1. orders_assignments.csv
    orders_rows: list[dict[str, Any]] = []
    for row in scen_orders.itertuples(index=False):
        req_id = int(row.request_id)
        assigned = assign_by_req.get(req_id)
        orders_rows.append(
            {
                "request_id": req_id,
                "quantity": int(row.quantity),
                "perishable": bool(row.perishable),
                "pickup_lat": float(row.pickup_lat),
                "pickup_lon": float(row.pickup_lon),
                "pickup_earliest": _iso_time(row.pickup_earliest),
                "pickup_latest": _iso_time(row.pickup_latest),
                "dropoff_lat": float(row.dropoff_lat),
                "dropoff_lon": float(row.dropoff_lon),
                "dropoff_earliest": _iso_time(row.dropoff_earliest),
                "dropoff_latest": _iso_time(row.dropoff_latest),
                "scenario_id": cfg.scenario_id,
                "simulated": bool(row.simulated),
                "ready_time": _iso_time(row.ready_time),
                "spoil_deadline": _iso_time(row.spoil_deadline),
                "shelf_life_min": "" if pd.isna(row.shelf_life_min) else int(row.shelf_life_min),
                "urgency_score": float(row.urgency_score),
                "status": "assigned" if assigned is not None else "unassigned",
                "volunteer_id": assigned.volunteer_id if assigned is not None else "",
                "slot_index": assigned.slot_index if assigned is not None else "",
                "wave": assigned.wave if assigned is not None else "",
                "slot_start": _iso_time(assigned.slot_start) if assigned is not None else "",
                "slot_end": _iso_time(assigned.slot_end) if assigned is not None else "",
                "minutes_to_deadline": (
                    assigned.minutes_to_deadline if assigned is not None else ""
                ),
                "distance_km": assigned.distance_km if assigned is not None else "",
                "total_score": assigned.total_score if assigned is not None else "",
                "distance_score": assigned.distance_score if assigned is not None else "",
                "freshness_score": assigned.freshness_score if assigned is not None else "",
                "capacity_score": assigned.capacity_score if assigned is not None else "",
                "reason": "" if assigned is not None else reason_by_req.get(req_id, ""),
            }
        )

    # 2. volunteers.csv
    slots = build_slot_grid(cfg.day_start, cfg.day_end, cfg.slot_minutes)
    vol_assigned_counts = Counter(a.volunteer_id for a in result.assignments)
    vol_total_km: dict[int, float] = Counter()
    for a in result.assignments:
        vol_total_km[a.volunteer_id] += a.distance_km

    vol_rows: list[dict[str, Any]] = []
    for v_row in scen_vols.itertuples(index=False):
        vid = int(v_row.volunteer_id)
        avail_slots_count = sum(
            1
            for s_start, s_end in slots
            if is_volunteer_available_for_slot(v_row.availability, s_start, s_end)
        )
        shift_starts = [s for s, _ in v_row.availability]
        shift_ends = [e for _, e in v_row.availability]
        vol_rows.append(
            {
                "volunteer_id": vid,
                "capacity": int(v_row.capacity),
                "start_lat": float(v_row.start_lat),
                "start_lon": float(v_row.start_lon),
                "end_lat": float(v_row.end_lat),
                "end_lon": float(v_row.end_lon),
                "shift_start": _iso_time(min(shift_starts)) if shift_starts else "",
                "shift_end": _iso_time(max(shift_ends)) if shift_ends else "",
                "availability_windows": ";".join(
                    f"{_iso_time(s)}-{_iso_time(e)}" for s, e in v_row.availability
                ),
                "available_slots_count": avail_slots_count,
                "assigned_orders_count": vol_assigned_counts.get(vid, 0),
                "total_route_km": round(vol_total_km.get(vid, 0.0), 4),
            }
        )

    # 3. slot_grid.csv (volunteer x slot including idle and out-of-shift)
    assign_by_vs = {(a.volunteer_id, a.slot_index): a for a in result.assignments}
    slot_grid_rows: list[dict[str, Any]] = []
    for v_row in scen_vols.itertuples(index=False):
        vid = int(v_row.volunteer_id)
        for s_idx, (s_start, s_end) in enumerate(slots):
            in_shift = is_volunteer_available_for_slot(v_row.availability, s_start, s_end)
            assigned = assign_by_vs.get((vid, s_idx))
            if not in_shift:
                slot_status = "out_of_shift"
                req_id_val: int | str = ""
                perish_val: bool | str = ""
                score_val: float | str = ""
                mtd_val: int | str = ""
            elif assigned is None:
                slot_status = "idle"
                req_id_val = ""
                perish_val = ""
                score_val = ""
                mtd_val = ""
            else:
                order = order_by_req[assigned.request_id]
                is_p = bool(order.perishable)
                slot_status = "assigned_perishable" if is_p else "assigned_standard"
                req_id_val = assigned.request_id
                perish_val = is_p
                score_val = assigned.total_score
                mtd_val = assigned.minutes_to_deadline

            slot_grid_rows.append(
                {
                    "volunteer_id": vid,
                    "slot_index": s_idx,
                    "wave": s_idx + 1,
                    "slot_start": _iso_time(s_start),
                    "slot_end": _iso_time(s_end),
                    "in_shift": in_shift,
                    "slot_status": slot_status,
                    "request_id": req_id_val,
                    "perishable": perish_val,
                    "total_score": score_val,
                    "minutes_to_deadline": mtd_val,
                }
            )

    # 4. route_lines.csv (point_order 1 = volunteer start, 2 = pickup, 3 = dropoff)
    route_rows: list[dict[str, Any]] = []
    for a in result.assignments:
        vol = vol_by_id[a.volunteer_id]
        order = order_by_req[a.request_id]
        points = (
            (1, "volunteer_start", float(vol.start_lat), float(vol.start_lon)),
            (2, "pickup", float(order.pickup_lat), float(order.pickup_lon)),
            (3, "dropoff", float(order.dropoff_lat), float(order.dropoff_lon)),
        )
        for p_order, p_role, lat, lon in points:
            route_rows.append(
                {
                    "request_id": a.request_id,
                    "volunteer_id": a.volunteer_id,
                    "slot_index": a.slot_index,
                    "wave": a.wave,
                    "slot_start": _iso_time(a.slot_start),
                    "perishable": bool(order.perishable),
                    "point_order": p_order,
                    "point_role": p_role,
                    "lat": lat,
                    "lon": lon,
                    "distance_km": a.distance_km,
                    "total_score": a.total_score,
                }
            )

    # 5. baseline_comparison.csv
    baselines_data = evaluation["baselines"]
    baseline_rows: list[dict[str, Any]] = []
    for method, kpi_map in baselines_data["methods"].items():
        for kpi_name, stat in kpi_map.items():
            baseline_rows.append(
                {
                    "method": method,
                    "kpi": kpi_name,
                    "mean": stat["mean"],
                    "std": stat["std"],
                    "ci_half_width": stat["ci_half_width"],
                    "ci_low": stat["ci_low"],
                    "ci_high": stat["ci_high"],
                    "num_seeds": baselines_data["num_seeds"],
                    "simulated": baselines_data["simulated"],
                }
            )

    # 6. urgency_sweep.csv
    sweep_data = evaluation["sweep"]
    sweep_rows: list[dict[str, Any]] = []
    for pt in sweep_data["points"]:
        w = pt["weights"]
        sweep_rows.append(
            {
                "urgency_weight": pt["urgency_weight"],
                "distance_weight": w["distance"],
                "freshness_weight": w["freshness"],
                "capacity_weight": w["capacity"],
                "perishable_spoiled_count": pt["perishable_spoiled_count"],
                "perishable_served_pct": pt["perishable_served_pct"],
                "served_pct": pt["served_pct"],
                "mean_volunteer_km": pt["mean_volunteer_km"],
                "total_km": pt["total_km"],
                "mean_freshness_at_pickup": pt["mean_freshness_at_pickup"],
                "mean_capacity_utilisation": pt.get("mean_capacity_utilisation", ""),
                "num_seeds": sweep_data["num_seeds"],
                "simulated": sweep_data["simulated"],
            }
        )

    # 7. supply_sweep.csv
    supply_data = evaluation["supply"]
    supply_rows: list[dict[str, Any]] = []
    for row in supply_data["results"]:
        for method, kpi_map in row["methods"].items():
            entry: dict[str, Any] = {
                "slot_minutes": row["slot_minutes"],
                "total_slots": row["total_slots"],
                "available_slots": row["available_slots"],
                "method": method,
            }
            for kpi_key in KPI_KEYS:
                stat = kpi_map.get(kpi_key)
                entry[kpi_key] = stat["mean"] if isinstance(stat, dict) else stat
            entry["num_seeds"] = supply_data["num_seeds"]
            entry["simulated"] = supply_data["simulated"]
            supply_rows.append(entry)

    # 8. ablation.csv
    ablation_data = evaluation["ablation"]
    ablation_rows: list[dict[str, Any]] = []
    for var in ablation_data["variants"]:
        w = var["weights"]
        k = var["kpis"]
        d = var["delta_vs_default"]
        entry = {
            "variant": var["variant"],
            "distance_weight": w["distance"],
            "freshness_weight": w["freshness"],
            "capacity_weight": w["capacity"],
            "urgency_weight": w["urgency"],
        }
        for kpi_key in KPI_KEYS:
            stat = k[kpi_key]
            entry[kpi_key] = stat["mean"] if isinstance(stat, dict) else stat
        sp_delta = d["perishable_spoiled_count"]
        km_delta = d["mean_volunteer_km"]
        entry["delta_spoiled_vs_default"] = (
            sp_delta["mean"] if isinstance(sp_delta, dict) else sp_delta
        )
        entry["delta_km_vs_default"] = (
            km_delta["mean"] if isinstance(km_delta, dict) else km_delta
        )
        entry["num_seeds"] = ablation_data["num_seeds"]
        entry["simulated"] = ablation_data["simulated"]
        ablation_rows.append(entry)

    tables: dict[str, pd.DataFrame] = {
        "orders_assignments.csv": pd.DataFrame(orders_rows),
        "volunteers.csv": pd.DataFrame(vol_rows),
        "slot_grid.csv": pd.DataFrame(slot_grid_rows),
        "route_lines.csv": pd.DataFrame(route_rows),
        "baseline_comparison.csv": pd.DataFrame(baseline_rows),
        "urgency_sweep.csv": pd.DataFrame(sweep_rows),
        "supply_sweep.csv": pd.DataFrame(supply_rows),
        "ablation.csv": pd.DataFrame(ablation_rows),
    }

    counts: dict[str, int] = {}
    for filename, df in tables.items():
        df.to_csv(out_dir / filename, index=False)
        counts[filename] = int(len(df))
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export tidy Tableau-ready CSVs for ServeBeforeSpoil."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_EXPORT_DIR,
        help="Destination directory for exported CSVs (default: docs/tableau/data).",
    )
    args = parser.parse_args(argv)
    counts = export_tableau_csvs(args.out)
    print(f"Exported {len(counts)} Tableau CSVs to {args.out}:")
    for filename, count in counts.items():
        print(f"  {filename}: {count} rows")


if __name__ == "__main__":
    main()

"""Load, validate, clean, and persist FoodGo orders and volunteers as Parquet."""

from __future__ import annotations

import datetime as dt
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BACKEND_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = BACKEND_DIR / "data" / "raw"
CLEAN_DATA_DIR = BACKEND_DIR / "data" / "clean"
MAX_EXAMPLE_IDS = 10

ORDERS_ARROW_SCHEMA = pa.schema(
    [
        ("request_id", pa.int64()),
        ("quantity", pa.int64()),
        ("perishable", pa.bool_()),
        ("pickup_lat", pa.float64()),
        ("pickup_lon", pa.float64()),
        ("pickup_earliest", pa.time64("us")),
        ("pickup_latest", pa.time64("us")),
        ("dropoff_lat", pa.float64()),
        ("dropoff_lon", pa.float64()),
        ("dropoff_earliest", pa.time64("us")),
        ("dropoff_latest", pa.time64("us")),
        ("urgency_score", pa.float64()),
    ]
)

VOLUNTEERS_ARROW_SCHEMA = pa.schema(
    [
        ("volunteer_id", pa.int64()),
        ("capacity", pa.int64()),
        ("start_lat", pa.float64()),
        ("start_lon", pa.float64()),
        ("end_lat", pa.float64()),
        ("end_lon", pa.float64()),
        (
            "availability",
            pa.list_(
                pa.struct(
                    [
                        ("start", pa.time64("us")),
                        ("end", pa.time64("us")),
                    ]
                )
            ),
        ),
    ]
)


def decode_hhmm_time(value: Any) -> dt.time:
    """Decode an integer HHMM timestamp (e.g. 900 -> 09:00, 1730 -> 17:30) into datetime.time."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Invalid timestamp value: {value!r}")

    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"Non-integral timestamp float: {value!r}")
        int_val = int(value)
    elif isinstance(value, int):
        int_val = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError("Empty timestamp string")
        try:
            int_val = int(stripped)
        except ValueError:
            try:
                parsed_float = float(stripped)
            except ValueError as exc:
                raise ValueError(f"Non-numeric timestamp string: {value!r}") from exc
            if not math.isfinite(parsed_float) or not parsed_float.is_integer():
                raise ValueError(f"Non-integral timestamp string: {value!r}")
            int_val = int(parsed_float)
    else:
        raise ValueError(f"Unsupported timestamp type {type(value).__name__}: {value!r}")

    if int_val < 0:
        raise ValueError(f"Negative timestamp value: {int_val}")

    hour, minute = divmod(int_val, 100)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Timestamp out of 24-hour range (HHMM): {int_val}")

    return dt.time(hour, minute)


def parse_availability(raw: Any) -> list[tuple[dt.time, dt.time]]:
    """Parse a volunteer availability JSON array (e.g. '[[800,1200]]') into (start, end) time tuples."""
    if raw is None or (not isinstance(raw, list) and pd.isna(raw)):
        raise ValueError("Missing availability value")

    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed availability JSON: {raw!r}") from exc
    elif isinstance(raw, list):
        parsed = raw
    else:
        raise ValueError(f"Unsupported availability type {type(raw).__name__}: {raw!r}")

    if not isinstance(parsed, list):
        raise ValueError(f"Availability must be a JSON array, got {type(parsed).__name__}")

    intervals: list[tuple[dt.time, dt.time]] = []
    for entry in parsed:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"Each availability interval must have 2 elements, got: {entry!r}")
        start_time = decode_hhmm_time(entry[0])
        end_time = decode_hhmm_time(entry[1])
        if start_time >= end_time:
            raise ValueError(
                f"Availability start time {start_time} must be earlier than end time {end_time}"
            )
        intervals.append((start_time, end_time))

    return intervals


def _time_to_minutes(t: dt.time) -> int:
    return t.hour * 60 + t.minute


def compute_urgency_score(
    perishable: bool, pickup_earliest: dt.time, pickup_latest: dt.time
) -> float:
    """Compute urgency score: perishable orders rank higher as their pickup window narrows."""
    if not perishable:
        return 0.0
    window_minutes = max(0, _time_to_minutes(pickup_latest) - _time_to_minutes(pickup_earliest))
    return round(1.0 / (1.0 + window_minutes / 60.0), 4)


def _to_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
        return None
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    return None


def _valid_coord(lat: float | None, lon: float | None) -> bool:
    return (
        lat is not None
        and lon is not None
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def _record_issue(
    tracker: dict[str, dict[str, Any]],
    issue_name: str,
    action: str,
    row_id: Any,
) -> None:
    entry = tracker[issue_name]
    entry["action"] = action
    entry["count"] += 1
    if len(entry["example_ids"]) < MAX_EXAMPLE_IDS:
        entry["example_ids"].append(row_id)


def _new_issue_tracker() -> dict[str, dict[str, Any]]:
    return defaultdict(lambda: {"count": 0, "action": "", "example_ids": []})


def clean_orders(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and clean raw order rows, returning (cleaned_df, quality_report_section)."""
    issues = _new_issue_tracker()
    clean_rows: list[dict[str, Any]] = []

    for idx, row in raw_df.iterrows():
        raw_id = row.get("RequestID")
        request_id = _to_int(raw_id)
        log_id = request_id if request_id is not None else f"row_{idx}"
        drop_row = False

        if request_id is None:
            _record_issue(issues, "invalid_request_id", "dropped", log_id)
            drop_row = True

        p_lat = _to_finite_float(row.get("P-Lat"))
        p_lon = _to_finite_float(row.get("P-Lon"))
        d_lat = _to_finite_float(row.get("D-Lat"))
        d_lon = _to_finite_float(row.get("D-Lon"))
        if not (_valid_coord(p_lat, p_lon) and _valid_coord(d_lat, d_lon)):
            _record_issue(issues, "missing_or_invalid_coordinates", "dropped", log_id)
            drop_row = True

        quantity = _to_int(row.get("Quantity"))
        if quantity is None or quantity <= 0:
            _record_issue(issues, "non_positive_quantity", "dropped", log_id)
            drop_row = True

        perishable = _parse_bool(row.get("Perishable"))
        if perishable is None:
            _record_issue(issues, "invalid_perishable_flag", "dropped", log_id)
            drop_row = True

        times: dict[str, dt.time] = {}
        for col in ("P-ET", "P-LT", "D-ET", "D-LT"):
            try:
                times[col] = decode_hhmm_time(row.get(col))
            except ValueError:
                _record_issue(issues, "invalid_timestamp", "dropped", log_id)
                drop_row = True
                break

        if len(times) == 4:
            p_et, p_lt, d_et, d_lt = times["P-ET"], times["P-LT"], times["D-ET"], times["D-LT"]
            if p_lt < p_et or d_lt < d_et:
                _record_issue(issues, "inverted_time_window", "dropped", log_id)
                drop_row = True
            elif d_lt < p_et:
                _record_issue(issues, "dropoff_before_pickup_impossible", "dropped", log_id)
                drop_row = True
            else:
                if d_et < p_et:
                    _record_issue(
                        issues, "dropoff_earliest_before_pickup_earliest", "flagged_kept", log_id
                    )
                if d_lt < p_lt:
                    _record_issue(
                        issues, "dropoff_latest_before_pickup_latest", "flagged_kept", log_id
                    )

        if drop_row:
            continue

        clean_rows.append(
            {
                "request_id": request_id,
                "quantity": quantity,
                "perishable": perishable,
                "pickup_lat": p_lat,
                "pickup_lon": p_lon,
                "pickup_earliest": times["P-ET"],
                "pickup_latest": times["P-LT"],
                "dropoff_lat": d_lat,
                "dropoff_lon": d_lon,
                "dropoff_earliest": times["D-ET"],
                "dropoff_latest": times["D-LT"],
                "urgency_score": compute_urgency_score(
                    bool(perishable), times["P-ET"], times["P-LT"]
                ),
            }
        )

    columns = [field.name for field in ORDERS_ARROW_SCHEMA]
    clean_df = pd.DataFrame(clean_rows, columns=columns)
    report = {
        "raw_count": int(len(raw_df)),
        "clean_count": int(len(clean_df)),
        "dropped_count": int(len(raw_df) - len(clean_df)),
        "issues": dict(issues),
    }
    return clean_df, report


def clean_volunteers(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and clean raw volunteer rows, returning (cleaned_df, quality_report_section)."""
    issues = _new_issue_tracker()
    clean_rows: list[dict[str, Any]] = []

    for idx, row in raw_df.iterrows():
        raw_id = row.get("VolunteerID")
        volunteer_id = _to_int(raw_id)
        log_id = volunteer_id if volunteer_id is not None else f"row_{idx}"
        drop_row = False

        if volunteer_id is None:
            _record_issue(issues, "invalid_volunteer_id", "dropped", log_id)
            drop_row = True

        s_lat = _to_finite_float(row.get("S-Lat"))
        s_lon = _to_finite_float(row.get("S-Lon"))
        e_lat = _to_finite_float(row.get("E-Lat"))
        e_lon = _to_finite_float(row.get("E-Lon"))
        if not (_valid_coord(s_lat, s_lon) and _valid_coord(e_lat, e_lon)):
            _record_issue(issues, "missing_or_invalid_coordinates", "dropped", log_id)
            drop_row = True

        capacity = _to_int(row.get("Capacity"))
        if capacity is None or capacity <= 0:
            _record_issue(issues, "non_positive_capacity", "dropped", log_id)
            drop_row = True

        availability: list[tuple[dt.time, dt.time]] = []
        try:
            availability = parse_availability(row.get("Availability"))
        except ValueError:
            _record_issue(issues, "invalid_availability", "dropped", log_id)
            drop_row = True
        else:
            if not availability:
                _record_issue(issues, "empty_availability", "dropped", log_id)
                drop_row = True

        if drop_row:
            continue

        clean_rows.append(
            {
                "volunteer_id": volunteer_id,
                "capacity": capacity,
                "start_lat": s_lat,
                "start_lon": s_lon,
                "end_lat": e_lat,
                "end_lon": e_lon,
                "availability": availability,
            }
        )

    columns = [field.name for field in VOLUNTEERS_ARROW_SCHEMA]
    clean_df = pd.DataFrame(clean_rows, columns=columns)
    report = {
        "raw_count": int(len(raw_df)),
        "clean_count": int(len(clean_df)),
        "dropped_count": int(len(raw_df) - len(clean_df)),
        "issues": dict(issues),
    }
    return clean_df, report


def _write_orders_parquet(df: pd.DataFrame, path: Path) -> None:
    table = pa.Table.from_pandas(df, schema=ORDERS_ARROW_SCHEMA, preserve_index=False)
    pq.write_table(table, path)


def _write_volunteers_parquet(df: pd.DataFrame, path: Path) -> None:
    serializable = df.copy()
    serializable["availability"] = serializable["availability"].map(
        lambda intervals: [{"start": start, "end": end} for start, end in intervals]
    )
    table = pa.Table.from_pandas(
        serializable, schema=VOLUNTEERS_ARROW_SCHEMA, preserve_index=False
    )
    pq.write_table(table, path)


def load_clean_data(clean_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned orders and volunteers Parquet files, restoring Python tuple availability."""
    target_dir = clean_dir if clean_dir is not None else CLEAN_DATA_DIR
    orders_df = pd.read_parquet(target_dir / "orders.parquet")
    volunteers_df = pd.read_parquet(target_dir / "volunteers.parquet")
    volunteers_df["availability"] = volunteers_df["availability"].map(
        lambda intervals: [(item["start"], item["end"]) for item in intervals]
    )
    return orders_df, volunteers_df


def _resolve_raw_csv(raw_dir: Path, filename: str) -> Path:
    direct = raw_dir / filename
    if direct.exists():
        return direct
    matches = sorted(raw_dir.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {raw_dir}")
    return matches[0]


def run_cleaning_pipeline(
    raw_dir: Path | None = None, clean_dir: Path | None = None
) -> dict[str, Any]:
    """Run the full raw-to-clean pipeline and write Parquet files + quality report."""
    resolved_raw = raw_dir if raw_dir is not None else RAW_DATA_DIR
    resolved_clean = clean_dir if clean_dir is not None else CLEAN_DATA_DIR

    orders_csv = _resolve_raw_csv(resolved_raw, "foodgo-orders.csv")
    volunteers_csv = _resolve_raw_csv(resolved_raw, "foodgo-volunteers.csv")

    raw_orders = pd.read_csv(orders_csv)
    raw_volunteers = pd.read_csv(volunteers_csv)

    orders_df, orders_report = clean_orders(raw_orders)
    volunteers_df, volunteers_report = clean_volunteers(raw_volunteers)

    resolved_clean.mkdir(parents=True, exist_ok=True)
    _write_orders_parquet(orders_df, resolved_clean / "orders.parquet")
    _write_volunteers_parquet(volunteers_df, resolved_clean / "volunteers.parquet")

    quality_report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "orders": orders_report,
        "volunteers": volunteers_report,
    }
    report_path = resolved_clean / "data_quality_report.json"
    report_path.write_text(json.dumps(quality_report, indent=2) + "\n", encoding="utf-8")
    return quality_report


def main() -> None:
    report = run_cleaning_pipeline()
    print(
        f"Cleaned orders: {report['orders']['clean_count']}/{report['orders']['raw_count']} "
        f"(dropped {report['orders']['dropped_count']})"
    )
    print(
        f"Cleaned volunteers: {report['volunteers']['clean_count']}/"
        f"{report['volunteers']['raw_count']} (dropped {report['volunteers']['dropped_count']})"
    )
    print(f"Wrote Parquet outputs and quality report to {CLEAN_DATA_DIR}")


if __name__ == "__main__":
    main()

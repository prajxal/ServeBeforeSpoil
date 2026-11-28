"""Print exploratory data analysis summary statistics from the cleaned Parquet files."""

from __future__ import annotations

import datetime as dt
from collections import Counter

from app.engine.cleaning import CLEAN_DATA_DIR, load_clean_data, run_cleaning_pipeline


def _to_minutes(t: dt.time) -> int:
    return t.hour * 60 + t.minute


def _overlap_minutes(
    a_start: dt.time, a_end: dt.time, b_start: dt.time, b_end: dt.time
) -> int:
    start = max(_to_minutes(a_start), _to_minutes(b_start))
    end = min(_to_minutes(a_end), _to_minutes(b_end))
    return max(0, end - start)


def _format_bucket(minutes: int) -> str:
    if minutes == 0:
        return "0h (no overlap)"
    if minutes <= 120:
        return "(0h, 2h]"
    if minutes <= 240:
        return "(2h, 4h]"
    if minutes <= 360:
        return "(4h, 6h]"
    return "> 6h"


def print_eda_summary() -> None:
    """Load clean Parquet datasets (running cleaning first if needed) and print paper stats."""
    orders_path = CLEAN_DATA_DIR / "orders.parquet"
    volunteers_path = CLEAN_DATA_DIR / "volunteers.parquet"
    if not (orders_path.exists() and volunteers_path.exists()):
        run_cleaning_pipeline()

    orders_df, volunteers_df = load_clean_data()
    total_orders = len(orders_df)
    total_vols = len(volunteers_df)

    print("=== ServeBeforeSpoil Dataset Summary ===")
    print(f"Orders: {total_orders} | Volunteers: {total_vols}\n")

    print("1. Order Count by Perishability")
    perish_counts = orders_df["perishable"].value_counts()
    for is_perishable in (True, False):
        count = int(perish_counts.get(is_perishable, 0))
        pct = (count / total_orders * 100.0) if total_orders else 0.0
        subset = orders_df[orders_df["perishable"] == is_perishable]["urgency_score"]
        mean_urg = float(subset.mean()) if len(subset) else 0.0
        label = "Perishable" if is_perishable else "Non-perishable"
        print(f"  {label:<15}: {count:>4} ({pct:5.1f}%) | mean urgency_score={mean_urg:.4f}")

    print("\n2. Order Quantity Distribution")
    qty_counts = orders_df["quantity"].value_counts().sort_index()
    for qty, count in qty_counts.items():
        pct = count / total_orders * 100.0
        print(f"  Quantity={int(qty):<2}: {int(count):>4} orders ({pct:5.1f}%)")
    print(
        f"  Total units requested={int(orders_df['quantity'].sum())}, "
        f"mean={orders_df['quantity'].mean():.2f}, median={orders_df['quantity'].median():.1f}"
    )

    print("\n3. Volunteer Capacity Distribution")
    cap_counts = volunteers_df["capacity"].value_counts().sort_index()
    for cap, count in cap_counts.items():
        pct = count / total_vols * 100.0
        print(f"  Capacity={int(cap):<2}: {int(count):>4} volunteers ({pct:5.1f}%)")
    print(
        f"  Total fleet capacity={int(volunteers_df['capacity'].sum())}, "
        f"mean={volunteers_df['capacity'].mean():.2f}, median={volunteers_df['capacity'].median():.1f}"
    )

    print("\n4. Hourly Active Supply vs. Demand Overlap (08:00 - 18:00)")
    for hour in range(8, 18):
        slot_start = dt.time(hour, 0)
        slot_end = dt.time(hour + 1, 0)
        active_orders = sum(
            _overlap_minutes(row.pickup_earliest, row.dropoff_latest, slot_start, slot_end) > 0
            for row in orders_df.itertuples(index=False)
        )
        active_vols = sum(
            any(
                _overlap_minutes(s, e, slot_start, slot_end) > 0
                for s, e in row.availability
            )
            for row in volunteers_df.itertuples(index=False)
        )
        print(
            f"  {hour:02d}:00-{hour + 1:02d}:00 | "
            f"active orders={active_orders:>3} | available volunteers={active_vols:>2}"
        )

    print("\n5. Pairwise Order-Volunteer Time-Window Overlap Histogram")
    bucket_counts: Counter[str] = Counter()
    order_windows = list(
        zip(orders_df["pickup_earliest"], orders_df["dropoff_latest"], strict=True)
    )
    vol_windows = list(volunteers_df["availability"])

    for o_start, o_end in order_windows:
        for intervals in vol_windows:
            overlap = sum(_overlap_minutes(o_start, o_end, v_start, v_end) for v_start, v_end in intervals)
            bucket_counts[_format_bucket(overlap)] += 1

    total_pairs = len(order_windows) * len(vol_windows)
    for bucket in ("0h (no overlap)", "(0h, 2h]", "(2h, 4h]", "(4h, 6h]", "> 6h"):
        count = bucket_counts.get(bucket, 0)
        pct = (count / total_pairs * 100.0) if total_pairs else 0.0
        bar = "#" * int(round(pct / 2.5))
        print(f"  {bucket:<16}: {count:>5} pairs ({pct:5.1f}%) {bar}")


if __name__ == "__main__":
    print_eda_summary()

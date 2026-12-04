"""Scenario generation, discrete slot grid, and hard feasibility constraints."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

ScenarioMode = Literal["simulated", "dataset_as_is"]

DEFAULT_SHELF_LIFE_CHOICES: tuple[int, ...] = (90, 120, 180, 240)
DEFAULT_SHELF_LIFE_PROBS: tuple[float, ...] = (0.25, 0.35, 0.25, 0.15)
READY_STEP_MINUTES = 15

# Disjoint seed splits: tuning happens strictly on TUNING_SEEDS; final evaluation reports TEST_SEEDS.
TUNING_SEEDS: tuple[int, ...] = tuple(range(100, 130))
TEST_SEEDS: tuple[int, ...] = tuple(range(42, 72))


def time_to_minutes(t: dt.time) -> int:
    """Convert a datetime.time to integer minutes since midnight."""
    return t.hour * 60 + t.minute


def minutes_to_time(minutes: int) -> dt.time:
    """Convert integer minutes since midnight [0, 1439] to datetime.time."""
    if not 0 <= minutes < 24 * 60:
        raise ValueError(f"Minutes out of day range [0, 1439]: {minutes}")
    hour, minute = divmod(minutes, 60)
    return dt.time(hour, minute)


def parse_hhmm(value: str | dt.time) -> dt.time:
    """Parse 'HH:MM' or 'HH:MM:SS' strings (or pass through dt.time) into dt.time."""
    if isinstance(value, dt.time):
        return value
    stripped = value.strip()
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            return dt.datetime.strptime(stripped, fmt).time()
        except ValueError:
            continue
    raise ValueError(f"Invalid time format '{value}'; expected HH:MM or HH:MM:SS")


@dataclass(frozen=True)
class ScenarioConfig:
    """Immutable scenario parameters controlling simulated windows, slots, and distance routing."""

    mode: ScenarioMode = "simulated"
    seed: int = 42
    day_start: dt.time = dt.time(9, 0)
    day_end: dt.time = dt.time(17, 0)
    slot_minutes: int = 30
    ready_window: tuple[dt.time, dt.time] = (dt.time(9, 0), dt.time(15, 0))
    shelf_life_choices: tuple[int, ...] = DEFAULT_SHELF_LIFE_CHOICES
    shelf_life_probs: tuple[float, ...] = DEFAULT_SHELF_LIFE_PROBS
    use_end_location: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("simulated", "dataset_as_is"):
            raise ValueError(f"Invalid scenario mode: {self.mode!r}")
        if self.slot_minutes <= 0:
            raise ValueError(f"slot_minutes must be positive, got {self.slot_minutes}")
        if time_to_minutes(self.day_start) >= time_to_minutes(self.day_end):
            raise ValueError(
                f"day_start ({self.day_start}) must be earlier than day_end ({self.day_end})"
            )
        r_start, r_end = self.ready_window
        if time_to_minutes(r_start) > time_to_minutes(r_end):
            raise ValueError(
                f"ready_window start ({r_start}) must be <= end ({r_end})"
            )
        if not self.shelf_life_choices or len(self.shelf_life_choices) != len(
            self.shelf_life_probs
        ):
            raise ValueError("shelf_life_choices and shelf_life_probs must have equal non-zero length")
        if any(choice <= 0 for choice in self.shelf_life_choices):
            raise ValueError("All shelf_life_choices must be positive minutes")
        if any(prob < 0.0 for prob in self.shelf_life_probs):
            raise ValueError("All shelf_life_probs must be non-negative")
        if abs(sum(self.shelf_life_probs) - 1.0) > 1e-6:
            raise ValueError(
                f"shelf_life_probs must sum to 1.0, got {sum(self.shelf_life_probs):.6f}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this config."""
        return {
            "mode": self.mode,
            "seed": self.seed,
            "day_start": self.day_start.strftime("%H:%M"),
            "day_end": self.day_end.strftime("%H:%M"),
            "slot_minutes": self.slot_minutes,
            "ready_window": [
                self.ready_window[0].strftime("%H:%M"),
                self.ready_window[1].strftime("%H:%M"),
            ],
            "shelf_life_choices": list(self.shelf_life_choices),
            "shelf_life_probs": list(self.shelf_life_probs),
            "use_end_location": self.use_end_location,
        }

    @property
    def scenario_id(self) -> str:
        """Stable 12-char SHA-256 hash identifying this exact scenario configuration."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    @property
    def simulated(self) -> bool:
        """Whether this scenario synthesizes ready times and spoilage deadlines."""
        return self.mode == "simulated"


def build_slot_grid(
    day_start: dt.time, day_end: dt.time, slot_minutes: int
) -> list[tuple[dt.time, dt.time]]:
    """Build discrete [slot_start, slot_end) intervals every slot_minutes across the day."""
    start_min = time_to_minutes(day_start)
    end_min = time_to_minutes(day_end)
    slots: list[tuple[dt.time, dt.time]] = []
    cursor = start_min
    while cursor + slot_minutes <= end_min:
        slots.append((minutes_to_time(cursor), minutes_to_time(cursor + slot_minutes)))
        cursor += slot_minutes
    return slots


def _compute_scenario_urgency(perishable: bool, shelf_life_min: int | None) -> float:
    if not perishable or shelf_life_min is None:
        return 0.0
    return round(1.0 / (1.0 + shelf_life_min / 60.0), 4)


def build_scenario(
    orders_df: pd.DataFrame,
    volunteers_df: pd.DataFrame,
    cfg: ScenarioConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return scenario-enriched copies of (orders_df, volunteers_df) without mutating inputs.

    In 'simulated' mode, ready_time and perishable shelf_life_min are drawn deterministically
    using numpy.random.default_rng(cfg.seed) over orders sorted by request_id because the
    raw FoodGo CSVs assign every order an identical 09:00-17:00 window.
    In 'dataset_as_is' mode, all orders use 09:00-17:00 with simulated=False.
    """
    resolved_cfg = cfg if cfg is not None else ScenarioConfig()
    orders_out = (
        orders_df.sort_values("request_id").reset_index(drop=True).copy()
        if not orders_df.empty
        else orders_df.copy()
    )
    vols_out = (
        volunteers_df.sort_values("volunteer_id").reset_index(drop=True).copy()
        if not volunteers_df.empty
        else volunteers_df.copy()
    )

    if orders_out.empty:
        orders_out["ready_time"] = pd.Series(dtype=object)
        orders_out["spoil_deadline"] = pd.Series(dtype=object)
        orders_out["shelf_life_min"] = pd.Series(dtype="Int64")
        orders_out["simulated"] = pd.Series(dtype=bool)
        return orders_out, vols_out

    day_start_min = time_to_minutes(resolved_cfg.day_start)
    day_end_min = time_to_minutes(resolved_cfg.day_end)

    if resolved_cfg.mode == "dataset_as_is":
        full_window_min = max(1, day_end_min - day_start_min)
        ready_times: list[dt.time] = []
        deadlines: list[dt.time] = []
        shelf_lives: list[int | None] = []
        urgencies: list[float] = []
        for row in orders_out.itertuples(index=False):
            p_start = getattr(row, "pickup_earliest", resolved_cfg.day_start)
            p_end = getattr(row, "dropoff_latest", resolved_cfg.day_end)
            ready_times.append(p_start)
            deadlines.append(p_end)
            is_perishable = bool(row.perishable)
            window_min = max(1, time_to_minutes(p_end) - time_to_minutes(p_start))
            s_life = window_min if is_perishable else None
            shelf_lives.append(s_life)
            urgencies.append(_compute_scenario_urgency(is_perishable, s_life))

        orders_out["ready_time"] = ready_times
        orders_out["spoil_deadline"] = deadlines
        orders_out["shelf_life_min"] = pd.array(shelf_lives, dtype="Int64")
        orders_out["urgency_score"] = urgencies
        orders_out["simulated"] = False
        return orders_out, vols_out

    # Simulated mode: draw ready_time and perishable shelf_life_min deterministically.
    rng = np.random.default_rng(resolved_cfg.seed)
    r_start_min = time_to_minutes(resolved_cfg.ready_window[0])
    r_end_min = time_to_minutes(resolved_cfg.ready_window[1])
    ready_grid = np.arange(r_start_min, r_end_min + 1, READY_STEP_MINUTES, dtype=np.int64)
    if ready_grid.size == 0:
        ready_grid = np.array([r_start_min], dtype=np.int64)

    n_orders = len(orders_out)
    sampled_ready_mins = rng.choice(ready_grid, size=n_orders, replace=True)

    choices = np.array(resolved_cfg.shelf_life_choices, dtype=np.int64)
    probs = np.array(resolved_cfg.shelf_life_probs, dtype=np.float64)

    ready_times = []
    deadlines = []
    shelf_lives = []
    urgencies = []

    for idx, row in enumerate(orders_out.itertuples(index=False)):
        ready_min = int(sampled_ready_mins[idx])
        ready_times.append(minutes_to_time(ready_min))
        is_perishable = bool(row.perishable)
        if is_perishable:
            life_min = int(rng.choice(choices, p=probs))
            deadline_min = min(day_end_min, ready_min + life_min)
            shelf_lives.append(life_min)
            deadlines.append(minutes_to_time(deadline_min))
            urgencies.append(_compute_scenario_urgency(True, life_min))
        else:
            shelf_lives.append(None)
            deadlines.append(resolved_cfg.day_end)
            urgencies.append(0.0)

    orders_out["ready_time"] = ready_times
    orders_out["spoil_deadline"] = deadlines
    orders_out["shelf_life_min"] = pd.array(shelf_lives, dtype="Int64")
    orders_out["urgency_score"] = urgencies
    orders_out["simulated"] = True
    return orders_out, vols_out


def is_volunteer_available_for_slot(
    intervals: list[tuple[dt.time, dt.time]], slot_start: dt.time, slot_end: dt.time
) -> bool:
    """Return True iff at least one volunteer shift interval covers the full [slot_start, slot_end]."""
    s_start = time_to_minutes(slot_start)
    s_end = time_to_minutes(slot_end)
    return any(
        time_to_minutes(v_start) <= s_start and s_end <= time_to_minutes(v_end)
        for v_start, v_end in intervals
    )


def is_feasible(
    volunteer_availability: list[tuple[dt.time, dt.time]],
    volunteer_capacity: int,
    slot: tuple[dt.time, dt.time],
    order_ready: dt.time,
    order_deadline: dt.time,
    order_quantity: int,
) -> bool:
    """Check all four hard constraints for (volunteer, slot, order)."""
    slot_start, slot_end = slot
    if not is_volunteer_available_for_slot(volunteer_availability, slot_start, slot_end):
        return False
    if time_to_minutes(slot_start) < time_to_minutes(order_ready):
        return False
    if time_to_minutes(slot_end) > time_to_minutes(order_deadline):
        return False
    if order_quantity > volunteer_capacity:
        return False
    return True


def compute_feasibility_matrix(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    cfg: ScenarioConfig,
) -> tuple[list[tuple[dt.time, dt.time]], list[tuple[int, int]], np.ndarray]:
    """Build discrete slot grid, available (v_idx, s_idx) pairs, and boolean feasibility matrix."""
    slots = build_slot_grid(cfg.day_start, cfg.day_end, cfg.slot_minutes)
    active_vol_slots: list[tuple[int, int]] = []
    for v_idx, intervals in enumerate(volunteers_df["availability"]):
        for s_idx, (slot_start, slot_end) in enumerate(slots):
            if is_volunteer_available_for_slot(intervals, slot_start, slot_end):
                active_vol_slots.append((v_idx, s_idx))

    n_rows = len(active_vol_slots)
    n_orders = len(orders_df)
    if n_rows == 0 or n_orders == 0:
        return slots, active_vol_slots, np.zeros((n_rows, n_orders), dtype=bool)

    slot_starts = np.array([time_to_minutes(slots[s][0]) for _, s in active_vol_slots], dtype=np.int64)[:, None]
    slot_ends = np.array([time_to_minutes(slots[s][1]) for _, s in active_vol_slots], dtype=np.int64)[:, None]
    vol_caps_vec = volunteers_df["capacity"].to_numpy(dtype=np.int64)
    row_caps = np.array([vol_caps_vec[v] for v, _ in active_vol_slots], dtype=np.int64)[:, None]

    order_ready = np.array([time_to_minutes(t) for t in orders_df["ready_time"]], dtype=np.int64)[None, :]
    order_deadline = np.array([time_to_minutes(t) for t in orders_df["spoil_deadline"]], dtype=np.int64)[None, :]
    order_qty = orders_df["quantity"].to_numpy(dtype=np.int64)[None, :]

    feasible = (
        (slot_starts >= order_ready)
        & (slot_ends <= order_deadline)
        & (order_qty <= row_caps)
    )
    return slots, active_vol_slots, feasible

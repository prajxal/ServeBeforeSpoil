"""Pairwise and slot-aware candidate scoring for (volunteer, order) matching."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from app.engine.scenario import ScenarioConfig, compute_feasibility_matrix, time_to_minutes

PriorityMode = Literal["strict", "balanced"]

EARTH_RADIUS_KM = 6371.0
WEIGHT_KEYS = ("distance", "freshness", "capacity", "urgency")

# Strictly declared shortest-route secondary criterion (zero freshness/capacity/urgency).
STRICT_SHORTEST_WEIGHTS: dict[str, float] = {
    "distance": 1.0,
    "freshness": 0.0,
    "capacity": 0.0,
    "urgency": 0.0,
}

# Freshness-aware default ("Fresh & short"): smallest w_freshness in {0..0.30} achieving
# >= 0.95 x priority_greedy mean perishable freshness on TUNING_SEEDS (100..129).
STRICT_DEFAULT_WEIGHTS: dict[str, float] = {
    "distance": 0.9,
    "freshness": 0.1,
    "capacity": 0.0,
    "urgency": 0.0,
}
STRICT_BALANCED_WEIGHTS: dict[str, float] = {
    "distance": 0.4375,
    "freshness": 0.3125,
    "capacity": 0.25,
    "urgency": 0.0,
}
UNTUNED_WEIGHTS: dict[str, float] = {
    "distance": 0.35,
    "freshness": 0.25,
    "capacity": 0.20,
    "urgency": 0.20,
}


def proportional_urgency_weights(
    urgency_weight: float, anchor_weights: Mapping[str, float] | None = None
) -> dict[str, float]:
    """Set urgency_weight and rescale distance/freshness/capacity proportionally."""
    base = anchor_weights if anchor_weights is not None else UNTUNED_WEIGHTS
    other_keys = ("distance", "freshness", "capacity")
    other_base_sum = sum(float(base[k]) for k in other_keys)
    remaining = max(0.0, 1.0 - float(urgency_weight))
    weights = {k: (float(base[k]) / other_base_sum) * remaining for k in other_keys}
    weights["urgency"] = float(urgency_weight)
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


# Step 7 soft/balanced operating point (tuned strictly on TUNING_SEEDS 100..129).
SOFT_TUNED_WEIGHTS: dict[str, float] = proportional_urgency_weights(0.45)

# Product default corresponds to strict perishable priority with "Fresh & short" (0.9 distance, 0.1 freshness).
DEFAULT_WEIGHTS: dict[str, float] = dict(STRICT_DEFAULT_WEIGHTS)


def default_weights_for_mode(priority_mode: PriorityMode) -> dict[str, float]:
    """Return the canonical default weight vector for strict or balanced mode."""
    if priority_mode == "strict":
        return dict(STRICT_DEFAULT_WEIGHTS)
    if priority_mode == "balanced":
        return dict(SOFT_TUNED_WEIGHTS)
    raise ValueError(f"Unsupported priority_mode: {priority_mode!r}")


@dataclass(frozen=True)
class ScoreMatrix:
    """Vectorized (V x O) component and composite score matrices for the baseline solver."""

    volunteer_ids: np.ndarray
    request_ids: np.ndarray
    distance_km: np.ndarray
    distance_score: np.ndarray
    freshness_score: np.ndarray
    capacity_score: np.ndarray
    urgency_score: np.ndarray
    total_score: np.ndarray
    weights: dict[str, float]

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten all (volunteer, order) pairs into a long-form DataFrame."""
        n_vols, n_orders = self.total_score.shape
        vol_grid = np.repeat(self.volunteer_ids, n_orders)
        req_grid = np.tile(self.request_ids, n_vols)
        return pd.DataFrame(
            {
                "volunteer_id": vol_grid,
                "request_id": req_grid,
                "distance_km": self.distance_km.ravel(),
                "distance_score": self.distance_score.ravel(),
                "freshness_score": self.freshness_score.ravel(),
                "capacity_score": self.capacity_score.ravel(),
                "urgency_score": self.urgency_score.ravel(),
                "total_score": self.total_score.ravel(),
            }
        )


@dataclass(frozen=True)
class SlotScoreMatrix:
    """Vectorized (active_vol_slot x O) score matrices and feasibility mask."""

    volunteer_ids: np.ndarray
    request_ids: np.ndarray
    slots: list[tuple[dt.time, dt.time]]
    active_vol_slots: list[tuple[int, int]]
    feasible: np.ndarray
    distance_km: np.ndarray
    distance_score: np.ndarray
    freshness_score: np.ndarray
    capacity_score: np.ndarray
    urgency_score: np.ndarray
    total_score: np.ndarray
    weights: dict[str, float]


def normalize_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    """Validate and normalize component weights to sum to 1.0."""
    if weights is None:
        return dict(DEFAULT_WEIGHTS)

    unknown = set(weights.keys()) - set(WEIGHT_KEYS)
    if unknown:
        raise ValueError(f"Unknown weight keys: {sorted(unknown)}")

    parsed: dict[str, float] = {}
    for key in WEIGHT_KEYS:
        val = float(weights.get(key, 0.0))
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"Weight for '{key}' must be finite and >= 0, got {val!r}")
        parsed[key] = val

    total = sum(parsed.values())
    if total <= 0.0:
        raise ValueError("At least one scoring weight must be strictly positive")

    return {key: val / total for key, val in parsed.items()}


def haversine_matrix_km(
    lat1_arr: np.ndarray,
    lon1_arr: np.ndarray,
    lat2_arr: np.ndarray,
    lon2_arr: np.ndarray,
) -> np.ndarray:
    """Compute pairwise haversine distances (km) of shape (len(1), len(2))."""
    lat1 = np.radians(lat1_arr)[:, None]
    lon1 = np.radians(lon1_arr)[:, None]
    lat2 = np.radians(lat2_arr)[None, :]
    lon2 = np.radians(lon2_arr)[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * (np.sin(dlon / 2.0) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def compute_route_distance_km(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    use_end_location: bool = True,
) -> np.ndarray:
    """Compute (V x O) route distance in km: start->pickup (+ dropoff->end if enabled)."""
    start_to_pickup = haversine_matrix_km(
        volunteers_df["start_lat"].to_numpy(dtype=np.float64),
        volunteers_df["start_lon"].to_numpy(dtype=np.float64),
        orders_df["pickup_lat"].to_numpy(dtype=np.float64),
        orders_df["pickup_lon"].to_numpy(dtype=np.float64),
    )
    if not use_end_location:
        return start_to_pickup

    dropoff_to_end = haversine_matrix_km(
        volunteers_df["end_lat"].to_numpy(dtype=np.float64),
        volunteers_df["end_lon"].to_numpy(dtype=np.float64),
        orders_df["dropoff_lat"].to_numpy(dtype=np.float64),
        orders_df["dropoff_lon"].to_numpy(dtype=np.float64),
    )
    return start_to_pickup + dropoff_to_end


def _compute_baseline_overlap_matrix(
    volunteers_df: pd.DataFrame, orders_df: pd.DataFrame
) -> np.ndarray:
    """Compute [0, 1] overlap ratio of volunteer availability over each order's window."""
    n_vols = len(volunteers_df)
    n_orders = len(orders_df)
    matrix = np.zeros((n_vols, n_orders), dtype=np.float64)

    vol_intervals: list[list[tuple[int, int]]] = [
        [(time_to_minutes(s), time_to_minutes(e)) for s, e in intervals]
        for intervals in volunteers_df["availability"]
    ]
    start_col = "ready_time" if "ready_time" in orders_df.columns else "pickup_earliest"
    end_col = "spoil_deadline" if "spoil_deadline" in orders_df.columns else "dropoff_latest"

    order_windows: list[tuple[int, int]] = [
        (time_to_minutes(p_et), time_to_minutes(d_lt))
        for p_et, d_lt in zip(orders_df[start_col], orders_df[end_col], strict=True)
    ]

    for v_idx, intervals in enumerate(vol_intervals):
        for o_idx, (o_start, o_end) in enumerate(order_windows):
            o_len = o_end - o_start
            if o_len <= 0:
                contained = any(s <= o_start <= e for s, e in intervals)
                matrix[v_idx, o_idx] = 1.0 if contained else 0.0
                continue

            overlap = sum(
                max(0, min(o_end, v_end) - max(o_start, v_start))
                for v_start, v_end in intervals
            )
            matrix[v_idx, o_idx] = min(1.0, overlap / o_len)

    return matrix


def _compute_capacity_matrix(
    volunteers_df: pd.DataFrame, orders_df: pd.DataFrame
) -> np.ndarray:
    """Score capacity fit: 0 if under-sized (qty > cap), else qty / cap in (0, 1]."""
    caps = volunteers_df["capacity"].to_numpy(dtype=np.float64)[:, None]
    qtys = orders_df["quantity"].to_numpy(dtype=np.float64)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((caps > 0.0) & (qtys <= caps), qtys / caps, 0.0)
    return np.clip(ratio, 0.0, 1.0)


def _compute_urgency_vector(orders_df: pd.DataFrame) -> np.ndarray:
    """Return per-order urgency scores in [0, 1], preferring shelf_life_min when available."""
    if "shelf_life_min" in orders_df.columns:
        values: list[float] = []
        for is_p, s_life in zip(
            orders_df["perishable"], orders_df["shelf_life_min"], strict=True
        ):
            if bool(is_p) and pd.notna(s_life):
                values.append(1.0 / (1.0 + float(s_life) / 60.0))
            else:
                values.append(0.0)
        return np.clip(np.array(values, dtype=np.float64), 0.0, 1.0)

    return np.clip(orders_df["urgency_score"].to_numpy(dtype=np.float64), 0.0, 1.0)


def _weighted_total(
    distance_score: np.ndarray,
    freshness_score: np.ndarray,
    capacity_score: np.ndarray,
    urgency_score: np.ndarray,
    norm_weights: Mapping[str, float],
) -> np.ndarray:
    total = (
        norm_weights["distance"] * distance_score
        + norm_weights["freshness"] * freshness_score
        + norm_weights["capacity"] * capacity_score
        + norm_weights["urgency"] * urgency_score
    )
    return np.clip(total, 0.0, 1.0)


def compute_score_matrix(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    use_end_location: bool = False,
) -> ScoreMatrix:
    """Compute (V x O) component scores for the legacy round-by-round baseline."""
    norm_weights = normalize_weights(weights)
    volunteer_ids = volunteers_df["volunteer_id"].to_numpy(dtype=np.int64)
    request_ids = orders_df["request_id"].to_numpy(dtype=np.int64)

    dist_km = compute_route_distance_km(
        volunteers_df, orders_df, use_end_location=use_end_location
    )
    max_dist = float(dist_km.max()) if dist_km.size > 0 else 0.0
    if max_dist <= 0.0:
        distance_score = np.ones_like(dist_km, dtype=np.float64)
    else:
        distance_score = np.clip(1.0 - (dist_km / max_dist), 0.0, 1.0)

    freshness_score = _compute_baseline_overlap_matrix(volunteers_df, orders_df)
    capacity_score = _compute_capacity_matrix(volunteers_df, orders_df)
    urgency_vec = _compute_urgency_vector(orders_df)
    urgency_score = np.broadcast_to(urgency_vec[None, :], dist_km.shape).copy()

    total_score = _weighted_total(
        distance_score, freshness_score, capacity_score, urgency_score, norm_weights
    )

    return ScoreMatrix(
        volunteer_ids=volunteer_ids,
        request_ids=request_ids,
        distance_km=dist_km,
        distance_score=distance_score,
        freshness_score=freshness_score,
        capacity_score=capacity_score,
        urgency_score=urgency_score,
        total_score=total_score,
        weights=norm_weights,
    )


def recompute_total_score(
    score_matrix: ScoreMatrix, weights: Mapping[str, float] | None = None
) -> ScoreMatrix:
    """Return a new ScoreMatrix with updated weights without recomputing components."""
    norm_weights = normalize_weights(weights)
    total_score = _weighted_total(
        score_matrix.distance_score,
        score_matrix.freshness_score,
        score_matrix.capacity_score,
        score_matrix.urgency_score,
        norm_weights,
    )
    return ScoreMatrix(
        volunteer_ids=score_matrix.volunteer_ids,
        request_ids=score_matrix.request_ids,
        distance_km=score_matrix.distance_km,
        distance_score=score_matrix.distance_score,
        freshness_score=score_matrix.freshness_score,
        capacity_score=score_matrix.capacity_score,
        urgency_score=score_matrix.urgency_score,
        total_score=total_score,
        weights=norm_weights,
    )


def compute_slot_score_matrix(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    cfg: ScenarioConfig,
    weights: Mapping[str, float] | None = None,
) -> SlotScoreMatrix:
    """Compute [0, 1] component scores across all available (volunteer, slot) x order pairs.

    Distance normalization uses d_max across ALL (volunteer, order) pairs rather than only
    feasible ones so scores remain comparable across scenarios and weight sweeps.
    """
    norm_weights = normalize_weights(weights)
    volunteer_ids = volunteers_df["volunteer_id"].to_numpy(dtype=np.int64)
    request_ids = orders_df["request_id"].to_numpy(dtype=np.int64)

    slots, active_vol_slots, feasible = compute_feasibility_matrix(
        volunteers_df, orders_df, cfg
    )

    # Pairwise (V x O) matrices computed once and broadcast to active (v, s) rows.
    vo_dist_km = compute_route_distance_km(
        volunteers_df, orders_df, use_end_location=cfg.use_end_location
    )
    d_max = float(vo_dist_km.max()) if vo_dist_km.size > 0 else 0.0
    if d_max <= 0.0:
        vo_dist_score = np.ones_like(vo_dist_km, dtype=np.float64)
    else:
        vo_dist_score = np.clip(1.0 - (vo_dist_km / d_max), 0.0, 1.0)

    vo_cap_score = _compute_capacity_matrix(volunteers_df, orders_df)
    urgency_vec = _compute_urgency_vector(orders_df)

    n_rows = len(active_vol_slots)
    n_orders = len(orders_df)

    if n_rows == 0 or n_orders == 0:
        empty = np.zeros((n_rows, n_orders), dtype=np.float64)
        return SlotScoreMatrix(
            volunteer_ids=volunteer_ids,
            request_ids=request_ids,
            slots=slots,
            active_vol_slots=active_vol_slots,
            feasible=feasible,
            distance_km=empty,
            distance_score=empty,
            freshness_score=empty,
            capacity_score=empty,
            urgency_score=empty,
            total_score=empty,
            weights=norm_weights,
        )

    v_indices = np.array([v for v, _ in active_vol_slots], dtype=np.int64)
    dist_km = vo_dist_km[v_indices, :]
    distance_score = vo_dist_score[v_indices, :]
    capacity_score = vo_cap_score[v_indices, :]
    urgency_score = np.broadcast_to(urgency_vec[None, :], (n_rows, n_orders)).copy()

    slot_starts_min = np.array(
        [time_to_minutes(slots[s][0]) for _, s in active_vol_slots], dtype=np.float64
    )[:, None]
    ready_min = np.array(
        [time_to_minutes(t) for t in orders_df["ready_time"]], dtype=np.float64
    )[None, :]
    deadline_min = np.array(
        [time_to_minutes(t) for t in orders_df["spoil_deadline"]], dtype=np.float64
    )[None, :]
    is_perishable = orders_df["perishable"].to_numpy(dtype=bool)[None, :]

    window_span = deadline_min - ready_min
    with np.errstate(divide="ignore", invalid="ignore"):
        perishable_freshness = np.where(
            window_span > 0.0,
            1.0 - (slot_starts_min - ready_min) / window_span,
            0.0,
        )
    freshness_score = np.where(
        is_perishable, np.clip(perishable_freshness, 0.0, 1.0), 1.0
    )

    total_score = _weighted_total(
        distance_score, freshness_score, capacity_score, urgency_score, norm_weights
    )

    return SlotScoreMatrix(
        volunteer_ids=volunteer_ids,
        request_ids=request_ids,
        slots=slots,
        active_vol_slots=active_vol_slots,
        feasible=feasible,
        distance_km=dist_km,
        distance_score=distance_score,
        freshness_score=freshness_score,
        capacity_score=capacity_score,
        urgency_score=urgency_score,
        total_score=total_score,
        weights=norm_weights,
    )

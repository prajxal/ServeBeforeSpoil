"""Pairwise candidate scoring for (volunteer, order) matching."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
WEIGHT_KEYS = ("distance", "time_fit", "capacity", "urgency")
DEFAULT_WEIGHTS: dict[str, float] = {
    "distance": 0.35,
    "time_fit": 0.25,
    "capacity": 0.20,
    "urgency": 0.20,
}


@dataclass(frozen=True)
class ScoreMatrix:
    """Vectorized (V x O) component and composite score matrices."""

    volunteer_ids: np.ndarray
    request_ids: np.ndarray
    distance_km: np.ndarray
    distance_score: np.ndarray
    time_fit_score: np.ndarray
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
                "time_fit_score": self.time_fit_score.ravel(),
                "capacity_score": self.capacity_score.ravel(),
                "urgency_score": self.urgency_score.ravel(),
                "total_score": self.total_score.ravel(),
            }
        )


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
    vol_lats: np.ndarray,
    vol_lons: np.ndarray,
    order_lats: np.ndarray,
    order_lons: np.ndarray,
) -> np.ndarray:
    """Compute pairwise haversine distances (km) of shape (len(vols), len(orders))."""
    lat1 = np.radians(vol_lats)[:, None]
    lon1 = np.radians(vol_lons)[:, None]
    lat2 = np.radians(order_lats)[None, :]
    lon2 = np.radians(order_lons)[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * (np.sin(dlon / 2.0) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _time_to_minutes(t: dt.time) -> int:
    return t.hour * 60 + t.minute


def _compute_time_fit_matrix(
    volunteers_df: pd.DataFrame, orders_df: pd.DataFrame
) -> np.ndarray:
    """Compute [0, 1] overlap ratio of volunteer availability over each order's service window."""
    n_vols = len(volunteers_df)
    n_orders = len(orders_df)
    matrix = np.zeros((n_vols, n_orders), dtype=np.float64)

    vol_intervals: list[list[tuple[int, int]]] = [
        [(_time_to_minutes(s), _time_to_minutes(e)) for s, e in intervals]
        for intervals in volunteers_df["availability"]
    ]
    order_windows: list[tuple[int, int]] = [
        (_time_to_minutes(p_et), _time_to_minutes(d_lt))
        for p_et, d_lt in zip(
            orders_df["pickup_earliest"], orders_df["dropoff_latest"], strict=True
        )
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


def _weighted_total(
    distance_score: np.ndarray,
    time_fit_score: np.ndarray,
    capacity_score: np.ndarray,
    urgency_score: np.ndarray,
    norm_weights: Mapping[str, float],
) -> np.ndarray:
    total = (
        norm_weights["distance"] * distance_score
        + norm_weights["time_fit"] * time_fit_score
        + norm_weights["capacity"] * capacity_score
        + norm_weights["urgency"] * urgency_score
    )
    return np.clip(total, 0.0, 1.0)


def compute_score_matrix(
    volunteers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
) -> ScoreMatrix:
    """Compute all four [0, 1] component scores and weighted total_score for all (v, o) pairs."""
    norm_weights = normalize_weights(weights)
    volunteer_ids = volunteers_df["volunteer_id"].to_numpy(dtype=np.int64)
    request_ids = orders_df["request_id"].to_numpy(dtype=np.int64)

    dist_km = haversine_matrix_km(
        volunteers_df["start_lat"].to_numpy(dtype=np.float64),
        volunteers_df["start_lon"].to_numpy(dtype=np.float64),
        orders_df["pickup_lat"].to_numpy(dtype=np.float64),
        orders_df["pickup_lon"].to_numpy(dtype=np.float64),
    )

    max_dist = float(dist_km.max()) if dist_km.size > 0 else 0.0
    if max_dist <= 0.0:
        distance_score = np.ones_like(dist_km, dtype=np.float64)
    else:
        distance_score = np.clip(1.0 - (dist_km / max_dist), 0.0, 1.0)

    time_fit_score = _compute_time_fit_matrix(volunteers_df, orders_df)
    capacity_score = _compute_capacity_matrix(volunteers_df, orders_df)

    urgency_vec = np.clip(
        orders_df["urgency_score"].to_numpy(dtype=np.float64), 0.0, 1.0
    )
    urgency_score = np.broadcast_to(urgency_vec[None, :], dist_km.shape).copy()

    total_score = _weighted_total(
        distance_score, time_fit_score, capacity_score, urgency_score, norm_weights
    )

    return ScoreMatrix(
        volunteer_ids=volunteer_ids,
        request_ids=request_ids,
        distance_km=dist_km,
        distance_score=distance_score,
        time_fit_score=time_fit_score,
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
        score_matrix.time_fit_score,
        score_matrix.capacity_score,
        score_matrix.urgency_score,
        norm_weights,
    )
    return ScoreMatrix(
        volunteer_ids=score_matrix.volunteer_ids,
        request_ids=score_matrix.request_ids,
        distance_km=score_matrix.distance_km,
        distance_score=score_matrix.distance_score,
        time_fit_score=score_matrix.time_fit_score,
        capacity_score=score_matrix.capacity_score,
        urgency_score=score_matrix.urgency_score,
        total_score=total_score,
        weights=norm_weights,
    )

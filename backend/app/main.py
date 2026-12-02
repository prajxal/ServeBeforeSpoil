"""FastAPI entrypoint exposing cleaned data, optimal assignments, explanations, and KPIs."""

from __future__ import annotations

import datetime as dt
import logging
import os

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.engine import cleaning
from app.engine.assignment import (
    AssignmentRecord,
    AssignmentResult,
    RunnerUpCandidate,
    solve_assignments,
)
from app.engine.scoring import normalize_weights
from app.schemas import (
    AssignmentExplanationResponse,
    AssignmentOut,
    AssignmentRequest,
    AssignmentsResponse,
    AvailabilityInterval,
    ChosenVolunteerScore,
    MetricsResponse,
    OrderOut,
    PaginatedOrdersResponse,
    PaginatedVolunteersResponse,
    RunnerUpExplanation,
    RunnerUpSummary,
    VolunteerOut,
)

OPENAPI_TAGS = [
    {"name": "health", "description": "Service liveness checks."},
    {"name": "data", "description": "Paginated access to cleaned orders and volunteers."},
    {
        "name": "assignments",
        "description": "Optimal multi-round matching, what-if re-weighting, and runner-up explanations.",
    },
    {"name": "metrics", "description": "Aggregated dispatch and utilization KPIs."},
]

app = FastAPI(
    title="ServeBeforeSpoil API",
    description=(
        "Perishable food rescue logistics API providing cleaned FoodGo datasets, "
        "multi-round Hungarian volunteer-order assignment with customizable weights, "
        "runner-up match explanations, and dispatch KPIs."
    ),
    version="0.1.0",
    openapi_tags=OPENAPI_TAGS,
)

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
extra_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[*DEFAULT_CORS_ORIGINS, *extra_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


logger = logging.getLogger(__name__)


def _get_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return cached cleaned DataFrames, generating Parquet outputs on first boot if missing."""
    orders_df = getattr(app.state, "orders_df", None)
    volunteers_df = getattr(app.state, "volunteers_df", None)
    if orders_df is None or volunteers_df is None:
        clean_dir = cleaning.CLEAN_DATA_DIR
        orders_parquet = clean_dir / "orders.parquet"
        volunteers_parquet = clean_dir / "volunteers.parquet"
        if not (orders_parquet.exists() and volunteers_parquet.exists()):
            logger.warning(
                "Cleaned Parquet files missing in %s; running cleaning pipeline from %s.",
                clean_dir,
                cleaning.RAW_DATA_DIR,
            )
            cleaning.run_cleaning_pipeline(
                raw_dir=cleaning.RAW_DATA_DIR, clean_dir=clean_dir
            )
        orders_df, volunteers_df = cleaning.load_clean_data(clean_dir=clean_dir)
        app.state.orders_df = orders_df
        app.state.volunteers_df = volunteers_df
    return orders_df, volunteers_df


def _get_or_init_assignment() -> AssignmentResult:
    result = getattr(app.state, "latest_assignment", None)
    if result is None:
        orders_df, volunteers_df = _get_datasets()
        result = solve_assignments(volunteers_df, orders_df)
        app.state.latest_assignment = result
    return result


def _time_to_minutes(t: dt.time) -> int:
    return t.hour * 60 + t.minute


def _intervals_overlap(
    intervals: list[tuple[dt.time, dt.time]], win_start: dt.time, win_end: dt.time
) -> bool:
    w_s = _time_to_minutes(win_start)
    w_e = _time_to_minutes(win_end)
    return any(
        min(w_e, _time_to_minutes(v_e)) - max(w_s, _time_to_minutes(v_s)) > 0
        for v_s, v_e in intervals
    )


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _build_runner_up_reason(
    rank: int, chosen: AssignmentRecord, runner_up: RunnerUpCandidate
) -> str:
    """Generate a concise natural-language explanation for why a runner-up was not chosen."""
    prefix = f"Volunteer V{runner_up.volunteer_id} ranked {_ordinal(rank)}"
    if runner_up.score_delta < -1e-4:
        return (
            f"{prefix}: scored {-runner_up.score_delta:+.3f} higher for this order individually, "
            "but global matching assigned them to another order where they added more overall value"
        )

    dimensions = [
        ("distance_score", "shorter distance to pickup", "longer distance to pickup"),
        ("time_fit_score", "better time-window overlap", "lower time-window overlap"),
        ("capacity_score", "closer capacity match", "worse capacity match"),
    ]
    strengths: list[tuple[float, str]] = []
    weaknesses: list[tuple[float, str]] = []

    for attr, pos_label, neg_label in dimensions:
        diff = getattr(runner_up, attr) - getattr(chosen, attr)
        if diff > 1e-4:
            strengths.append((diff, pos_label))
        elif diff < -1e-4:
            weaknesses.append((-diff, neg_label))

    strengths.sort(reverse=True)
    weaknesses.sort(reverse=True)

    if strengths and weaknesses:
        return (
            f"{prefix}: {strengths[0][1]}, but {weaknesses[0][1]} "
            f"({runner_up.score_delta:.3f} lower total score)"
        )
    if weaknesses:
        return f"{prefix}: {weaknesses[0][1]} ({runner_up.score_delta:.3f} lower total score)"
    return f"{prefix}: virtually tied on component scores (score gap {runner_up.score_delta:+.4f})"


def _serialize_assignment(record: AssignmentRecord) -> AssignmentOut:
    return AssignmentOut(
        round_number=record.round_number,
        volunteer_id=record.volunteer_id,
        request_id=record.request_id,
        total_score=record.total_score,
        distance_score=record.distance_score,
        time_fit_score=record.time_fit_score,
        capacity_score=record.capacity_score,
        urgency_score=record.urgency_score,
        distance_km=record.distance_km,
        runner_ups=[
            RunnerUpSummary(
                volunteer_id=ru.volunteer_id,
                total_score=ru.total_score,
                distance_score=ru.distance_score,
                time_fit_score=ru.time_fit_score,
                capacity_score=ru.capacity_score,
                urgency_score=ru.urgency_score,
                score_delta=ru.score_delta,
            )
            for ru in record.runner_ups
        ],
    )


@app.get(
    "/health",
    tags=["health"],
    summary="Health check",
    description="Returns service health status for liveness checks.",
)
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get(
    "/orders",
    response_model=PaginatedOrdersResponse,
    tags=["data"],
    summary="List cleaned food rescue orders",
    description=(
        "Returns paginated cleaned orders from backend/data/clean/orders.parquet, "
        "with decoded pickup/drop-off timestamps and precomputed urgency scores."
    ),
)
def list_orders(
    page: int = Query(1, ge=1, description="1-based page number."),
    page_size: int = Query(50, ge=1, le=500, description="Number of orders per page."),
    perishable: bool | None = Query(
        None, description="Optional filter for perishable (true) or non-perishable (false) orders."
    ),
) -> PaginatedOrdersResponse:
    orders_df, _ = _get_datasets()
    filtered = orders_df if perishable is None else orders_df[orders_df["perishable"] == perishable]
    total = int(len(filtered))
    start = (page - 1) * page_size
    page_df = filtered.iloc[start : start + page_size]

    items = [
        OrderOut(
            request_id=int(row.request_id),
            quantity=int(row.quantity),
            perishable=bool(row.perishable),
            pickup_lat=float(row.pickup_lat),
            pickup_lon=float(row.pickup_lon),
            pickup_earliest=row.pickup_earliest,
            pickup_latest=row.pickup_latest,
            dropoff_lat=float(row.dropoff_lat),
            dropoff_lon=float(row.dropoff_lon),
            dropoff_earliest=row.dropoff_earliest,
            dropoff_latest=row.dropoff_latest,
            urgency_score=float(row.urgency_score),
        )
        for row in page_df.itertuples(index=False)
    ]
    return PaginatedOrdersResponse(total=total, page=page, page_size=page_size, items=items)


@app.get(
    "/volunteers",
    response_model=PaginatedVolunteersResponse,
    tags=["data"],
    summary="List cleaned volunteer couriers",
    description=(
        "Returns paginated cleaned volunteers from backend/data/clean/volunteers.parquet, "
        "including capacity, start/end coordinates, and decoded availability intervals."
    ),
)
def list_volunteers(
    page: int = Query(1, ge=1, description="1-based page number."),
    page_size: int = Query(50, ge=1, le=500, description="Number of volunteers per page."),
) -> PaginatedVolunteersResponse:
    _, volunteers_df = _get_datasets()
    total = int(len(volunteers_df))
    start = (page - 1) * page_size
    page_df = volunteers_df.iloc[start : start + page_size]

    items = [
        VolunteerOut(
            volunteer_id=int(row.volunteer_id),
            capacity=int(row.capacity),
            start_lat=float(row.start_lat),
            start_lon=float(row.start_lon),
            end_lat=float(row.end_lat),
            end_lon=float(row.end_lon),
            availability=[
                AvailabilityInterval(start=s, end=e) for s, e in row.availability
            ],
        )
        for row in page_df.itertuples(index=False)
    ]
    return PaginatedVolunteersResponse(total=total, page=page, page_size=page_size, items=items)


@app.post(
    "/assignments",
    response_model=AssignmentsResponse,
    tags=["assignments"],
    summary="Run optimal volunteer-order assignment",
    description=(
        "Builds the volunteer x order cost matrix from (1 - total_score) using default or "
        "custom weights, runs multi-round linear_sum_assignment, caches the active result, "
        "and returns all assignments with component breakdowns and top-2 runner-ups."
    ),
)
def create_assignments(
    payload: AssignmentRequest | None = Body(default=None),
) -> AssignmentsResponse:
    orders_df, volunteers_df = _get_datasets()
    weights = payload.weights if payload is not None else None
    max_rounds = payload.max_rounds if payload is not None else None

    if weights is not None:
        try:
            normalize_weights(weights)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    result = solve_assignments(
        volunteers_df, orders_df, weights=weights, max_rounds=max_rounds
    )
    app.state.latest_assignment = result

    return AssignmentsResponse(
        weights=result.weights,
        rounds_executed=result.rounds_executed,
        total_assigned=len(result.assignments),
        unassigned_request_ids=result.unassigned_request_ids,
        assignments=[_serialize_assignment(a) for a in result.assignments],
    )


@app.get(
    "/assignments/{order_id}/explain",
    response_model=AssignmentExplanationResponse,
    tags=["assignments"],
    summary="Explain assignment and runner-up volunteers for an order",
    description=(
        "Returns the chosen volunteer's component scores along with the top-2 runner-up "
        "volunteers and a one-line natural-language reason why each runner-up lost."
    ),
)
def explain_assignment(order_id: int) -> AssignmentExplanationResponse:
    result = _get_or_init_assignment()
    match = next((a for a in result.assignments if a.request_id == order_id), None)
    if match is None:
        raise HTTPException(
            status_code=404, detail=f"No assignment found for order_id={order_id}"
        )

    return AssignmentExplanationResponse(
        request_id=match.request_id,
        round_number=match.round_number,
        chosen=ChosenVolunteerScore(
            volunteer_id=match.volunteer_id,
            total_score=match.total_score,
            distance_km=match.distance_km,
            distance_score=match.distance_score,
            time_fit_score=match.time_fit_score,
            capacity_score=match.capacity_score,
            urgency_score=match.urgency_score,
        ),
        runner_ups=[
            RunnerUpExplanation(
                rank=idx + 2,
                volunteer_id=ru.volunteer_id,
                total_score=ru.total_score,
                score_delta=ru.score_delta,
                distance_score=ru.distance_score,
                time_fit_score=ru.time_fit_score,
                capacity_score=ru.capacity_score,
                urgency_score=ru.urgency_score,
                reason=_build_runner_up_reason(idx + 2, match, ru),
            )
            for idx, ru in enumerate(match.runner_ups)
        ],
    )


@app.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["metrics"],
    summary="Get dispatch and utilization KPIs",
    description=(
        "Computes dashboard KPIs over the active assignment solution: percentage of orders "
        "assigned, average distance score, percentage of perishable orders matched within their "
        "pickup window, volunteer utilization rate, and average capacity utilization."
    ),
)
def get_metrics() -> MetricsResponse:
    orders_df, volunteers_df = _get_datasets()
    result = _get_or_init_assignment()

    total_orders = int(len(orders_df))
    total_volunteers = int(len(volunteers_df))
    assigned_orders = len(result.assignments)

    pct_orders_assigned = (
        round(assigned_orders / total_orders * 100.0, 2) if total_orders > 0 else 0.0
    )
    avg_distance_score = (
        round(sum(a.distance_score for a in result.assignments) / assigned_orders, 4)
        if assigned_orders > 0
        else 0.0
    )

    vol_lookup = {
        int(row.volunteer_id): row for row in volunteers_df.itertuples(index=False)
    }
    order_lookup = {
        int(row.request_id): row for row in orders_df.itertuples(index=False)
    }
    assignment_by_req = {a.request_id: a for a in result.assignments}

    perishable_orders = [row for row in orders_df.itertuples(index=False) if row.perishable]
    if perishable_orders:
        within_window_count = 0
        for order in perishable_orders:
            assigned = assignment_by_req.get(int(order.request_id))
            if assigned is None:
                continue
            vol = vol_lookup.get(assigned.volunteer_id)
            if vol is not None and _intervals_overlap(
                vol.availability, order.pickup_earliest, order.pickup_latest
            ):
                within_window_count += 1
        pct_perishable_within_pickup = round(
            within_window_count / len(perishable_orders) * 100.0, 2
        )
    else:
        pct_perishable_within_pickup = 0.0

    unique_vols_used = len({a.volunteer_id for a in result.assignments})
    volunteer_utilization_rate = (
        round(unique_vols_used / total_volunteers * 100.0, 2)
        if total_volunteers > 0
        else 0.0
    )

    if assigned_orders > 0:
        cap_ratios = [
            order_lookup[a.request_id].quantity / vol_lookup[a.volunteer_id].capacity
            for a in result.assignments
            if a.request_id in order_lookup and a.volunteer_id in vol_lookup
        ]
        avg_capacity_utilization_pct = (
            round(sum(cap_ratios) / len(cap_ratios) * 100.0, 2) if cap_ratios else 0.0
        )
    else:
        avg_capacity_utilization_pct = 0.0

    return MetricsResponse(
        pct_orders_assigned=pct_orders_assigned,
        avg_distance_score=avg_distance_score,
        pct_perishable_within_pickup_window=pct_perishable_within_pickup,
        volunteer_utilization_rate=volunteer_utilization_rate,
        avg_capacity_utilization_pct=avg_capacity_utilization_pct,
        total_orders=total_orders,
        total_volunteers=total_volunteers,
        assigned_orders=assigned_orders,
        rounds_executed=result.rounds_executed,
        active_weights=result.weights,
    )

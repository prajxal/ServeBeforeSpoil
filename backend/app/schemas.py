"""Pydantic schemas for the ServeBeforeSpoil FastAPI endpoints."""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, Field


class OrderOut(BaseModel):
    request_id: int = Field(..., description="Unique order request identifier.")
    quantity: int = Field(..., ge=1, description="Number of food units requested.")
    perishable: bool = Field(..., description="Whether the order contains perishable items.")
    pickup_lat: float = Field(..., description="Pickup latitude in decimal degrees.")
    pickup_lon: float = Field(..., description="Pickup longitude in decimal degrees.")
    pickup_earliest: dt.time = Field(..., description="Earliest allowed pickup time.")
    pickup_latest: dt.time = Field(..., description="Latest allowed pickup time.")
    dropoff_lat: float = Field(..., description="Drop-off latitude in decimal degrees.")
    dropoff_lon: float = Field(..., description="Drop-off longitude in decimal degrees.")
    dropoff_earliest: dt.time = Field(..., description="Earliest allowed drop-off time.")
    dropoff_latest: dt.time = Field(..., description="Latest allowed drop-off time.")
    urgency_score: float = Field(
        ..., ge=0.0, le=1.0, description="Derived urgency score in [0, 1]."
    )


class PaginatedOrdersResponse(BaseModel):
    total: int = Field(..., description="Total number of matching cleaned orders.")
    page: int = Field(..., ge=1, description="Current 1-based page number.")
    page_size: int = Field(..., ge=1, description="Maximum items per page.")
    items: list[OrderOut] = Field(..., description="Cleaned orders on the current page.")


class AvailabilityInterval(BaseModel):
    start: dt.time = Field(..., description="Availability window start time.")
    end: dt.time = Field(..., description="Availability window end time.")


class VolunteerOut(BaseModel):
    volunteer_id: int = Field(..., description="Unique volunteer identifier.")
    capacity: int = Field(..., ge=1, description="Maximum order quantity capacity.")
    start_lat: float = Field(..., description="Volunteer start latitude.")
    start_lon: float = Field(..., description="Volunteer start longitude.")
    end_lat: float = Field(..., description="Volunteer end latitude.")
    end_lon: float = Field(..., description="Volunteer end longitude.")
    availability: list[AvailabilityInterval] = Field(
        ..., description="List of active availability time intervals."
    )


class PaginatedVolunteersResponse(BaseModel):
    total: int = Field(..., description="Total number of cleaned volunteers.")
    page: int = Field(..., ge=1, description="Current 1-based page number.")
    page_size: int = Field(..., ge=1, description="Maximum items per page.")
    items: list[VolunteerOut] = Field(..., description="Cleaned volunteers on the current page.")


class AssignmentRequest(BaseModel):
    weights: dict[str, float] | None = Field(
        default=None,
        description=(
            "Optional component weights dict with keys 'distance', 'time_fit', 'capacity', "
            "and 'urgency'. Weights are normalized to sum to 1.0."
        ),
        examples=[{"distance": 0.35, "time_fit": 0.25, "capacity": 0.20, "urgency": 0.20}],
    )
    max_rounds: int | None = Field(
        default=None,
        ge=1,
        description="Optional cap on dispatch rounds (defaults to assigning all orders).",
    )


class RunnerUpSummary(BaseModel):
    volunteer_id: int = Field(..., description="Runner-up volunteer identifier.")
    total_score: float = Field(..., description="Composite score for this candidate pair.")
    distance_score: float = Field(..., description="Normalized distance score in [0, 1].")
    time_fit_score: float = Field(..., description="Time-window overlap score in [0, 1].")
    capacity_score: float = Field(..., description="Capacity fit score in [0, 1].")
    urgency_score: float = Field(..., description="Order urgency score in [0, 1].")
    score_delta: float = Field(
        ..., description="Chosen volunteer's total_score minus this runner-up's total_score."
    )


class AssignmentOut(BaseModel):
    round_number: int = Field(..., ge=1, description="1-based dispatch round number.")
    volunteer_id: int = Field(..., description="Assigned volunteer identifier.")
    request_id: int = Field(..., description="Assigned order request identifier.")
    total_score: float = Field(..., description="Weighted composite score in [0, 1].")
    distance_score: float = Field(..., description="Distance component score in [0, 1].")
    time_fit_score: float = Field(..., description="Time-fit component score in [0, 1].")
    capacity_score: float = Field(..., description="Capacity component score in [0, 1].")
    urgency_score: float = Field(..., description="Urgency component score in [0, 1].")
    distance_km: float = Field(..., description="Haversine start-to-pickup distance in km.")
    runner_ups: list[RunnerUpSummary] = Field(
        ..., description="Top-2 runner-up volunteers for this order."
    )


class AssignmentsResponse(BaseModel):
    weights: dict[str, float] = Field(..., description="Normalized weights used for matching.")
    rounds_executed: int = Field(..., description="Number of dispatch rounds executed.")
    total_assigned: int = Field(..., description="Total number of assigned orders.")
    unassigned_request_ids: list[int] = Field(
        ..., description="Request IDs remaining unassigned (if any)."
    )
    assignments: list[AssignmentOut] = Field(..., description="Full list of made assignments.")


class ChosenVolunteerScore(BaseModel):
    volunteer_id: int = Field(..., description="Assigned volunteer identifier.")
    total_score: float = Field(..., description="Weighted composite score in [0, 1].")
    distance_km: float = Field(..., description="Haversine start-to-pickup distance in km.")
    distance_score: float = Field(..., description="Distance component score in [0, 1].")
    time_fit_score: float = Field(..., description="Time-fit component score in [0, 1].")
    capacity_score: float = Field(..., description="Capacity component score in [0, 1].")
    urgency_score: float = Field(..., description="Urgency component score in [0, 1].")


class RunnerUpExplanation(BaseModel):
    rank: int = Field(..., ge=2, description="Overall candidate rank (2 for 1st runner-up, etc.).")
    volunteer_id: int = Field(..., description="Runner-up volunteer identifier.")
    total_score: float = Field(..., description="Runner-up composite score.")
    score_delta: float = Field(
        ..., description="Chosen volunteer total_score minus runner-up total_score."
    )
    distance_score: float = Field(..., description="Runner-up distance component score.")
    time_fit_score: float = Field(..., description="Runner-up time-fit component score.")
    capacity_score: float = Field(..., description="Runner-up capacity component score.")
    urgency_score: float = Field(..., description="Runner-up urgency component score.")
    reason: str = Field(
        ..., description="One-line natural-language explanation of why this volunteer lost."
    )


class AssignmentExplanationResponse(BaseModel):
    request_id: int = Field(..., description="Explained order request identifier.")
    round_number: int = Field(..., description="Dispatch round in which the order was assigned.")
    chosen: ChosenVolunteerScore = Field(..., description="Chosen volunteer score breakdown.")
    runner_ups: list[RunnerUpExplanation] = Field(
        ..., description="Top-2 runner-up volunteers with natural-language explanations."
    )


class MetricsResponse(BaseModel):
    pct_orders_assigned: float = Field(
        ..., description="Percentage of total cleaned orders assigned (0-100)."
    )
    avg_distance_score: float = Field(
        ..., description="Mean distance_score across all made assignments (0-1)."
    )
    pct_perishable_within_pickup_window: float = Field(
        ...,
        description=(
            "Percentage of perishable orders assigned to a volunteer whose availability "
            "overlaps the order's pickup window (0-100)."
        ),
    )
    volunteer_utilization_rate: float = Field(
        ..., description="Percentage of volunteers assigned at least one order (0-100)."
    )
    avg_capacity_utilization_pct: float = Field(
        ..., description="Mean (order quantity / volunteer capacity) across assignments (0-100)."
    )
    total_orders: int = Field(..., description="Total cleaned orders in dataset.")
    total_volunteers: int = Field(..., description="Total cleaned volunteers in dataset.")
    assigned_orders: int = Field(..., description="Number of assigned orders.")
    rounds_executed: int = Field(..., description="Number of dispatch rounds in active solution.")
    active_weights: dict[str, float] = Field(
        ..., description="Normalized weights of the active assignment solution."
    )

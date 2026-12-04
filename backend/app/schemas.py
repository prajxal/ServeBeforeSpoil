"""Pydantic schemas for the ServeBeforeSpoil FastAPI endpoints."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field

from app.engine.scenario import (
    DEFAULT_SHELF_LIFE_CHOICES,
    DEFAULT_SHELF_LIFE_PROBS,
    ScenarioConfig,
    ScenarioMode,
    parse_hhmm,
)
from app.engine.scoring import PriorityMode

UnassignedReason = Literal["no_feasible_slot", "outcompeted"]


class OrderOut(BaseModel):
    request_id: int = Field(..., description="Unique order request identifier.")
    quantity: int = Field(..., ge=1, description="Number of food units requested.")
    perishable: bool = Field(..., description="Whether the order contains perishable items.")
    pickup_lat: float = Field(..., description="Pickup latitude in decimal degrees.")
    pickup_lon: float = Field(..., description="Pickup longitude in decimal degrees.")
    pickup_earliest: dt.time = Field(..., description="Raw dataset pickup earliest time.")
    pickup_latest: dt.time = Field(..., description="Raw dataset pickup latest time.")
    dropoff_lat: float = Field(..., description="Drop-off latitude in decimal degrees.")
    dropoff_lon: float = Field(..., description="Drop-off longitude in decimal degrees.")
    dropoff_earliest: dt.time = Field(..., description="Raw dataset drop-off earliest time.")
    dropoff_latest: dt.time = Field(..., description="Raw dataset drop-off latest time.")
    ready_time: dt.time = Field(
        ..., description="Scenario pickup ready time (simulated when scenario.simulated=true)."
    )
    spoil_deadline: dt.time = Field(
        ..., description="Scenario spoilage deadline (simulated when scenario.simulated=true)."
    )
    shelf_life_min: int | None = Field(
        default=None,
        description="Perishable shelf life in minutes (null for non-perishable orders; simulated in simulated mode).",
    )
    simulated: bool = Field(
        ..., description="True when ready_time/spoil_deadline/shelf_life_min are simulated."
    )
    urgency_score: float = Field(
        ..., ge=0.0, le=1.0, description="Derived urgency score in [0, 1]."
    )


class PaginatedOrdersResponse(BaseModel):
    total: int = Field(..., description="Total number of matching cleaned orders.")
    page: int = Field(..., ge=1, description="Current 1-based page number.")
    page_size: int = Field(..., ge=1, description="Maximum items per page.")
    items: list[OrderOut] = Field(..., description="Orders on the current page.")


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


class ScenarioConfigIn(BaseModel):
    mode: ScenarioMode = Field(
        default="simulated",
        description="Scenario mode: 'simulated' (synthetic ready/shelf-life windows) or 'dataset_as_is'.",
    )
    seed: int = Field(default=42, description="Deterministic RNG seed for simulated windows.")
    day_start: str = Field(default="09:00", description="Dispatch day start (HH:MM).")
    day_end: str = Field(default="17:00", description="Dispatch day end (HH:MM).")
    slot_minutes: int = Field(default=30, ge=1, description="Discrete dispatch slot length in minutes.")
    ready_window: tuple[str, str] = Field(
        default=("09:00", "15:00"),
        description="Inclusive [earliest, latest] ready-time sampling range (HH:MM, HH:MM).",
    )
    shelf_life_choices: list[int] = Field(
        default_factory=lambda: list(DEFAULT_SHELF_LIFE_CHOICES),
        description="Perishable shelf-life choices in minutes.",
    )
    shelf_life_probs: list[float] = Field(
        default_factory=lambda: list(DEFAULT_SHELF_LIFE_PROBS),
        description="Sampling probabilities corresponding to shelf_life_choices.",
    )
    use_end_location: bool = Field(
        default=True,
        description="Include dropoff->volunteer end leg in route distance when true.",
    )

    def to_config(self) -> ScenarioConfig:
        """Validate and convert into a frozen ScenarioConfig instance."""
        return ScenarioConfig(
            mode=self.mode,
            seed=self.seed,
            day_start=parse_hhmm(self.day_start),
            day_end=parse_hhmm(self.day_end),
            slot_minutes=self.slot_minutes,
            ready_window=(parse_hhmm(self.ready_window[0]), parse_hhmm(self.ready_window[1])),
            shelf_life_choices=tuple(self.shelf_life_choices),
            shelf_life_probs=tuple(self.shelf_life_probs),
            use_end_location=self.use_end_location,
        )


class ScenarioConfigOut(BaseModel):
    scenario_id: str = Field(..., description="Stable hash identifying this scenario config.")
    mode: ScenarioMode = Field(..., description="Scenario mode ('simulated' or 'dataset_as_is').")
    seed: int = Field(..., description="Deterministic RNG seed.")
    day_start: str = Field(..., description="Dispatch day start (HH:MM).")
    day_end: str = Field(..., description="Dispatch day end (HH:MM).")
    slot_minutes: int = Field(..., description="Slot length in minutes.")
    ready_window: list[str] = Field(..., description="Ready-time sampling window [start, end].")
    shelf_life_choices: list[int] = Field(..., description="Perishable shelf-life choices (minutes).")
    shelf_life_probs: list[float] = Field(..., description="Sampling probabilities for shelf_life_choices.")
    use_end_location: bool = Field(..., description="Whether dropoff->end leg is included in distance.")
    simulated: bool = Field(..., description="True when time windows and shelf lives are simulated.")


class AssignmentRequest(BaseModel):
    priority_mode: PriorityMode = Field(
        default="strict",
        description=(
            "Perishable priority mode: 'strict' (lexicographic skip penalty M = N_orders + 1 "
            "with freshness-aware default weights) or 'balanced' (soft penalty 0 urgency trade-off)."
        ),
    )
    weights: dict[str, float] | None = Field(
        default=None,
        description=(
            "Optional component weights dict with keys 'distance', 'freshness', 'capacity', "
            "and 'urgency'. Weights are normalized to sum to 1.0."
        ),
        examples=[{"distance": 0.9, "freshness": 0.1, "capacity": 0.0, "urgency": 0.0}],
    )
    scenario: ScenarioConfigIn | None = Field(
        default=None,
        description="Optional scenario parameters; defaults to simulated seed=42, 30-min slots.",
    )


class RunnerUpSummary(BaseModel):
    volunteer_id: int = Field(..., description="Runner-up volunteer identifier.")
    slot_start: dt.time | None = Field(
        default=None, description="Best feasible slot start time for this runner-up."
    )
    total_score: float = Field(..., description="Composite score for this candidate pair.")
    distance_score: float = Field(..., description="Normalized distance score in [0, 1].")
    freshness_score: float = Field(..., description="Freshness score in [0, 1].")
    capacity_score: float = Field(..., description="Capacity fit score in [0, 1].")
    urgency_score: float = Field(..., description="Order urgency score in [0, 1].")
    score_delta: float = Field(
        ..., description="Chosen volunteer's total_score minus this runner-up's total_score."
    )


class AssignmentOut(BaseModel):
    volunteer_id: int = Field(..., description="Assigned volunteer identifier.")
    request_id: int = Field(..., description="Assigned order request identifier.")
    slot_start: dt.time = Field(..., description="Assigned dispatch slot start time.")
    slot_index: int = Field(..., ge=0, description="0-based dispatch slot index.")
    wave: int = Field(..., ge=1, description="1-based dispatch wave alias (slot_index + 1).")
    total_score: float = Field(..., description="Weighted composite score in [0, 1].")
    distance_score: float = Field(..., description="Distance component score in [0, 1].")
    freshness_score: float = Field(..., description="Freshness component score in [0, 1].")
    capacity_score: float = Field(..., description="Capacity component score in [0, 1].")
    urgency_score: float = Field(..., description="Urgency component score in [0, 1].")
    distance_km: float = Field(
        ...,
        description="Route haversine distance in km (start->pickup, plus dropoff->end when use_end_location=true).",
    )
    minutes_to_deadline: int = Field(
        ..., ge=0, description="Minutes remaining from slot_start until spoil_deadline."
    )
    runner_ups: list[RunnerUpSummary] = Field(
        ..., description="Top-2 alternative feasible volunteers for this order."
    )


class UnassignedOrderOut(BaseModel):
    request_id: int = Field(..., description="Unassigned order request identifier.")
    reason: UnassignedReason = Field(
        ...,
        description="Reason the order stayed unserved: 'no_feasible_slot' or 'outcompeted'.",
    )


class AssignmentsResponse(BaseModel):
    run_id: str = Field(..., description="Stable hash of normalized weights, priority_mode, and scenario config.")
    priority_mode: PriorityMode = Field(..., description="Perishable priority mode used ('strict' or 'balanced').")
    scenario: ScenarioConfigOut = Field(..., description="Scenario configuration used for this run.")
    weights: dict[str, float] = Field(..., description="Normalized weights used for matching.")
    total_slots: int = Field(..., description="Total discrete slots across the dispatch day.")
    feasible_edges: int = Field(..., description="Number of feasible ((volunteer, slot), order) pairs.")
    solve_time_ms: float = Field(..., description="Exact solver runtime in milliseconds.")
    total_assigned: int = Field(..., description="Total number of served orders.")
    total_unassigned: int = Field(..., description="Total number of unserved orders.")
    assignments: list[AssignmentOut] = Field(..., description="Served (volunteer, slot, order) assignments.")
    unassigned: list[UnassignedOrderOut] = Field(
        ..., description="Unserved orders with structural or competitive reason codes."
    )


class ComponentContributionsOut(BaseModel):
    distance: float = Field(..., description="Weighted distance contribution (weight * distance_score).")
    freshness: float = Field(..., description="Weighted freshness contribution (weight * freshness_score).")
    capacity: float = Field(..., description="Weighted capacity contribution (weight * capacity_score).")
    urgency: float = Field(..., description="Weighted urgency contribution (weight * urgency_score).")


class CounterfactualImpactOut(BaseModel):
    opportunity_cost_score: float = Field(
        ...,
        ge=0.0,
        description=(
            "Global objective loss (>= 0, including perishable skip penalty in strict mode) "
            "from forcing this alternative instead of actual optimum."
        ),
    )
    delta_total_score: float = Field(
        ..., description="Change in global secondary total_score (counterfactual - actual)."
    )
    delta_perishables_served: int = Field(
        ..., description="Change in perishable orders served (counterfactual - actual)."
    )
    delta_perishables_spoiled: int = Field(
        ..., description="Change in spoiled perishables (counterfactual - actual)."
    )
    delta_mean_km: float = Field(
        ..., description="Change in mean volunteer km (counterfactual - actual)."
    )


class ChosenExplanationOut(BaseModel):
    volunteer_id: int = Field(..., description="Assigned volunteer identifier.")
    slot_start: dt.time = Field(..., description="Assigned dispatch slot start time.")
    slot_index: int = Field(..., ge=0, description="0-based dispatch slot index.")
    wave: int = Field(..., ge=1, description="1-based dispatch wave alias (slot_index + 1).")
    minutes_to_deadline: int = Field(..., ge=0, description="Minutes from slot_start until spoil_deadline.")
    distance_km: float = Field(..., description="Route haversine distance in km.")
    total_score: float = Field(..., description="Weighted composite score in [0, 1].")
    distance_score: float = Field(..., description="Distance component score in [0, 1].")
    freshness_score: float = Field(..., description="Freshness component score in [0, 1].")
    capacity_score: float = Field(..., description="Capacity component score in [0, 1].")
    urgency_score: float = Field(..., description="Urgency component score in [0, 1].")
    contributions: ComponentContributionsOut = Field(
        ..., description="Weighted component contributions summing to total_score."
    )


class AlternativeExplanationOut(BaseModel):
    rank: int = Field(..., ge=1, description="Candidate rank ordered by feasibility and score.")
    volunteer_id: int = Field(..., description="Alternative volunteer identifier.")
    slot_start: dt.time | None = Field(
        default=None, description="Best feasible slot start time (null when hard-blocked)."
    )
    slot_index: int | None = Field(
        default=None, description="Best feasible 0-based slot index (null when hard-blocked)."
    )
    feasible: bool = Field(..., description="True when the volunteer had at least one feasible slot.")
    hard_blockers: list[str] = Field(
        ..., description="Structural hard blockers when feasible=false."
    )
    total_score: float = Field(..., description="Composite score for this alternative edge.")
    distance_score: float = Field(..., description="Alternative distance component score.")
    freshness_score: float = Field(..., description="Alternative freshness component score.")
    capacity_score: float = Field(..., description="Alternative capacity component score.")
    urgency_score: float = Field(..., description="Alternative urgency component score.")
    contributions: ComponentContributionsOut = Field(
        ..., description="Weighted component contributions for this alternative."
    )
    counterfactual: CounterfactualImpactOut | None = Field(
        default=None,
        description="Exact global counterfactual opportunity cost (null when hard-blocked).",
    )


class DisplacingOrderOut(BaseModel):
    request_id: int = Field(..., description="Assigned order ID holding a feasible slot.")
    volunteer_id: int = Field(..., description="Volunteer holding that slot.")
    slot_start: dt.time = Field(..., description="Slot start time.")
    slot_index: int = Field(..., ge=0, description="0-based slot index.")
    perishable: bool = Field(..., description="Whether the occupying order is perishable.")
    total_score: float = Field(..., description="Occupying order's score in this slot.")
    candidate_score_for_order: float = Field(
        ..., description="Score the unassigned order itself would have achieved in this slot."
    )


class OrderExplanation(BaseModel):
    run_id: str = Field(..., description="Run ID this explanation belongs to.")
    request_id: int = Field(..., description="Explained order request identifier.")
    status: Literal["assigned", "unassigned"] = Field(
        ..., description="Whether the order was served or unassigned in this run."
    )
    reason_code: UnassignedReason | None = Field(
        default=None, description="Unassigned reason code when status='unassigned'."
    )
    chosen: ChosenExplanationOut | None = Field(
        default=None, description="Chosen volunteer & contributions when status='assigned'."
    )
    alternatives: list[AlternativeExplanationOut] = Field(
        ..., description="Top-3 alternative volunteers with feasibility and counterfactual costs."
    )
    displaced_by: list[DisplacingOrderOut] = Field(
        ..., description="Up to 3 orders holding feasible slots when status='unassigned'."
    )
    summary: str = Field(
        ..., description="Deterministic template summary grounded in structured facts."
    )
    compute_time_ms: float = Field(
        ..., description="Time spent computing this explanation in milliseconds."
    )


class BestBaselineComparison(BaseModel):
    policy: str = Field(..., description="Baseline policy achieving the best value for this KPI.")
    value: float = Field(..., description="Best baseline KPI value on the active scenario.")
    delta: float = Field(
        ..., description="Proposed slot_lsa value minus best baseline value."
    )
    higher_is_better: bool = Field(
        ..., description="Whether larger values represent better performance for this KPI."
    )


class MetricsResponse(BaseModel):
    run_id: str = Field(..., description="Run ID these KPIs correspond to.")
    priority_mode: PriorityMode = Field(..., description="Perishable priority mode used for this run.")
    scenario_id: str = Field(..., description="Scenario ID for this run.")
    simulated: bool = Field(..., description="Whether scenario windows and shelf lives are simulated.")
    served_pct: float = Field(..., description="Percentage of total orders served (0-100).")
    perishable_served_pct: float = Field(
        ..., description="Percentage of perishable orders served before spoilage (0-100)."
    )
    perishable_spoiled_count: int = Field(
        ..., description="Count of perishable orders left unserved (spoiled past deadline)."
    )
    mean_freshness_at_pickup: float = Field(
        ..., description="Mean freshness_score across served perishable orders (0-1)."
    )
    mean_wait_min_perishable: float = Field(
        ..., description="Mean wait in minutes (slot_start - ready_time) for served perishables."
    )
    mean_wait_min_non_perishable: float = Field(
        ..., description="Mean wait in minutes (slot_start - ready_time) for served non-perishables."
    )
    mean_volunteer_km: float = Field(
        ..., description="Mean route distance in km per volunteer across the fleet."
    )
    total_km: float = Field(..., description="Total route distance in km across all served orders.")
    slot_utilisation: float = Field(
        ..., description="Fraction of available volunteer-slots used (used_slots / available_slots)."
    )
    mean_capacity_utilisation: float = Field(
        ..., description="Mean order quantity / volunteer capacity ratio across served assignments."
    )
    load_gini: float = Field(
        ..., description="Gini coefficient of assigned order counts across all volunteers [0, 1)."
    )
    total_orders: int = Field(..., description="Total cleaned orders in dataset.")
    total_volunteers: int = Field(..., description="Total cleaned volunteers in dataset.")
    assigned_orders: int = Field(..., description="Number of served orders.")
    unassigned_orders: int = Field(..., description="Number of unserved orders.")
    total_slots: int = Field(..., description="Number of discrete slots across the dispatch day.")
    used_slots: int = Field(..., description="Number of volunteer-slots with an assigned order.")
    available_slots: int = Field(..., description="Total available volunteer-slots across shifts.")
    solve_time_ms: float = Field(..., description="Exact slot solver runtime in milliseconds.")
    active_weights: dict[str, float] = Field(
        ..., description="Normalized weights of this run."
    )
    best_baselines: dict[str, BestBaselineComparison] = Field(
        ..., description="Delta vs best baseline policy on this scenario for headline KPIs."
    )

"""FastAPI entrypoint exposing cleaned data, exact slot assignments, explanations, and KPIs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.engine import cleaning
from app.engine.assignment import (
    RunnerUpCandidate,
    SlotAssignmentRecord,
    SlotAssignmentResult,
    solve_slot_assignment,
)
from app.engine.evaluation import (
    compute_evaluation_kpis,
    compute_live_baseline_comparison,
    run_evaluation_suite,
)
from app.engine.explain import OrderExplanationData, build_order_explanation
from app.engine.scenario import (
    ScenarioConfig,
    build_scenario,
)
from app.engine.scoring import (
    PriorityMode,
    SlotScoreMatrix,
    compute_slot_score_matrix,
    default_weights_for_mode,
    normalize_weights,
)
from app.schemas import (
    AlternativeExplanationOut,
    AssignmentOut,
    AssignmentRequest,
    AssignmentsResponse,
    AvailabilityInterval,
    BestBaselineComparison,
    ChosenExplanationOut,
    ComponentContributionsOut,
    CounterfactualImpactOut,
    DisplacingOrderOut,
    MetricsResponse,
    OrderExplanation,
    OrderOut,
    PaginatedOrdersResponse,
    PaginatedVolunteersResponse,
    RunnerUpSummary,
    ScenarioConfigOut,
    UnassignedOrderOut,
    VolunteerOut,
)

logger = logging.getLogger(__name__)
MAX_CACHED_RUNS = 32


@dataclass(frozen=True)
class CachedRun:
    """Immutable snapshot of one solved scenario run stored in the bounded LRU cache."""

    run_id: str
    scenario_config: ScenarioConfig
    orders_df: pd.DataFrame
    volunteers_df: pd.DataFrame
    result: SlotAssignmentResult


class RunCache:
    """Thread-safe bounded LRU cache (last 32 runs) guarded by a lock."""

    def __init__(self, maxsize: int = MAX_CACHED_RUNS) -> None:
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, CachedRun] = OrderedDict()

    def get(self, run_id: str | None = None) -> CachedRun | None:
        with self._lock:
            if not self._entries:
                return None
            if run_id is None:
                latest_key = next(reversed(self._entries))
                return self._entries[latest_key]
            entry = self._entries.get(run_id)
            if entry is not None:
                self._entries.move_to_end(run_id)
            return entry

    def put(self, entry: CachedRun) -> None:
        with self._lock:
            if entry.run_id in self._entries:
                self._entries.move_to_end(entry.run_id)
            self._entries[entry.run_id] = entry
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)


OPENAPI_TAGS = [
    {"name": "health", "description": "Service liveness checks."},
    {"name": "data", "description": "Paginated access to scenario-enriched orders and volunteers."},
    {
        "name": "assignments",
        "description": "Exact one-shot slot-based matching, scenario config, and runner-up explanations.",
    },
    {"name": "metrics", "description": "Non-vacuous operational KPIs and baseline deltas."},
    {
        "name": "evaluation",
        "description": "Cached multi-seed baseline, sweep, supply sensitivity, and ablation evaluations.",
    },
]

app = FastAPI(
    title="ServeBeforeSpoil API",
    description=(
        "Perishable food rescue logistics API providing cleaned FoodGo datasets, "
        "exact one-shot slot-based volunteer-order assignment via linear_sum_assignment, "
        "simulated/dataset-as-is scenarios, runner-up explanations, and dispatch KPIs."
    ),
    version="0.2.0",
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


def _get_run_cache() -> RunCache:
    cache = getattr(app.state, "run_cache", None)
    if cache is None:
        cache = RunCache(maxsize=MAX_CACHED_RUNS)
        app.state.run_cache = cache
    return cache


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


EXPERIMENT_ONLY_METHODS = frozenset(
    {
        "pure_distance_optimum",
        "perishable_upper_bound",
        "slot_lsa_strict_balanced",
        "slot_lsa_strict_shortest",
    }
)


def _compute_run_id(
    weights: dict[str, float],
    scenario_cfg: ScenarioConfig,
    priority_mode: PriorityMode = "strict",
) -> str:
    """Compute a deterministic 12-char SHA-256 hash over weights, priority_mode, and scenario."""
    payload = {
        "priority_mode": priority_mode,
        "weights": {k: round(float(weights[k]), 10) for k in sorted(weights)},
        "scenario": scenario_cfg.to_dict(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _execute_and_cache_run(
    weights: dict[str, float] | None = None,
    scenario_cfg: ScenarioConfig | None = None,
    priority_mode: PriorityMode = "strict",
) -> CachedRun:
    cfg = scenario_cfg if scenario_cfg is not None else ScenarioConfig()
    resolved_weights = (
        weights if weights is not None else default_weights_for_mode(priority_mode)
    )
    norm_weights = normalize_weights(resolved_weights)
    run_id = _compute_run_id(norm_weights, cfg, priority_mode=priority_mode)

    cache = _get_run_cache()
    existing = cache.get(run_id)
    if existing is not None:
        return existing

    base_orders, base_volunteers = _get_datasets()
    scen_orders, scen_volunteers = build_scenario(base_orders, base_volunteers, cfg)
    result = solve_slot_assignment(
        scen_volunteers,
        scen_orders,
        weights=norm_weights,
        scenario_cfg=cfg,
        priority_mode=priority_mode,
    )
    entry = CachedRun(
        run_id=run_id,
        scenario_config=cfg,
        orders_df=scen_orders,
        volunteers_df=scen_volunteers,
        result=result,
    )
    cache.put(entry)
    return entry


def _get_or_init_run(run_id: str | None = None) -> CachedRun:
    cache = _get_run_cache()
    entry = cache.get(run_id)
    if run_id is not None:
        if entry is None:
            raise HTTPException(
                status_code=404, detail=f"No cached run found for run_id={run_id!r}"
            )
        return entry
    if entry is None:
        return _execute_and_cache_run()
    return entry


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _serialize_scenario(cfg: ScenarioConfig) -> ScenarioConfigOut:
    raw = cfg.to_dict()
    return ScenarioConfigOut(
        scenario_id=cfg.scenario_id,
        mode=cfg.mode,
        seed=cfg.seed,
        day_start=raw["day_start"],
        day_end=raw["day_end"],
        slot_minutes=cfg.slot_minutes,
        ready_window=raw["ready_window"],
        shelf_life_choices=raw["shelf_life_choices"],
        shelf_life_probs=raw["shelf_life_probs"],
        use_end_location=cfg.use_end_location,
        simulated=cfg.simulated,
    )


def _serialize_assignment(record: SlotAssignmentRecord) -> AssignmentOut:
    return AssignmentOut(
        volunteer_id=record.volunteer_id,
        request_id=record.request_id,
        slot_start=record.slot_start,
        slot_index=record.slot_index,
        wave=record.wave,
        total_score=record.total_score,
        distance_score=record.distance_score,
        freshness_score=record.freshness_score,
        capacity_score=record.capacity_score,
        urgency_score=record.urgency_score,
        distance_km=record.distance_km,
        minutes_to_deadline=record.minutes_to_deadline,
        runner_ups=[
            RunnerUpSummary(
                volunteer_id=ru.volunteer_id,
                slot_start=ru.slot_start,
                total_score=ru.total_score,
                distance_score=ru.distance_score,
                freshness_score=ru.freshness_score,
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
    summary="List food rescue orders with scenario fields",
    description=(
        "Returns paginated orders enriched with the active (or specified) scenario's "
        "ready_time, spoil_deadline, shelf_life_min, simulated flag, and urgency_score."
    ),
)
def list_orders(
    page: int = Query(1, ge=1, description="1-based page number."),
    page_size: int = Query(50, ge=1, le=500, description="Number of orders per page."),
    perishable: bool | None = Query(
        None, description="Optional filter for perishable (true) or non-perishable (false) orders."
    ),
    run_id: str | None = Query(
        None, description="Optional run_id whose scenario fields to display (defaults to latest run)."
    ),
) -> PaginatedOrdersResponse:
    run = _get_or_init_run(run_id)
    orders_df = run.orders_df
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
            ready_time=row.ready_time,
            spoil_deadline=row.spoil_deadline,
            shelf_life_min=None if pd.isna(row.shelf_life_min) else int(row.shelf_life_min),
            simulated=bool(row.simulated),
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
    summary="Run exact one-shot slot-based volunteer-order assignment",
    description=(
        "Builds the scenario (simulated or dataset_as_is), constructs the feasible "
        "(volunteer, slot) x order cost matrix with dummy skip rows, runs one exact "
        "linear_sum_assignment solve, caches the run (last 32 runs), and returns served "
        "and unserved lists."
    ),
)
def create_assignments(
    payload: AssignmentRequest | None = Body(default=None),
) -> AssignmentsResponse:
    priority_mode: PriorityMode = payload.priority_mode if payload is not None else "strict"
    weights = payload.weights if payload is not None else None
    scenario_in = payload.scenario if payload is not None else None

    try:
        if priority_mode not in ("strict", "balanced"):
            raise ValueError(f"Unsupported priority_mode: {priority_mode!r}")
        if weights is not None:
            normalize_weights(weights)
        scenario_cfg = scenario_in.to_config() if scenario_in is not None else ScenarioConfig()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    run = _execute_and_cache_run(
        weights=weights, scenario_cfg=scenario_cfg, priority_mode=priority_mode
    )
    res = run.result

    return AssignmentsResponse(
        run_id=run.run_id,
        priority_mode=res.priority_mode,
        scenario=_serialize_scenario(run.scenario_config),
        weights=res.weights,
        total_slots=res.total_slots,
        feasible_edges=res.feasible_edges,
        solve_time_ms=res.solve_time_ms,
        total_assigned=len(res.assignments),
        total_unassigned=len(res.unassigned),
        assignments=[_serialize_assignment(a) for a in res.assignments],
        unassigned=[
            UnassignedOrderOut(request_id=u.request_id, reason=u.reason)
            for u in res.unassigned
        ],
    )


class ExplainCache:
    """Thread-safe bounded LRU cache keyed by (run_id, order_id) for counterfactual explanations."""

    def __init__(self, maxsize: int = 512) -> None:
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, int], OrderExplanationData] = OrderedDict()

    def get(self, run_id: str, order_id: int) -> OrderExplanationData | None:
        key = (run_id, order_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(self, data: OrderExplanationData) -> None:
        key = (data.run_id, data.request_id)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = data
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)


def _get_explain_cache() -> ExplainCache:
    cache = getattr(app.state, "explain_cache", None)
    if cache is None:
        cache = ExplainCache(maxsize=512)
        app.state.explain_cache = cache
    return cache


def _get_slot_matrix_for_run(run: CachedRun) -> SlotScoreMatrix:
    mat_cache: dict[str, SlotScoreMatrix] = getattr(app.state, "slot_matrix_cache", None)
    if mat_cache is None:
        mat_cache = {}
        app.state.slot_matrix_cache = mat_cache
    mat = mat_cache.get(run.run_id)
    if mat is None:
        mat = compute_slot_score_matrix(
            run.volunteers_df,
            run.orders_df,
            cfg=run.scenario_config,
            weights=run.result.weights,
        )
        if len(mat_cache) >= MAX_CACHED_RUNS:
            mat_cache.pop(next(iter(mat_cache)))
        mat_cache[run.run_id] = mat
    return mat


def _serialize_explanation(data: OrderExplanationData) -> OrderExplanation:
    chosen_out = (
        ChosenExplanationOut(
            volunteer_id=data.chosen.volunteer_id,
            slot_start=data.chosen.slot_start,
            slot_index=data.chosen.slot_index,
            wave=data.chosen.wave,
            minutes_to_deadline=data.chosen.minutes_to_deadline,
            distance_km=data.chosen.distance_km,
            total_score=data.chosen.total_score,
            distance_score=data.chosen.distance_score,
            freshness_score=data.chosen.freshness_score,
            capacity_score=data.chosen.capacity_score,
            urgency_score=data.chosen.urgency_score,
            contributions=ComponentContributionsOut(**data.chosen.contributions.to_dict()),
        )
        if data.chosen is not None
        else None
    )

    alternatives_out = [
        AlternativeExplanationOut(
            rank=alt.rank,
            volunteer_id=alt.volunteer_id,
            slot_start=alt.slot_start,
            slot_index=alt.slot_index,
            feasible=alt.feasible,
            hard_blockers=alt.hard_blockers,
            total_score=alt.total_score,
            distance_score=alt.distance_score,
            freshness_score=alt.freshness_score,
            capacity_score=alt.capacity_score,
            urgency_score=alt.urgency_score,
            contributions=ComponentContributionsOut(**alt.contributions.to_dict()),
            counterfactual=(
                CounterfactualImpactOut(
                    opportunity_cost_score=alt.counterfactual.opportunity_cost_score,
                    delta_total_score=alt.counterfactual.delta_total_score,
                    delta_perishables_served=alt.counterfactual.delta_perishables_served,
                    delta_perishables_spoiled=alt.counterfactual.delta_perishables_spoiled,
                    delta_mean_km=alt.counterfactual.delta_mean_km,
                )
                if alt.counterfactual is not None
                else None
            ),
        )
        for alt in data.alternatives
    ]

    displaced_out = [
        DisplacingOrderOut(
            request_id=d.request_id,
            volunteer_id=d.volunteer_id,
            slot_start=d.slot_start,
            slot_index=d.slot_index,
            perishable=d.perishable,
            total_score=d.total_score,
            candidate_score_for_order=d.candidate_score_for_order,
        )
        for d in data.displaced_by
    ]

    return OrderExplanation(
        run_id=data.run_id,
        request_id=data.request_id,
        status=data.status,
        reason_code=data.reason_code,
        chosen=chosen_out,
        alternatives=alternatives_out,
        displaced_by=displaced_out,
        summary=data.summary,
        compute_time_ms=data.compute_time_ms,
    )


@app.get(
    "/assignments/{order_id}/explain",
    response_model=OrderExplanation,
    tags=["assignments"],
    summary="Explain assignment or unassigned outcome with counterfactual opportunity costs",
    description=(
        "Computes a three-layer explanation for an order in a cached run: (1) hard feasibility "
        "blockers for top alternatives, (2) exact counterfactual opportunity cost from forcing up "
        "to 3 feasible alternatives (cached by (run_id, order_id)), and (3) weighted component "
        "contributions, or displacing slot-holders for unassigned orders."
    ),
)
def explain_assignment(
    order_id: int,
    run_id: str | None = Query(
        None, description="Optional run_id from POST /assignments (defaults to latest run)."
    ),
) -> OrderExplanation:
    run = _get_or_init_run(run_id)
    explain_cache = _get_explain_cache()
    cached = explain_cache.get(run.run_id, order_id)
    if cached is not None:
        return _serialize_explanation(cached)

    slot_matrix = _get_slot_matrix_for_run(run)
    try:
        explanation = build_order_explanation(
            run_id=run.run_id,
            order_id=order_id,
            orders_df=run.orders_df,
            volunteers_df=run.volunteers_df,
            scenario_cfg=run.scenario_config,
            result=run.result,
            slot_matrix=slot_matrix,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Order order_id={order_id} not found in run_id={run.run_id}",
        ) from exc

    explain_cache.put(explanation)
    return _serialize_explanation(explanation)


@app.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["metrics"],
    summary="Get dispatch, spoilage, distance, and utilisation KPIs",
    description=(
        "Computes non-vacuous operational KPIs for a cached assignment run (default = latest) "
        "along with deltas against the best baseline policy on the same scenario."
    ),
)
def get_metrics(
    run_id: str | None = Query(
        None, description="Optional run_id from POST /assignments (defaults to latest run)."
    ),
) -> MetricsResponse:
    run = _get_or_init_run(run_id)
    kpis = compute_evaluation_kpis(
        run.result, run.orders_df, run.volunteers_df, cfg=run.scenario_config
    )
    live = _get_or_compute_live_baselines(run)
    baseline_policies = {
        name: metrics
        for name, metrics in live["policies"].items()
        if name != "slot_lsa"
    }

    headline_specs: list[tuple[str, bool]] = [
        ("perishable_served_pct", True),
        ("perishable_spoiled_count", False),
        ("served_pct", True),
        ("mean_volunteer_km", False),
        ("slot_utilisation", True),
        ("mean_freshness_at_pickup", True),
    ]
    best_baselines: dict[str, BestBaselineComparison] = {}
    kpi_dict = kpis.to_dict()
    for key, higher_is_better in headline_specs:
        best_name = (max if higher_is_better else min)(
            baseline_policies.keys(),
            key=lambda name: float(baseline_policies[name][key]),
        )
        best_val = float(baseline_policies[best_name][key])
        ours_val = float(kpi_dict[key])
        best_baselines[key] = BestBaselineComparison(
            policy=best_name,
            value=round(best_val, 4),
            delta=round(ours_val - best_val, 4),
            higher_is_better=higher_is_better,
        )

    return MetricsResponse(
        run_id=run.run_id,
        priority_mode=run.result.priority_mode,
        scenario_id=run.scenario_config.scenario_id,
        simulated=run.scenario_config.simulated,
        served_pct=kpis.served_pct,
        perishable_served_pct=kpis.perishable_served_pct,
        perishable_spoiled_count=kpis.perishable_spoiled_count,
        mean_freshness_at_pickup=kpis.mean_freshness_at_pickup,
        mean_wait_min_perishable=kpis.mean_wait_min_perishable,
        mean_wait_min_non_perishable=kpis.mean_wait_min_non_perishable,
        mean_volunteer_km=kpis.mean_volunteer_km,
        total_km=kpis.total_km,
        slot_utilisation=kpis.slot_utilisation,
        mean_capacity_utilisation=kpis.mean_capacity_utilisation,
        load_gini=kpis.load_gini,
        total_orders=kpis.total_orders,
        total_volunteers=kpis.total_volunteers,
        assigned_orders=kpis.assigned_orders,
        unassigned_orders=kpis.unassigned_orders,
        total_slots=kpis.total_slots,
        used_slots=kpis.used_slots,
        available_slots=kpis.available_slots,
        solve_time_ms=run.result.solve_time_ms,
        active_weights=run.result.weights,
        best_baselines=best_baselines,
    )


def _get_or_compute_live_baselines(run: CachedRun) -> dict:
    live_cache: dict[str, dict] = getattr(app.state, "live_baseline_cache", None)
    if live_cache is None:
        live_cache = {}
        app.state.live_baseline_cache = live_cache
    cached = live_cache.get(run.run_id)
    if cached is not None:
        return cached
    live = compute_live_baseline_comparison(
        run.orders_df,
        run.volunteers_df,
        cfg=run.scenario_config,
        weights=run.result.weights,
        proposed_result=run.result,
        random_runs=30,
        priority_mode=run.result.priority_mode,
    )
    if len(live_cache) >= MAX_CACHED_RUNS:
        live_cache.pop(next(iter(live_cache)))
    live_cache[run.run_id] = live
    return live


def _filter_public_methods(methods_map: dict) -> dict:
    """Exclude experiment-only reference bounds from public HTTP API evaluation responses."""
    return {
        name: vals
        for name, vals in methods_map.items()
        if name not in EXPERIMENT_ONLY_METHODS
    }


def _get_evaluation_report() -> dict:
    cached = getattr(app.state, "evaluation_report", None)
    if cached is not None:
        return cached
    eval_path = cleaning.CLEAN_DATA_DIR / "evaluation.json"
    if not eval_path.exists():
        logger.warning(
            "Cached evaluation JSON missing at %s; running evaluation suite now.",
            eval_path,
        )
        orders_df, volunteers_df = _get_datasets()
        report = run_evaluation_suite(orders_df, volunteers_df)
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        eval_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        report = json.loads(eval_path.read_text(encoding="utf-8"))
    app.state.evaluation_report = report
    return report


@app.get(
    "/evaluation/baselines",
    tags=["evaluation"],
    summary="Get 30-test-seed baseline comparison",
    description="Returns cached mean and 95% Student's t confidence intervals across 30 TEST_SEEDS (42..71).",
)
def get_evaluation_baselines() -> dict:
    raw = _get_evaluation_report()["baselines"]
    return {
        "num_seeds": raw["num_seeds"],
        "seeds": raw["seeds"],
        "simulated": raw["simulated"],
        "methods": _filter_public_methods(raw["methods"]),
    }


@app.get(
    "/evaluation/sweep",
    tags=["evaluation"],
    summary="Get 30-test-seed urgency-weight trade-off sweep",
    description="Returns cached 30-seed balanced-mode urgency sweep (0.0 to 1.0) plus the strict-mode reference.",
)
def get_evaluation_sweep() -> dict:
    return _get_evaluation_report()["sweep"]


@app.get(
    "/evaluation/supply",
    tags=["evaluation"],
    summary="Get 30-test-seed slot-duration supply sensitivity",
    description="Returns cached 30-seed means and 95% CIs across slot lengths {15, 20, 30, 45, 60} minutes.",
)
def get_evaluation_supply() -> dict:
    raw = _get_evaluation_report()["supply"]
    return {
        "num_seeds": raw["num_seeds"],
        "seeds": raw["seeds"],
        "simulated": raw["simulated"],
        "slot_lengths": raw["slot_lengths"],
        "results": [
            {
                "slot_minutes": row["slot_minutes"],
                "total_slots": row["total_slots"],
                "available_slots": row["available_slots"],
                "methods": _filter_public_methods(row["methods"]),
            }
            for row in raw["results"]
        ],
    }


@app.get(
    "/evaluation/ablation",
    tags=["evaluation"],
    summary="Get 30-test-seed balanced-mode scoring weight ablation results",
    description="Returns cached 30-seed ablation results setting each balanced-mode weight component to 0.",
)
def get_evaluation_ablation() -> dict:
    return _get_evaluation_report()["ablation"]


@app.get(
    "/evaluation/live",
    tags=["evaluation"],
    summary="Get live single-run comparison across all 8 interactive policies",
    description="Computes or returns cached single-scenario KPIs for all 8 policies (including rounds_hungarian variants) on the active or specified run_id.",
)
def get_evaluation_live(
    run_id: str | None = Query(
        None, description="Optional run_id from POST /assignments (defaults to latest run)."
    ),
) -> dict:
    run = _get_or_init_run(run_id)
    return _get_or_compute_live_baselines(run)

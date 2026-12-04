export type PriorityMode = "strict" | "balanced";

export interface WeightsDict {
  distance: number;
  freshness: number;
  capacity: number;
  urgency: number;
}

export type UnassignedReason = "no_feasible_slot" | "outcompeted";

export interface OrderOut {
  request_id: number;
  quantity: number;
  perishable: boolean;
  pickup_lat: number;
  pickup_lon: number;
  pickup_earliest: string;
  pickup_latest: string;
  dropoff_lat: number;
  dropoff_lon: number;
  dropoff_earliest: string;
  dropoff_latest: string;
  ready_time: string;
  spoil_deadline: string;
  shelf_life_min: number | null;
  simulated: boolean;
  urgency_score: number;
}

export interface PaginatedOrdersResponse {
  total: number;
  page: number;
  page_size: number;
  items: OrderOut[];
}

export interface AvailabilityInterval {
  start: string;
  end: string;
}

export interface VolunteerOut {
  volunteer_id: number;
  capacity: number;
  start_lat: number;
  start_lon: number;
  end_lat: number;
  end_lon: number;
  availability: AvailabilityInterval[];
}

export interface PaginatedVolunteersResponse {
  total: number;
  page: number;
  page_size: number;
  items: VolunteerOut[];
}

export interface ScenarioConfigOut {
  scenario_id: string;
  mode: "simulated" | "dataset_as_is";
  seed: number;
  day_start: string;
  day_end: string;
  slot_minutes: number;
  ready_window: string[];
  shelf_life_choices: number[];
  shelf_life_probs: number[];
  use_end_location: boolean;
  simulated: boolean;
}

export interface RunnerUpSummary {
  volunteer_id: number;
  slot_start: string | null;
  total_score: number;
  distance_score: number;
  freshness_score: number;
  capacity_score: number;
  urgency_score: number;
  score_delta: number;
}

export interface AssignmentOut {
  volunteer_id: number;
  request_id: number;
  slot_start: string;
  slot_index: number;
  wave: number;
  total_score: number;
  distance_score: number;
  freshness_score: number;
  capacity_score: number;
  urgency_score: number;
  distance_km: number;
  minutes_to_deadline: number;
  runner_ups: RunnerUpSummary[];
}

export interface UnassignedOrderOut {
  request_id: number;
  reason: UnassignedReason;
}

export interface AssignmentsResponse {
  run_id: string;
  priority_mode: PriorityMode;
  scenario: ScenarioConfigOut;
  weights: WeightsDict;
  total_slots: number;
  feasible_edges: number;
  solve_time_ms: number;
  total_assigned: number;
  total_unassigned: number;
  assignments: AssignmentOut[];
  unassigned: UnassignedOrderOut[];
}

export interface ComponentContributions {
  distance: number;
  freshness: number;
  capacity: number;
  urgency: number;
}

export interface CounterfactualImpact {
  opportunity_cost_score: number;
  delta_total_score: number;
  delta_perishables_served: number;
  delta_perishables_spoiled: number;
  delta_mean_km: number;
}

export interface ChosenExplanation {
  volunteer_id: number;
  slot_start: string;
  slot_index: number;
  wave: number;
  minutes_to_deadline: number;
  distance_km: number;
  total_score: number;
  distance_score: number;
  freshness_score: number;
  capacity_score: number;
  urgency_score: number;
  contributions: ComponentContributions;
}

export interface AlternativeExplanation {
  rank: number;
  volunteer_id: number;
  slot_start: string | null;
  slot_index: number | null;
  feasible: boolean;
  hard_blockers: string[];
  total_score: number;
  distance_score: number;
  freshness_score: number;
  capacity_score: number;
  urgency_score: number;
  contributions: ComponentContributions;
  counterfactual: CounterfactualImpact | null;
}

export interface DisplacingOrderSummary {
  request_id: number;
  volunteer_id: number;
  slot_start: string;
  slot_index: number;
  perishable: boolean;
  total_score: number;
  candidate_score_for_order: number;
}

export interface OrderExplanation {
  run_id: string;
  request_id: number;
  status: "assigned" | "unassigned";
  reason_code: UnassignedReason | null;
  chosen: ChosenExplanation | null;
  alternatives: AlternativeExplanation[];
  displaced_by: DisplacingOrderSummary[];
  summary: string;
  compute_time_ms: number;
}

export interface BestBaselineComparison {
  policy: string;
  value: number;
  delta: number;
  higher_is_better: boolean;
}

export interface MetricsResponse {
  run_id: string;
  priority_mode: PriorityMode;
  scenario_id: string;
  simulated: boolean;
  served_pct: number;
  perishable_served_pct: number;
  perishable_spoiled_count: number;
  mean_freshness_at_pickup: number;
  mean_wait_min_perishable: number;
  mean_wait_min_non_perishable: number;
  mean_volunteer_km: number;
  total_km: number;
  slot_utilisation: number;
  mean_capacity_utilisation: number;
  load_gini: number;
  total_orders: number;
  total_volunteers: number;
  assigned_orders: number;
  unassigned_orders: number;
  total_slots: number;
  used_slots: number;
  available_slots: number;
  solve_time_ms: number;
  active_weights: WeightsDict;
  best_baselines: Record<string, BestBaselineComparison>;
}

export interface StatWithCI {
  mean: number;
  std: number;
  ci_half_width: number;
  ci_low: number;
  ci_high: number;
}

export interface EvaluationBaselinesResponse {
  num_seeds: number;
  seeds: number[];
  simulated: boolean;
  methods: Record<string, Record<string, StatWithCI>>;
}

export interface SweepPoint {
  urgency_weight: number;
  weights: WeightsDict;
  perishable_spoiled_count: number;
  perishable_spoiled_ci?: StatWithCI;
  perishable_served_pct: number;
  perishable_served_pct_ci?: StatWithCI;
  served_pct: number;
  mean_volunteer_km: number;
  mean_volunteer_km_ci?: StatWithCI;
  total_km: number;
  mean_freshness_at_pickup: number;
  mean_capacity_utilisation?: number;
}

export interface EvaluationSweepResponse {
  num_seeds: number;
  seeds: number[];
  simulated: boolean;
  strict_reference?: {
    method: string;
    perishable_spoiled_count: StatWithCI;
    mean_volunteer_km: StatWithCI;
    perishable_served_pct: StatWithCI;
    mean_freshness_at_pickup: StatWithCI;
  };
  points: SweepPoint[];
}

export interface SupplyPoint {
  slot_minutes: number;
  total_slots: number;
  available_slots: number;
  methods: Record<string, Record<string, StatWithCI>>;
}

export interface EvaluationSupplyResponse {
  num_seeds: number;
  seeds: number[];
  simulated: boolean;
  slot_lengths: number[];
  results: SupplyPoint[];
}

export interface EvaluationSuiteData {
  baselines: EvaluationBaselinesResponse;
  sweep: EvaluationSweepResponse;
  supply: EvaluationSupplyResponse;
}

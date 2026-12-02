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

export interface ChosenVolunteerScore {
  volunteer_id: number;
  slot_start: string;
  total_score: number;
  distance_km: number;
  distance_score: number;
  freshness_score: number;
  capacity_score: number;
  urgency_score: number;
}

export interface RunnerUpExplanation {
  rank: number;
  volunteer_id: number;
  slot_start: string | null;
  total_score: number;
  score_delta: number;
  distance_score: number;
  freshness_score: number;
  capacity_score: number;
  urgency_score: number;
  reason: string;
}

export interface AssignmentExplanationResponse {
  run_id: string;
  request_id: number;
  slot_start: string;
  slot_index: number;
  wave: number;
  minutes_to_deadline: number;
  chosen: ChosenVolunteerScore;
  runner_ups: RunnerUpExplanation[];
}

export interface MetricsResponse {
  run_id: string;
  scenario_id: string;
  simulated: boolean;
  pct_orders_assigned: number;
  avg_distance_score: number;
  pct_perishable_within_pickup_window: number;
  volunteer_utilization_rate: number;
  avg_capacity_utilization_pct: number;
  total_orders: number;
  total_volunteers: number;
  assigned_orders: number;
  unassigned_orders: number;
  total_slots: number;
  solve_time_ms: number;
  active_weights: WeightsDict;
}

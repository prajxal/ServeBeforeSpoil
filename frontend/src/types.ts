export interface WeightsDict {
  distance: number;
  time_fit: number;
  capacity: number;
  urgency: number;
}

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

export interface RunnerUpSummary {
  volunteer_id: number;
  total_score: number;
  distance_score: number;
  time_fit_score: number;
  capacity_score: number;
  urgency_score: number;
  score_delta: number;
}

export interface AssignmentOut {
  round_number: number;
  volunteer_id: number;
  request_id: number;
  total_score: number;
  distance_score: number;
  time_fit_score: number;
  capacity_score: number;
  urgency_score: number;
  distance_km: number;
  runner_ups: RunnerUpSummary[];
}

export interface AssignmentsResponse {
  weights: WeightsDict;
  rounds_executed: number;
  total_assigned: number;
  unassigned_request_ids: number[];
  assignments: AssignmentOut[];
}

export interface ChosenVolunteerScore {
  volunteer_id: number;
  total_score: number;
  distance_km: number;
  distance_score: number;
  time_fit_score: number;
  capacity_score: number;
  urgency_score: number;
}

export interface RunnerUpExplanation {
  rank: number;
  volunteer_id: number;
  total_score: number;
  score_delta: number;
  distance_score: number;
  time_fit_score: number;
  capacity_score: number;
  urgency_score: number;
  reason: string;
}

export interface AssignmentExplanationResponse {
  request_id: number;
  round_number: number;
  chosen: ChosenVolunteerScore;
  runner_ups: RunnerUpExplanation[];
}

export interface MetricsResponse {
  pct_orders_assigned: number;
  avg_distance_score: number;
  pct_perishable_within_pickup_window: number;
  volunteer_utilization_rate: number;
  avg_capacity_utilization_pct: number;
  total_orders: number;
  total_volunteers: number;
  assigned_orders: number;
  rounds_executed: number;
  active_weights: WeightsDict;
}

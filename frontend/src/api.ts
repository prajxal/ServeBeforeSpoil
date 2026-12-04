import type {
  AssignmentsResponse,
  EvaluationBaselinesResponse,
  EvaluationSuiteData,
  EvaluationSupplyResponse,
  EvaluationSweepResponse,
  MetricsResponse,
  OrderExplanation,
  OrderOut,
  PaginatedOrdersResponse,
  PaginatedVolunteersResponse,
  PriorityMode,
  VolunteerOut,
  WeightsDict,
} from "./types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Request ${path} failed (${response.status}): ${detail}`);
  }
  return (await response.json()) as T;
}

export interface DashboardData {
  orders: OrderOut[];
  volunteers: VolunteerOut[];
  assignments: AssignmentsResponse;
  metrics: MetricsResponse;
}

export async function fetchDashboardData(): Promise<DashboardData> {
  const [volunteersRes, assignmentsRes] = await Promise.all([
    fetchJson<PaginatedVolunteersResponse>("/volunteers?page=1&page_size=500"),
    fetchJson<AssignmentsResponse>("/assignments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    }),
  ]);

  const runQuery = encodeURIComponent(assignmentsRes.run_id);
  const [ordersRes, metricsRes] = await Promise.all([
    fetchJson<PaginatedOrdersResponse>(`/orders?page=1&page_size=500&run_id=${runQuery}`),
    fetchJson<MetricsResponse>(`/metrics?run_id=${runQuery}`),
  ]);

  return {
    orders: ordersRes.items,
    volunteers: volunteersRes.items,
    assignments: assignmentsRes,
    metrics: metricsRes,
  };
}

export async function recomputeAssignments(
  weights: WeightsDict,
  priorityMode: PriorityMode = "strict"
): Promise<{ assignments: AssignmentsResponse; metrics: MetricsResponse }> {
  const assignmentsRes = await fetchJson<AssignmentsResponse>("/assignments", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ priority_mode: priorityMode, weights }),
  });
  const metricsRes = await fetchJson<MetricsResponse>(
    `/metrics?run_id=${encodeURIComponent(assignmentsRes.run_id)}`
  );
  return { assignments: assignmentsRes, metrics: metricsRes };
}

export async function fetchAssignmentExplanation(
  orderId: number,
  runId?: string
): Promise<OrderExplanation> {
  const suffix = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  return fetchJson<OrderExplanation>(`/assignments/${orderId}/explain${suffix}`);
}

export async function fetchEvaluationSuite(): Promise<EvaluationSuiteData> {
  const [baselines, sweep, supply] = await Promise.all([
    fetchJson<EvaluationBaselinesResponse>("/evaluation/baselines"),
    fetchJson<EvaluationSweepResponse>("/evaluation/sweep"),
    fetchJson<EvaluationSupplyResponse>("/evaluation/supply"),
  ]);
  return { baselines, sweep, supply };
}

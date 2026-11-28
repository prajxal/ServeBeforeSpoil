import type {
  AssignmentExplanationResponse,
  AssignmentsResponse,
  MetricsResponse,
  OrderOut,
  PaginatedOrdersResponse,
  PaginatedVolunteersResponse,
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
  const [ordersRes, volunteersRes, assignmentsRes] = await Promise.all([
    fetchJson<PaginatedOrdersResponse>("/orders?page=1&page_size=500"),
    fetchJson<PaginatedVolunteersResponse>("/volunteers?page=1&page_size=500"),
    fetchJson<AssignmentsResponse>("/assignments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    }),
  ]);

  const metricsRes = await fetchJson<MetricsResponse>("/metrics");

  return {
    orders: ordersRes.items,
    volunteers: volunteersRes.items,
    assignments: assignmentsRes,
    metrics: metricsRes,
  };
}

export async function recomputeAssignments(
  weights: WeightsDict
): Promise<{ assignments: AssignmentsResponse; metrics: MetricsResponse }> {
  const assignmentsRes = await fetchJson<AssignmentsResponse>("/assignments", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ weights }),
  });
  const metricsRes = await fetchJson<MetricsResponse>("/metrics");
  return { assignments: assignmentsRes, metrics: metricsRes };
}

export async function fetchAssignmentExplanation(
  orderId: number
): Promise<AssignmentExplanationResponse> {
  return fetchJson<AssignmentExplanationResponse>(`/assignments/${orderId}/explain`);
}

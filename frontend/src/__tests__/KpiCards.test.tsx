import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { KpiCards } from "../components/KpiCards";
import type { MetricsResponse } from "../types";

const SAMPLE_METRICS: MetricsResponse = {
  run_id: "5169297811a8",
  priority_mode: "strict",
  scenario_id: "dbd8c181607a",
  simulated: true,
  served_pct: 65.8,
  perishable_served_pct: 79.78,
  perishable_spoiled_count: 18,
  mean_freshness_at_pickup: 0.9495,
  mean_wait_min_perishable: 6.55,
  mean_wait_min_non_perishable: 45.81,
  mean_volunteer_km: 71.28,
  total_km: 3563.83,
  slot_utilisation: 0.991,
  mean_capacity_utilisation: 0.625,
  load_gini: 0.0747,
  total_orders: 500,
  total_volunteers: 50,
  assigned_orders: 329,
  unassigned_orders: 171,
  total_slots: 16,
  used_slots: 329,
  available_slots: 332,
  solve_time_ms: 34.4,
  active_weights: { distance: 0.2406, freshness: 0.1719, capacity: 0.1375, urgency: 0.45 },
  best_baselines: {
    perishable_served_pct: { policy: "edf_basic", value: 91.01, delta: -11.23, higher_is_better: true },
    perishable_spoiled_count: { policy: "edf_basic", value: 8, delta: 10, higher_is_better: false },
    served_pct: { policy: "fifo", value: 65.8, delta: 0, higher_is_better: true },
    mean_volunteer_km: { policy: "nearest_greedy", value: 64.26, delta: 7.02, higher_is_better: false },
    slot_utilisation: { policy: "fifo", value: 0.991, delta: 0, higher_is_better: true },
    mean_freshness_at_pickup: {
      policy: "rounds_hungarian",
      value: 0.952,
      delta: -0.0025,
      higher_is_better: true,
    },
  },
};

describe("KpiCards", () => {
  it("renders all six operational KPI cards and baseline deltas", () => {
    render(<KpiCards metrics={SAMPLE_METRICS} />);

    expect(screen.getByText("Perishables Saved %")).toBeInTheDocument();
    expect(screen.getByText("79.8%")).toBeInTheDocument();
    expect(screen.getByText("-11.2 pp vs edf_basic")).toBeInTheDocument();

    expect(screen.getByText("Spoiled Count")).toBeInTheDocument();
    expect(screen.getByText("18")).toBeInTheDocument();
    expect(screen.getByText("+10.0 vs edf_basic")).toBeInTheDocument();

    expect(screen.getByText("Orders Served %")).toBeInTheDocument();
    expect(screen.getByText("65.8%")).toBeInTheDocument();

    expect(screen.getByText("Mean Volunteer km")).toBeInTheDocument();
    expect(screen.getByText("71.28 km")).toBeInTheDocument();
    expect(screen.getByText("+7.02 km vs nearest_greedy")).toBeInTheDocument();

    expect(screen.getByText("Slot Utilisation")).toBeInTheDocument();
    expect(screen.getByText("99.1%")).toBeInTheDocument();

    expect(screen.getByText("Mean Freshness")).toBeInTheDocument();
    expect(screen.getByText("0.950")).toBeInTheDocument();
  });
});

import { fireEvent, render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import { AssignmentExplainPanel } from "../components/AssignmentExplainPanel";
import type { OrderExplanation, OrderOut } from "../types";

vi.mock("recharts", async () => {
  const actual = await vi.importActual<typeof import("recharts")>("recharts");
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: ReactNode }) => (
      <div style={{ width: 400, height: 200 }}>{children}</div>
    ),
  };
});

const ORDER_147: OrderOut = {
  request_id: 147,
  quantity: 2,
  perishable: true,
  pickup_lat: 40.44,
  pickup_lon: -79.99,
  pickup_earliest: "09:00:00",
  pickup_latest: "17:00:00",
  dropoff_lat: 40.45,
  dropoff_lon: -79.98,
  dropoff_earliest: "09:00:00",
  dropoff_latest: "17:00:00",
  ready_time: "09:00:00",
  spoil_deadline: "13:00:00",
  shelf_life_min: 240,
  simulated: true,
  urgency_score: 0.2,
};

const ASSIGNED_EXPLANATION: OrderExplanation = {
  run_id: "5169297811a8",
  request_id: 147,
  status: "assigned",
  reason_code: null,
  chosen: {
    volunteer_id: 17,
    slot_start: "09:00:00",
    slot_index: 0,
    wave: 1,
    minutes_to_deadline: 240,
    distance_km: 17.59,
    total_score: 0.733,
    distance_score: 0.695,
    freshness_score: 1.0,
    capacity_score: 1.0,
    urgency_score: 0.2,
    contributions: { distance: 0.243, freshness: 0.25, capacity: 0.2, urgency: 0.04 },
  },
  alternatives: [
    {
      rank: 2,
      volunteer_id: 14,
      slot_start: "09:00:00",
      slot_index: 0,
      feasible: true,
      hard_blockers: [],
      total_score: 0.721,
      distance_score: 0.659,
      freshness_score: 1.0,
      capacity_score: 1.0,
      urgency_score: 0.2,
      contributions: { distance: 0.231, freshness: 0.25, capacity: 0.2, urgency: 0.04 },
      counterfactual: {
        opportunity_cost_score: 0.12,
        delta_total_score: -0.12,
        delta_perishables_served: -1,
        delta_perishables_spoiled: 1,
        delta_mean_km: 0.45,
      },
    },
    {
      rank: 3,
      volunteer_id: 2,
      slot_start: null,
      slot_index: null,
      feasible: false,
      hard_blockers: ["capacity too small"],
      total_score: 0.4,
      distance_score: 0.5,
      freshness_score: 0.0,
      capacity_score: 0.0,
      urgency_score: 0.2,
      contributions: { distance: 0.175, freshness: 0.0, capacity: 0.0, urgency: 0.04 },
      counterfactual: null,
    },
  ],
  displaced_by: [],
  summary: "Order #147 went to V17 at 09:00 because forcing V14 would reduce total score by 0.120.",
  compute_time_ms: 51.2,
};

const UNASSIGNED_EXPLANATION: OrderExplanation = {
  run_id: "5169297811a8",
  request_id: 2,
  status: "unassigned",
  reason_code: "outcompeted",
  chosen: null,
  alternatives: [],
  displaced_by: [
    {
      request_id: 125,
      volunteer_id: 28,
      slot_start: "15:00:00",
      slot_index: 12,
      perishable: false,
      total_score: 0.762,
      candidate_score_for_order: 0.607,
    },
  ],
  summary: "Order #2 remained unassigned (outcompeted) because #125 held its slot.",
  compute_time_ms: 0.9,
};

describe("AssignmentExplainPanel", () => {
  it("renders loading and error states cleanly", () => {
    const onRetry = vi.fn();
    const { rerender } = render(
      <AssignmentExplainPanel
        order={ORDER_147}
        explanation={null}
        loading={true}
        error={null}
        onSelectOrder={vi.fn()}
        onClose={vi.fn()}
      />
    );
    expect(screen.getByRole("status")).toHaveTextContent(/counterfactual/i);

    rerender(
      <AssignmentExplainPanel
        order={ORDER_147}
        explanation={null}
        loading={false}
        error="Request failed (500)"
        onSelectOrder={vi.fn()}
        onRetry={onRetry}
        onClose={vi.fn()}
      />
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Request failed (500)");
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("renders summary, counterfactual costs, and hard blockers for assigned orders", () => {
    render(
      <AssignmentExplainPanel
        order={ORDER_147}
        explanation={ASSIGNED_EXPLANATION}
        loading={false}
        error={null}
        onSelectOrder={vi.fn()}
        onClose={vi.fn()}
      />
    );

    expect(screen.getByRole("region", { name: "Explanation summary" })).toHaveTextContent(
      ASSIGNED_EXPLANATION.summary
    );
    expect(screen.getByText("Cost of choosing this instead")).toBeInTheDocument();
    expect(
      screen.getByText(
        "would spoil 1 more perishable, secondary score -0.120, +0.45 km/vol"
      )
    ).toBeInTheDocument();
    expect(screen.getByText("Hard-blocked: capacity too small")).toBeInTheDocument();
  });

  it("renders displaced_by orders and supports selecting one when unassigned", () => {
    const onSelectOrder = vi.fn();
    render(
      <AssignmentExplainPanel
        order={ORDER_147}
        explanation={UNASSIGNED_EXPLANATION}
        loading={false}
        error={null}
        onSelectOrder={onSelectOrder}
        onClose={vi.fn()}
      />
    );

    expect(screen.getByText("Status: Unassigned (outcompeted)")).toBeInTheDocument();
    const occupantBtn = screen.getByRole("button", { name: "Inspect occupying Order #125" });
    fireEvent.click(occupantBtn);
    expect(onSelectOrder).toHaveBeenCalledWith(125);
  });
});

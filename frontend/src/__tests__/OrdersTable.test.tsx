import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { OrdersTable } from "../components/OrdersTable";
import type { AssignmentOut, OrderOut, UnassignedOrderOut } from "../types";

const ORDERS: OrderOut[] = [
  {
    request_id: 1,
    quantity: 1,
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
    spoil_deadline: "12:00:00",
    shelf_life_min: 180,
    simulated: true,
    urgency_score: 0.25,
  },
  {
    request_id: 2,
    quantity: 2,
    perishable: false,
    pickup_lat: 40.44,
    pickup_lon: -79.99,
    pickup_earliest: "09:00:00",
    pickup_latest: "17:00:00",
    dropoff_lat: 40.45,
    dropoff_lon: -79.98,
    dropoff_earliest: "09:00:00",
    dropoff_latest: "17:00:00",
    ready_time: "10:00:00",
    spoil_deadline: "17:00:00",
    shelf_life_min: null,
    simulated: true,
    urgency_score: 0.0,
  },
];

const ASSIGNMENTS: AssignmentOut[] = [
  {
    volunteer_id: 5,
    request_id: 1,
    slot_start: "09:00:00",
    slot_index: 0,
    wave: 1,
    total_score: 0.812,
    distance_score: 0.8,
    freshness_score: 1.0,
    capacity_score: 0.5,
    urgency_score: 0.25,
    distance_km: 5.0,
    minutes_to_deadline: 180,
    runner_ups: [],
  },
];

const UNASSIGNED: UnassignedOrderOut[] = [{ request_id: 2, reason: "outcompeted" }];

describe("OrdersTable", () => {
  it("filters orders and triggers selection via keyboard-accessible button", () => {
    const onSelectOrder = vi.fn();
    render(
      <OrdersTable
        orders={ORDERS}
        assignments={ASSIGNMENTS}
        unassigned={UNASSIGNED}
        selectedOrderId={null}
        onSelectOrder={onSelectOrder}
      />
    );

    fireEvent.change(screen.getByLabelText("Filter orders by dispatch status"), {
      target: { value: "unassigned" },
    });
    expect(screen.queryByText("#1")).not.toBeInTheDocument();
    expect(screen.getByText("#2")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Explain Order #2" }));
    expect(onSelectOrder).toHaveBeenCalledWith(2);
  });
});

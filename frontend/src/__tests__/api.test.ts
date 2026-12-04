import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchAssignmentExplanation, fetchDashboardData, recomputeAssignments } from "../api";

describe("api error handling and run_id wiring", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("throws a descriptive error on non-OK HTTP responses", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("Service overloaded", { status: 503 })
    );

    await expect(fetchAssignmentExplanation(147, "run123")).rejects.toThrow(
      "Request /assignments/147/explain?run_id=run123 failed (503): Service overloaded"
    );
  });

  it("propagates network rejections cleanly", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));

    await expect(fetchDashboardData()).rejects.toThrow("Failed to fetch");
  });

  it("sends priority_mode and weights to POST /assignments on recompute", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            run_id: "abc123",
            priority_mode: "balanced",
            scenario: {},
            weights: { distance: 0.4, freshness: 0.2, capacity: 0.2, urgency: 0.2 },
            total_slots: 16,
            feasible_edges: 100,
            solve_time_ms: 12.0,
            total_assigned: 300,
            total_unassigned: 200,
            assignments: [],
            unassigned: [],
          }),
          { status: 200 }
        )
      )
      .mockResolvedValueOnce(new Response(JSON.stringify({ run_id: "abc123" }), { status: 200 }));

    await recomputeAssignments(
      { distance: 0.4, freshness: 0.2, capacity: 0.2, urgency: 0.2 },
      "balanced"
    );
    const postInit = fetchMock.mock.calls[0]?.[1];
    expect(postInit?.body).toBe(
      JSON.stringify({
        priority_mode: "balanced",
        weights: { distance: 0.4, freshness: 0.2, capacity: 0.2, urgency: 0.2 },
      })
    );
  });
});

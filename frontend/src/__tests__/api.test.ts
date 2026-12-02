import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchAssignmentExplanation, fetchDashboardData } from "../api";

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
});

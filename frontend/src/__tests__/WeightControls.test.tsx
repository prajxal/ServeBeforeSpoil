import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import {
  DEFAULT_WEIGHTS,
  SOFT_TUNED_WEIGHTS,
  STRICT_BALANCED_WEIGHTS,
  STRICT_SHORTEST_WEIGHTS,
  WeightControls,
} from "../components/WeightControls";

describe("WeightControls", () => {
  it("disables urgency slider in strict mode and commits presets with mode", () => {
    const onCommit = vi.fn();
    render(
      <WeightControls
        activeWeights={DEFAULT_WEIGHTS}
        priorityMode="strict"
        updating={false}
        reshuffledCount={null}
        onCommitWeights={onCommit}
      />
    );

    const urgencySlider = screen.getByLabelText("Spoilage Urgency");
    expect(urgencySlider).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "Shortest routes" }));
    expect(onCommit).toHaveBeenCalledWith(STRICT_SHORTEST_WEIGHTS, "strict");

    fireEvent.click(screen.getByRole("button", { name: "Balanced criteria" }));
    expect(onCommit).toHaveBeenCalledWith(STRICT_BALANCED_WEIGHTS, "strict");

    fireEvent.click(screen.getByRole("radio", { name: "Balanced" }));
    expect(onCommit).toHaveBeenCalledWith(SOFT_TUNED_WEIGHTS, "balanced");
  });

  it("commits weight updates only on release in balanced mode and warns on zero weights", () => {
    const onCommit = vi.fn();
    render(
      <WeightControls
        activeWeights={SOFT_TUNED_WEIGHTS}
        priorityMode="balanced"
        updating={false}
        reshuffledCount={null}
        onCommitWeights={onCommit}
      />
    );

    const urgencySlider = screen.getByLabelText("Spoilage Urgency");
    expect(urgencySlider).not.toBeDisabled();
    fireEvent.change(urgencySlider, { target: { value: "50" } });
    expect(onCommit).not.toHaveBeenCalled();

    fireEvent.pointerUp(urgencySlider);
    expect(onCommit).toHaveBeenCalledTimes(1);
    expect(onCommit).toHaveBeenCalledWith(
      {
        distance: 0.24,
        freshness: 0.17,
        capacity: 0.14,
        urgency: 0.5,
      },
      "balanced"
    );

    for (const label of ["Distance Proximity", "Freshness", "Capacity Fit", "Spoilage Urgency"]) {
      fireEvent.change(screen.getByLabelText(label), { target: { value: "0" } });
    }
    fireEvent.pointerUp(urgencySlider);
    expect(screen.getByRole("alert")).toHaveTextContent(
      /At least one scoring weight must be greater than 0/i
    );
  });
});

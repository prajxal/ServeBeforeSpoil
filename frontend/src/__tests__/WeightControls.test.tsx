import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { DEFAULT_WEIGHTS, WeightControls } from "../components/WeightControls";

describe("WeightControls", () => {
  it("commits weight updates only on release, not during drag", () => {
    const onCommit = vi.fn();
    render(
      <WeightControls
        activeWeights={DEFAULT_WEIGHTS}
        updating={false}
        reshuffledCount={null}
        onCommitWeights={onCommit}
      />
    );

    const urgencySlider = screen.getByLabelText("Spoilage Urgency");
    fireEvent.change(urgencySlider, { target: { value: "50" } });
    expect(onCommit).not.toHaveBeenCalled();

    fireEvent.pointerUp(urgencySlider);
    expect(onCommit).toHaveBeenCalledTimes(1);
    expect(onCommit).toHaveBeenCalledWith({
      distance: 0.24,
      freshness: 0.17,
      capacity: 0.14,
      urgency: 0.5,
    });
  });

  it("blocks commit and warns when all weights are zero", () => {
    const onCommit = vi.fn();
    render(
      <WeightControls
        activeWeights={DEFAULT_WEIGHTS}
        updating={false}
        reshuffledCount={null}
        onCommitWeights={onCommit}
      />
    );

    for (const label of ["Distance Proximity", "Freshness", "Capacity Fit", "Spoilage Urgency"]) {
      fireEvent.change(screen.getByLabelText(label), { target: { value: "0" } });
    }
    fireEvent.pointerUp(screen.getByLabelText("Spoilage Urgency"));

    expect(onCommit).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent(
      /At least one scoring weight must be greater than 0/i
    );
  });
});

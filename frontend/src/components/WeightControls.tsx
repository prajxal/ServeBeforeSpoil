import { useEffect, useId, useRef, useState } from "react";
import type { PriorityMode, WeightsDict } from "../types";

export const STRICT_DEFAULT_WEIGHTS: WeightsDict = {
  distance: 0.9,
  freshness: 0.1,
  capacity: 0.0,
  urgency: 0.0,
};

export const STRICT_SHORTEST_WEIGHTS: WeightsDict = {
  distance: 1.0,
  freshness: 0.0,
  capacity: 0.0,
  urgency: 0.0,
};

export const STRICT_BALANCED_WEIGHTS: WeightsDict = {
  distance: 0.4375,
  freshness: 0.3125,
  capacity: 0.25,
  urgency: 0.0,
};

export const SOFT_TUNED_WEIGHTS: WeightsDict = {
  distance: 0.2406,
  freshness: 0.1719,
  capacity: 0.1375,
  urgency: 0.45,
};

export const DEFAULT_WEIGHTS: WeightsDict = STRICT_DEFAULT_WEIGHTS;

interface SliderMeta {
  key: keyof WeightsDict;
  label: string;
  description: string;
}

const SLIDER_FIELDS: SliderMeta[] = [
  {
    key: "distance",
    label: "Distance Proximity",
    description: "Shorter volunteer start->pickup and drop-off->end route",
  },
  {
    key: "freshness",
    label: "Freshness",
    description: "Earlier dispatch slot after ready time before spoilage",
  },
  {
    key: "capacity",
    label: "Capacity Fit",
    description: "Order quantity matched to vehicle capacity",
  },
  {
    key: "urgency",
    label: "Spoilage Urgency",
    description: "Priority for shorter shelf-life perishable orders",
  },
];

const COMMIT_KEYS = new Set([
  "ArrowLeft",
  "ArrowRight",
  "ArrowUp",
  "ArrowDown",
  "Home",
  "End",
  "PageUp",
  "PageDown",
]);

function toPercentInts(w: WeightsDict): Record<keyof WeightsDict, number> {
  return {
    distance: Math.round(w.distance * 100),
    freshness: Math.round(w.freshness * 100),
    capacity: Math.round(w.capacity * 100),
    urgency: Math.round(w.urgency * 100),
  };
}

function fromPercentInts(p: Record<keyof WeightsDict, number>): WeightsDict {
  return {
    distance: p.distance / 100,
    freshness: p.freshness / 100,
    capacity: p.capacity / 100,
    urgency: p.urgency / 100,
  };
}

function weightsMatch(a: WeightsDict, b: WeightsDict): boolean {
  return (
    Math.abs(a.distance - b.distance) < 1e-3 &&
    Math.abs(a.freshness - b.freshness) < 1e-3 &&
    Math.abs(a.capacity - b.capacity) < 1e-3 &&
    Math.abs(a.urgency - b.urgency) < 1e-3
  );
}

interface WeightControlsProps {
  activeWeights: WeightsDict;
  priorityMode?: PriorityMode;
  updating: boolean;
  reshuffledCount: number | null;
  onCommitWeights: (weights: WeightsDict, priorityMode: PriorityMode) => void;
}

export function WeightControls({
  activeWeights,
  priorityMode = "strict",
  updating,
  reshuffledCount,
  onCommitWeights,
}: WeightControlsProps) {
  const baseId = useId();
  const [draft, setDraft] = useState<Record<keyof WeightsDict, number>>(() =>
    toPercentInts(activeWeights)
  );
  const [zeroWarning, setZeroWarning] = useState(false);
  const lastCommittedRef = useRef<string>(
    JSON.stringify({ mode: priorityMode, weights: toPercentInts(activeWeights) })
  );

  useEffect(() => {
    const synced = toPercentInts(activeWeights);
    setDraft(synced);
    lastCommittedRef.current = JSON.stringify({ mode: priorityMode, weights: synced });
    setZeroWarning(false);
  }, [activeWeights, priorityMode]);

  const draftSum = draft.distance + draft.freshness + draft.capacity + draft.urgency;
  const isStrict = priorityMode === "strict";

  function commitIfChanged(
    nextDraft: Record<keyof WeightsDict, number> = draft,
    nextMode: PriorityMode = priorityMode
  ) {
    const sum = nextDraft.distance + nextDraft.freshness + nextDraft.capacity + nextDraft.urgency;
    if (sum <= 0) {
      setZeroWarning(true);
      return;
    }
    setZeroWarning(false);
    const serialized = JSON.stringify({ mode: nextMode, weights: nextDraft });
    if (serialized === lastCommittedRef.current) {
      return;
    }
    lastCommittedRef.current = serialized;
    onCommitWeights(fromPercentInts(nextDraft), nextMode);
  }

  function applyExactPreset(preset: WeightsDict, targetMode: PriorityMode = "strict") {
    const synced = toPercentInts(preset);
    setDraft(synced);
    setZeroWarning(false);
    lastCommittedRef.current = JSON.stringify({ mode: targetMode, weights: synced });
    onCommitWeights(preset, targetMode);
  }

  function handleModeToggle(nextMode: PriorityMode) {
    if (nextMode === priorityMode) {
      return;
    }
    if (nextMode === "balanced") {
      if (draft.urgency === 0) {
        applyExactPreset(SOFT_TUNED_WEIGHTS, "balanced");
      } else {
        commitIfChanged(draft, "balanced");
      }
      return;
    }
    const zeroUrgencyDraft = { ...draft, urgency: 0 };
    const nonUrgencySum =
      zeroUrgencyDraft.distance + zeroUrgencyDraft.freshness + zeroUrgencyDraft.capacity;
    if (nonUrgencySum <= 0) {
      applyExactPreset(STRICT_DEFAULT_WEIGHTS, "strict");
    } else {
      setDraft(zeroUrgencyDraft);
      commitIfChanged(zeroUrgencyDraft, "strict");
    }
  }

  function handleReset() {
    if (isStrict) {
      applyExactPreset(STRICT_DEFAULT_WEIGHTS, "strict");
    } else {
      applyExactPreset(SOFT_TUNED_WEIGHTS, "balanced");
    }
  }

  const modeDefault = isStrict ? STRICT_DEFAULT_WEIGHTS : SOFT_TUNED_WEIGHTS;
  const isDefault = weightsMatch(activeWeights, modeDefault);
  const isDefaultPreset = isStrict && weightsMatch(activeWeights, STRICT_DEFAULT_WEIGHTS);
  const isShortestPreset = isStrict && weightsMatch(activeWeights, STRICT_SHORTEST_WEIGHTS);
  const isBalancedPreset = isStrict && weightsMatch(activeWeights, STRICT_BALANCED_WEIGHTS);

  return (
    <section
      aria-labelledby={`${baseId}-heading`}
      className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 id={`${baseId}-heading`} className="text-base font-semibold text-slate-900">
            Perishable Priority &amp; Secondary Weights
          </h2>
          <p className="text-xs text-slate-600">
            Choose Strict (spoilage-first penalty, zero tuned defaults) or Balanced mode, and release a slider to recompute slot matches.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div role="status" aria-live="polite" className="text-xs text-slate-600">
            {updating ? (
              <span className="font-medium text-blue-700">Recomputing slot matches…</span>
            ) : reshuffledCount !== null ? (
              <span>
                Updated: <strong className="text-slate-900">{reshuffledCount}</strong>{" "}
                {reshuffledCount === 1 ? "order" : "orders"} changed assignment
              </span>
            ) : null}
          </div>

          <button
            type="button"
            onClick={handleReset}
            disabled={updating || isDefault}
            className="min-h-8 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Reset to Defaults
          </button>
        </div>
      </div>

      <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-md border border-slate-200 bg-slate-50/70 px-3 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-700">Perishable priority:</span>
          <div
            role="radiogroup"
            aria-label="Perishable priority mode"
            className="inline-flex rounded-md border border-slate-300 bg-white p-0.5"
          >
            <button
              type="button"
              role="radio"
              aria-checked={isStrict}
              disabled={updating}
              onClick={() => handleModeToggle("strict")}
              className={`rounded px-2.5 py-1 text-xs font-medium transition ${
                isStrict
                  ? "bg-blue-700 text-white"
                  : "text-slate-700 hover:bg-slate-100"
              }`}
            >
              Strict
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={!isStrict}
              disabled={updating}
              onClick={() => handleModeToggle("balanced")}
              className={`rounded px-2.5 py-1 text-xs font-medium transition ${
                !isStrict
                  ? "bg-blue-700 text-white"
                  : "text-slate-700 hover:bg-slate-100"
              }`}
            >
              Balanced
            </button>
          </div>
          <span className="text-[11px] text-slate-500">
            {isStrict
              ? "Skip penalty N+1 minimizes spoilage first."
              : "Soft penalty 0; urgency slider active."}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-600">Strict presets:</span>
          <button
            type="button"
            disabled={updating || isDefaultPreset}
            onClick={() => applyExactPreset(STRICT_DEFAULT_WEIGHTS, "strict")}
            className={`rounded-md border px-2.5 py-1 text-xs font-medium transition ${
              isDefaultPreset
                ? "border-blue-600 bg-blue-50 text-blue-900"
                : "border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
            }`}
          >
            Fresh &amp; short (default)
          </button>
          <button
            type="button"
            disabled={updating || isShortestPreset}
            onClick={() => applyExactPreset(STRICT_SHORTEST_WEIGHTS, "strict")}
            className={`rounded-md border px-2.5 py-1 text-xs font-medium transition ${
              isShortestPreset
                ? "border-blue-600 bg-blue-50 text-blue-900"
                : "border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
            }`}
          >
            Shortest routes
          </button>
          <button
            type="button"
            disabled={updating || isBalancedPreset}
            onClick={() => applyExactPreset(STRICT_BALANCED_WEIGHTS, "strict")}
            className={`rounded-md border px-2.5 py-1 text-xs font-medium transition ${
              isBalancedPreset
                ? "border-blue-600 bg-blue-50 text-blue-900"
                : "border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
            }`}
          >
            Balanced criteria
          </button>
        </div>
      </div>

      <fieldset className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <legend className="sr-only">Scoring component weights</legend>
        {SLIDER_FIELDS.map((field) => {
          const inputId = `${baseId}-${field.key}`;
          const descId = `${inputId}-desc`;
          const rawVal = draft[field.key];
          const normalizedPct = draftSum > 0 ? Math.round((rawVal / draftSum) * 100) : 0;
          const sliderDisabled = isStrict && field.key === "urgency";
          const urgencyTooltip = sliderDisabled
            ? "Urgency is disabled in strict mode because urgency is order-constant and perishable priority is enforced by the skip penalty."
            : undefined;

          return (
            <div
              key={field.key}
              title={urgencyTooltip}
              className={`rounded-md border p-3 ${
                sliderDisabled
                  ? "border-slate-200 bg-slate-100/70 opacity-75"
                  : "border-slate-200 bg-slate-50/70"
              }`}
            >
              <div className="flex items-baseline justify-between gap-2">
                <label
                  htmlFor={inputId}
                  className="text-sm font-medium text-slate-900"
                >
                  {field.label}
                </label>
                <span className="text-xs font-semibold tabular-nums text-blue-700">
                  {sliderDisabled ? "Disabled" : `${normalizedPct}% share`}
                </span>
              </div>
              <p id={descId} className="mt-0.5 text-xs text-slate-600">
                {sliderDisabled
                  ? "Order-constant; priority is enforced by strict skip penalty."
                  : field.description}
              </p>
              <div className="mt-2 flex items-center gap-2">
                <input
                  id={inputId}
                  name={field.key}
                  type="range"
                  min={0}
                  max={100}
                  step={1}
                  disabled={sliderDisabled}
                  title={urgencyTooltip}
                  value={rawVal}
                  aria-describedby={descId}
                  aria-valuetext={
                    sliderDisabled
                      ? "Disabled in strict priority mode"
                      : `${rawVal} raw weight, ${normalizedPct} percent share`
                  }
                  onChange={(e) => {
                    const nextVal = Number(e.target.value);
                    setDraft((prev) => ({ ...prev, [field.key]: nextVal }));
                  }}
                  onPointerUp={() => {
                    if (!sliderDisabled) {
                      commitIfChanged();
                    }
                  }}
                  onKeyUp={(e) => {
                    if (!sliderDisabled && COMMIT_KEYS.has(e.key)) {
                      commitIfChanged();
                    }
                  }}
                  onBlur={() => {
                    if (!sliderDisabled) {
                      commitIfChanged();
                    }
                  }}
                  className="w-full cursor-pointer disabled:cursor-not-allowed"
                />
                <span className="w-8 text-right text-xs font-medium tabular-nums text-slate-700">
                  {rawVal}
                </span>
              </div>
            </div>
          );
        })}
      </fieldset>

      {zeroWarning && (
        <p role="alert" className="mt-2 text-xs font-medium text-amber-700">
          At least one scoring weight must be greater than 0 before recalculating assignments.
        </p>
      )}
    </section>
  );
}

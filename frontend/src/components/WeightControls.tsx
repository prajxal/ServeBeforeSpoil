import { useEffect, useId, useRef, useState } from "react";
import type { WeightsDict } from "../types";

export const DEFAULT_WEIGHTS: WeightsDict = {
  distance: 0.2406,
  freshness: 0.1719,
  capacity: 0.1375,
  urgency: 0.45,
};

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

interface WeightControlsProps {
  activeWeights: WeightsDict;
  updating: boolean;
  reshuffledCount: number | null;
  onCommitWeights: (weights: WeightsDict) => void;
}

export function WeightControls({
  activeWeights,
  updating,
  reshuffledCount,
  onCommitWeights,
}: WeightControlsProps) {
  const baseId = useId();
  const [draft, setDraft] = useState<Record<keyof WeightsDict, number>>(() =>
    toPercentInts(activeWeights)
  );
  const [zeroWarning, setZeroWarning] = useState(false);
  const lastCommittedRef = useRef<string>(JSON.stringify(toPercentInts(activeWeights)));

  useEffect(() => {
    const synced = toPercentInts(activeWeights);
    setDraft(synced);
    lastCommittedRef.current = JSON.stringify(synced);
    setZeroWarning(false);
  }, [activeWeights]);

  const draftSum = draft.distance + draft.freshness + draft.capacity + draft.urgency;

  function commitIfChanged(nextDraft: Record<keyof WeightsDict, number> = draft) {
    const sum = nextDraft.distance + nextDraft.freshness + nextDraft.capacity + nextDraft.urgency;
    if (sum <= 0) {
      setZeroWarning(true);
      return;
    }
    setZeroWarning(false);
    const serialized = JSON.stringify(nextDraft);
    if (serialized === lastCommittedRef.current) {
      return;
    }
    lastCommittedRef.current = serialized;
    onCommitWeights(fromPercentInts(nextDraft));
  }

  function handleReset() {
    const defaults = toPercentInts(DEFAULT_WEIGHTS);
    setDraft(defaults);
    setZeroWarning(false);
    lastCommittedRef.current = JSON.stringify(defaults);
    onCommitWeights(DEFAULT_WEIGHTS);
  }

  const defaultDraft = toPercentInts(DEFAULT_WEIGHTS);
  const isDefault =
    draft.distance === defaultDraft.distance &&
    draft.freshness === defaultDraft.freshness &&
    draft.capacity === defaultDraft.capacity &&
    draft.urgency === defaultDraft.urgency;

  return (
    <section
      aria-labelledby={`${baseId}-heading`}
      className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 id={`${baseId}-heading`} className="text-base font-semibold text-slate-900">
            What-If Scoring Weights
          </h2>
          <p className="text-xs text-slate-600">
            Adjust slider priorities and release to recompute exact slot-based volunteer–order assignments across the day.
          </p>
        </div>

        <div className="flex items-center gap-3">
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

      <fieldset className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <legend className="sr-only">Scoring component weights</legend>
        {SLIDER_FIELDS.map((field) => {
          const inputId = `${baseId}-${field.key}`;
          const descId = `${inputId}-desc`;
          const rawVal = draft[field.key];
          const normalizedPct = draftSum > 0 ? Math.round((rawVal / draftSum) * 100) : 0;

          return (
            <div
              key={field.key}
              className="rounded-md border border-slate-200 bg-slate-50/70 p-3"
            >
              <div className="flex items-baseline justify-between gap-2">
                <label
                  htmlFor={inputId}
                  className="text-sm font-medium text-slate-900"
                >
                  {field.label}
                </label>
                <span className="text-xs font-semibold tabular-nums text-blue-700">
                  {normalizedPct}% share
                </span>
              </div>
              <p id={descId} className="mt-0.5 text-xs text-slate-600">
                {field.description}
              </p>
              <div className="mt-2 flex items-center gap-2">
                <input
                  id={inputId}
                  name={field.key}
                  type="range"
                  min={0}
                  max={100}
                  step={1}
                  value={rawVal}
                  aria-describedby={descId}
                  aria-valuetext={`${rawVal} raw weight, ${normalizedPct} percent share`}
                  onChange={(e) => {
                    const nextVal = Number(e.target.value);
                    setDraft((prev) => ({ ...prev, [field.key]: nextVal }));
                  }}
                  onPointerUp={() => commitIfChanged()}
                  onKeyUp={(e) => {
                    if (COMMIT_KEYS.has(e.key)) {
                      commitIfChanged();
                    }
                  }}
                  onBlur={() => commitIfChanged()}
                  className="w-full cursor-pointer"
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

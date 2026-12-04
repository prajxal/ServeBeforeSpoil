import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import {
  fetchAssignmentExplanation,
  fetchDashboardData,
  fetchEvaluationSuite,
  recomputeAssignments,
  type DashboardData,
} from "./api";
import { DashboardGuide } from "./components/DashboardGuide";
import { DispatchTimeline } from "./components/DispatchTimeline";
import { KpiCards } from "./components/KpiCards";
import { OrdersTable } from "./components/OrdersTable";
import { WeightControls } from "./components/WeightControls";
import type {
  EvaluationSuiteData,
  OrderExplanation,
  PriorityMode,
  WeightsDict,
} from "./types";

const DispatchMap = lazy(() =>
  import("./components/DispatchMap").then((m) => ({ default: m.DispatchMap }))
);
const AssignmentExplainPanel = lazy(() =>
  import("./components/AssignmentExplainPanel").then((m) => ({
    default: m.AssignmentExplainPanel,
  }))
);
const EvaluationSection = lazy(() =>
  import("./components/EvaluationSection").then((m) => ({
    default: m.EvaluationSection,
  }))
);
const AnalyticsCharts = lazy(() =>
  import("./components/AnalyticsCharts").then((m) => ({
    default: m.AnalyticsCharts,
  }))
);

function SectionPlaceholder({ label }: { label: string }) {
  return (
    <div
      role="status"
      className="rounded-lg border border-slate-200 bg-white p-6 text-xs text-slate-500 shadow-xs"
    >
      Loading {label}…
    </div>
  );
}

function DashboardSkeleton() {
  return (
    <div aria-busy="true" className="space-y-6">
      <div
        role="status"
        className="rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm text-slate-600"
      >
        Loading orders, volunteer shifts, and slot-based dispatch assignments…
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {Array.from({ length: 6 }, (_, idx) => (
          <div
            key={idx}
            className="h-24 animate-pulse rounded-lg border border-slate-200 bg-white p-4"
          >
            <div className="h-3 w-24 rounded bg-slate-200" />
            <div className="mt-3 h-6 w-16 rounded bg-slate-200" />
            <div className="mt-2 h-2.5 w-32 rounded bg-slate-100" />
          </div>
        ))}
      </div>

      <div className="h-32 animate-pulse rounded-lg border border-slate-200 bg-white p-4" />
      <div className="h-[460px] animate-pulse rounded-lg border border-slate-200 bg-white p-4" />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="h-72 animate-pulse rounded-lg border border-slate-200 bg-white p-4" />
        <div className="h-72 animate-pulse rounded-lg border border-slate-200 bg-white p-4" />
      </div>
    </div>
  );
}

export function App() {
  const [data, setData] = useState<DashboardData | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const [evaluation, setEvaluation] = useState<EvaluationSuiteData | null>(null);
  const [evalLoading, setEvalLoading] = useState(true);
  const [evalError, setEvalError] = useState<string | null>(null);

  const [updatingWeights, setUpdatingWeights] = useState(false);
  const [recomputeError, setRecomputeError] = useState<string | null>(null);
  const [reshuffledCount, setReshuffledCount] = useState<number | null>(null);

  const [selectedOrderId, setSelectedOrderId] = useState<number | null>(null);
  const [explanation, setExplanation] = useState<OrderExplanation | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);
  const [explainNonce, setExplainNonce] = useState(0);

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    setEvalLoading(true);
    setEvalError(null);

    try {
      const res = await fetchDashboardData();
      setData(res);
      setRecomputeError(null);
    } catch (err: unknown) {
      setLoadError(
        err instanceof Error ? err.message : "Failed to connect to the backend API."
      );
    } finally {
      setLoading(false);
    }

    try {
      const evalRes = await fetchEvaluationSuite();
      setEvaluation(evalRes);
    } catch (err: unknown) {
      setEvalError(
        err instanceof Error ? err.message : "Failed to load evaluation suite."
      );
    } finally {
      setEvalLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadDashboard();
  }, [loadDashboard]);

  const activeRunId = data?.assignments.run_id ?? null;

  useEffect(() => {
    if (selectedOrderId === null || !activeRunId) {
      setExplanation(null);
      setExplainError(null);
      setExplainLoading(false);
      return;
    }

    let active = true;
    setExplainLoading(true);
    setExplainError(null);
    fetchAssignmentExplanation(selectedOrderId, activeRunId)
      .then((res) => {
        if (active) {
          setExplanation(res);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setExplainError(
            err instanceof Error ? err.message : "Failed to load match explanation."
          );
        }
      })
      .finally(() => {
        if (active) {
          setExplainLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, [selectedOrderId, activeRunId, explainNonce]);

  async function handleCommitWeights(
    weights: WeightsDict,
    priorityMode: PriorityMode = data?.metrics.priority_mode ?? "strict"
  ) {
    if (!data) {
      return;
    }

    const prevMap = new Map(
      data.assignments.assignments.map((a) => [
        a.request_id,
        `${a.volunteer_id}:${a.slot_index}`,
      ])
    );

    setUpdatingWeights(true);
    setRecomputeError(null);
    try {
      const updated = await recomputeAssignments(weights, priorityMode);
      let changed = 0;
      for (const a of updated.assignments.assignments) {
        if (prevMap.get(a.request_id) !== `${a.volunteer_id}:${a.slot_index}`) {
          changed += 1;
        }
      }

      setReshuffledCount(changed);
      setData((prev) =>
        prev
          ? {
              ...prev,
              assignments: updated.assignments,
              metrics: updated.metrics,
            }
          : prev
      );
    } catch (err: unknown) {
      setRecomputeError(
        err instanceof Error ? err.message : "Failed to recompute assignments."
      );
    } finally {
      setUpdatingWeights(false);
    }
  }

  const selectedOrder =
    data && selectedOrderId !== null
      ? data.orders.find((o) => o.request_id === selectedOrderId) ?? null
      : null;

  const isEmptyDataset =
    data !== null && (data.orders.length === 0 || data.volunteers.length === 0);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900">
              ServeBeforeSpoil Dispatch Dashboard
            </h1>
            <p className="mt-1 text-sm text-slate-600">
              Perishable food rescue matching overview across discrete dispatch slots, volunteer shifts, and spoilage deadlines.
            </p>
          </div>
          {data && (
            <div className="flex flex-wrap items-center gap-2">
              <span
                title={
                  data.metrics.priority_mode === "strict"
                    ? "Strict mode enforces perishable priority via skip penalty N_orders + 1"
                    : "Balanced mode optimizes weighted total_score without a skip penalty"
                }
                className="inline-flex items-center rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-xs font-semibold text-blue-900"
              >
                {data.metrics.priority_mode === "strict"
                  ? "Strict priority (default)"
                  : "Balanced priority"}
              </span>
              {data.assignments.scenario.simulated ? (
                <span
                  title="Ready times and perishable shelf lives are simulated on top of the FoodGo CSVs"
                  className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-900"
                >
                  Simulated scenario · seed {data.assignments.scenario.seed} ·{" "}
                  {data.assignments.scenario.slot_minutes}m slots
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-300 bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-800">
                  Dataset as-is · {data.assignments.scenario.slot_minutes}m slots
                </span>
              )}
            </div>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        <DashboardGuide />

        {loading && <DashboardSkeleton />}

        {!loading && loadError && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-900"
          >
            <div>
              <p className="font-semibold">Backend service unavailable</p>
              <p className="mt-1 text-xs text-red-800">
                {loadError}. Start the API via <code>make dev-backend</code> or{" "}
                <code>docker compose up</code> and retry.
              </p>
            </div>
            <button
              type="button"
              onClick={() => void loadDashboard()}
              className="min-h-8 rounded-md border border-red-300 bg-white px-3 py-1.5 text-xs font-semibold text-red-800 hover:bg-red-100"
            >
              Retry Connection
            </button>
          </div>
        )}

        {!loading && !loadError && isEmptyDataset && (
          <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-700">
            No cleaned orders or volunteers were returned by the backend. Run the data cleaning pipeline first.
          </div>
        )}

        {!loading && !loadError && data && !isEmptyDataset && (
          <>
            {recomputeError && (
              <div
                role="alert"
                className="flex items-center justify-between gap-3 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-900"
              >
                <span>
                  <strong>Weight update failed:</strong> {recomputeError}
                </span>
                <button
                  type="button"
                  onClick={() => setRecomputeError(null)}
                  className="rounded border border-amber-300 bg-white px-2 py-1 font-medium text-amber-900 hover:bg-amber-100"
                >
                  Dismiss
                </button>
              </div>
            )}

            <KpiCards metrics={data.metrics} />

            <WeightControls
              activeWeights={data.metrics.active_weights}
              priorityMode={data.metrics.priority_mode}
              updating={updatingWeights}
              reshuffledCount={reshuffledCount}
              onCommitWeights={handleCommitWeights}
            />

            <div
              className={
                selectedOrderId !== null
                  ? "grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_440px] lg:items-start"
                  : ""
              }
            >
              <Suspense fallback={<SectionPlaceholder label="dispatch map" />}>
                <DispatchMap
                  orders={data.orders}
                  volunteers={data.volunteers}
                  assignments={data.assignments.assignments}
                  unassigned={data.assignments.unassigned}
                  selectedOrderId={selectedOrderId}
                  onSelectOrder={setSelectedOrderId}
                />
              </Suspense>

              {selectedOrderId !== null && (
                <Suspense fallback={<SectionPlaceholder label="order explanation" />}>
                  <AssignmentExplainPanel
                    order={selectedOrder}
                    explanation={explanation}
                    loading={explainLoading}
                    error={explainError}
                    onSelectOrder={setSelectedOrderId}
                    onRetry={() => setExplainNonce((n) => n + 1)}
                    onClose={() => setSelectedOrderId(null)}
                  />
                </Suspense>
              )}
            </div>

            <OrdersTable
              orders={data.orders}
              assignments={data.assignments.assignments}
              unassigned={data.assignments.unassigned}
              selectedOrderId={selectedOrderId}
              onSelectOrder={setSelectedOrderId}
            />

            <DispatchTimeline
              volunteers={data.volunteers}
              orders={data.orders}
              assignments={data.assignments.assignments}
              scenario={data.assignments.scenario}
              selectedOrderId={selectedOrderId}
              onSelectOrder={setSelectedOrderId}
            />

            <Suspense fallback={<SectionPlaceholder label="evaluation charts" />}>
              <EvaluationSection
                evaluation={evaluation}
                loading={evalLoading}
                error={evalError}
                metrics={data.metrics}
              />
            </Suspense>

            <Suspense fallback={<SectionPlaceholder label="analytics charts" />}>
              <AnalyticsCharts
                orders={data.orders}
                volunteers={data.volunteers}
                assignments={data.assignments.assignments}
              />
            </Suspense>
          </>
        )}
      </main>
    </div>
  );
}

export default App;

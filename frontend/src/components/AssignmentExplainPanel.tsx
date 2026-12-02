import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  AssignmentExplanationResponse,
  OrderOut,
  UnassignedOrderOut,
} from "../types";

interface AssignmentExplainPanelProps {
  order: OrderOut | null;
  unassignedEntry: UnassignedOrderOut | null;
  explanation: AssignmentExplanationResponse | null;
  loading: boolean;
  error: string | null;
  onClose: () => void;
}

const COMPONENT_META = [
  { key: "distance_score", label: "Proximity (Distance)", color: "#2563eb" },
  { key: "freshness_score", label: "Freshness", color: "#059669" },
  { key: "capacity_score", label: "Capacity Match", color: "#7c3aed" },
  { key: "urgency_score", label: "Order Urgency", color: "#d97706" },
] as const;

export function AssignmentExplainPanel({
  order,
  unassignedEntry,
  explanation,
  loading,
  error,
  onClose,
}: AssignmentExplainPanelProps) {
  const chosenChartData = explanation
    ? COMPONENT_META.map((item) => ({
        name: item.label,
        score: Number(explanation.chosen[item.key].toFixed(3)),
        color: item.color,
      }))
    : [];

  return (
    <aside
      aria-labelledby="explain-panel-title"
      className="flex flex-col rounded-lg border border-slate-200 bg-white p-4 shadow-xs"
    >
      <div className="flex items-start justify-between gap-3 border-b border-slate-200 pb-3">
        <div>
          <h2 id="explain-panel-title" className="text-base font-semibold text-slate-900">
            {explanation
              ? `Match Explanation: Order #${explanation.request_id}`
              : unassignedEntry
              ? `Unassigned Order #${unassignedEntry.request_id}`
              : "Match Explanation"}
          </h2>
          {explanation && order && (
            <p className="mt-0.5 text-xs text-slate-600">
              Assigned to <strong>Volunteer V{explanation.chosen.volunteer_id}</strong> · Slot{" "}
              <strong>{explanation.slot_start.slice(0, 5)}</strong> (Wave {explanation.wave}) ·{" "}
              {order.quantity} {order.quantity === 1 ? "unit" : "units"} ·{" "}
              {order.perishable ? "Perishable" : "Non-perishable"} ·{" "}
              {explanation.chosen.distance_km.toFixed(2)} km route ·{" "}
              {explanation.minutes_to_deadline} min to deadline
            </p>
          )}
          {unassignedEntry && order && (
            <p className="mt-0.5 text-xs text-slate-600">
              {order.quantity} {order.quantity === 1 ? "unit" : "units"} ·{" "}
              {order.perishable ? "Perishable" : "Non-perishable"} · Window{" "}
              {order.ready_time.slice(0, 5)}–{order.spoil_deadline.slice(0, 5)}
              {order.simulated ? " (simulated)" : ""}
            </p>
          )}
        </div>

        <button
          type="button"
          onClick={onClose}
          aria-label="Close explanation panel"
          className="min-h-8 min-w-8 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          Close
        </button>
      </div>

      {unassignedEntry && !loading && (
        <div className="mt-4 rounded-md border border-red-200 bg-red-50/70 p-3 text-xs leading-relaxed text-red-900">
          <p className="font-semibold">
            Status: Unserved (<code>{unassignedEntry.reason}</code>)
          </p>
          <p className="mt-1 text-red-800">
            {unassignedEntry.reason === "no_feasible_slot"
              ? "No volunteer shift covers a slot between this order's ready time and spoilage deadline with sufficient vehicle capacity."
              : "Feasible volunteer slots existed for this order, but higher-scoring orders filled all compatible slots in the global assignment."}
          </p>
        </div>
      )}

      {loading && (
        <div className="py-8 text-sm text-slate-600">
          Loading score breakdown and runner-up explanations…
        </div>
      )}

      {error && (
        <div role="alert" className="mt-3 rounded-md border border-red-200 bg-red-50 p-3 text-xs text-red-800">
          {error}
        </div>
      )}

      {!loading && !error && !unassignedEntry && explanation && (
        <div className="mt-4 space-y-5">
          {/* 1. Chosen volunteer's 4 component scores as a horizontal bar chart */}
          <figure>
            <figcaption className="mb-1 flex items-baseline justify-between text-xs font-semibold uppercase tracking-wide text-slate-600">
              <span>
                Chosen Volunteer (V{explanation.chosen.volunteer_id} @ {explanation.chosen.slot_start.slice(0, 5)})
              </span>
              <span className="tabular-nums text-slate-900">
                Total: {explanation.chosen.total_score.toFixed(3)}
              </span>
            </figcaption>
            <div className="h-44 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chosenChartData}
                  layout="vertical"
                  margin={{ top: 6, right: 20, left: 6, bottom: 6 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                  <XAxis
                    type="number"
                    domain={[0, 1]}
                    ticks={[0, 0.25, 0.5, 0.75, 1]}
                    tick={{ fontSize: 11, fill: "#475569" }}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={126}
                    tick={{ fontSize: 11, fill: "#1e293b" }}
                  />
                  <Tooltip
                    formatter={(val) =>
                      typeof val === "number" ? val.toFixed(3) : String(val)
                    }
                  />
                  <Bar dataKey="score" name="Score" barSize={18} radius={[0, 4, 4, 0]}>
                    {chosenChartData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </figure>

          {/* 2. Side-by-side comparison table: Chosen vs. Top-2 Runner-Ups */}
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
              Side-by-Side Candidate Comparison
            </h3>
            <div className="overflow-x-auto rounded-md border border-slate-200">
              <table className="w-full border-collapse text-left text-xs">
                <caption className="sr-only">
                  Component score comparison between chosen volunteer and top 2 runner-ups
                </caption>
                <thead className="bg-slate-50 text-slate-700">
                  <tr>
                    <th scope="col" className="px-2.5 py-2 font-semibold">
                      Metric
                    </th>
                    <th scope="col" className="px-2.5 py-2 font-semibold text-emerald-800">
                      Chosen (V{explanation.chosen.volunteer_id})
                    </th>
                    {explanation.runner_ups.map((ru) => (
                      <th key={ru.volunteer_id} scope="col" className="px-2.5 py-2 font-semibold text-slate-700">
                        #{ru.rank} (V{ru.volunteer_id})
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 tabular-nums">
                  <tr className="bg-slate-50/40 font-semibold">
                    <th scope="row" className="px-2.5 py-1.5 font-semibold text-slate-800">
                      Total Score
                    </th>
                    <td className="px-2.5 py-1.5 text-emerald-800">
                      {explanation.chosen.total_score.toFixed(3)}
                    </td>
                    {explanation.runner_ups.map((ru) => (
                      <td key={ru.volunteer_id} className="px-2.5 py-1.5 text-slate-800">
                        {ru.total_score.toFixed(3)}
                      </td>
                    ))}
                  </tr>
                  {COMPONENT_META.map((item) => (
                    <tr key={item.key}>
                      <th scope="row" className="px-2.5 py-1.5 font-medium text-slate-700">
                        {item.label}
                      </th>
                      <td className="px-2.5 py-1.5 text-slate-900">
                        {explanation.chosen[item.key].toFixed(3)}
                      </td>
                      {explanation.runner_ups.map((ru) => (
                        <td key={ru.volunteer_id} className="px-2.5 py-1.5 text-slate-700">
                          {ru[item.key].toFixed(3)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* 3. Natural-language "Why" reasons for each runner-up */}
          <div>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
              Why Not the Runner-Ups?
            </h3>
            <ul className="space-y-2">
              {explanation.runner_ups.map((ru) => (
                <li
                  key={ru.volunteer_id}
                  className="rounded-md border border-slate-200 bg-slate-50 p-2.5 text-xs leading-relaxed text-slate-800"
                >
                  {ru.reason}
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </aside>
  );
}

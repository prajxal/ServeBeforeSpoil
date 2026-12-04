import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  AlternativeExplanation,
  OrderExplanation,
  OrderOut,
} from "../types";

interface AssignmentExplainPanelProps {
  order: OrderOut | null;
  explanation: OrderExplanation | null;
  loading: boolean;
  error: string | null;
  onSelectOrder: (orderId: number) => void;
  onRetry?: () => void;
  onClose: () => void;
}

function formatCounterfactualCost(alt: AlternativeExplanation): string {
  if (!alt.feasible) {
    return `Hard-blocked: ${alt.hard_blockers.join(", ")}`;
  }
  if (!alt.counterfactual) {
    return "Counterfactual skipped";
  }
  const cf = alt.counterfactual;
  const parts: string[] = [];
  if (cf.delta_perishables_spoiled > 0) {
    const k = cf.delta_perishables_spoiled;
    parts.push(`would spoil ${k} more perishable${k === 1 ? "" : "s"}`);
    if (Math.abs(cf.delta_total_score) >= 1e-4) {
      const sign = cf.delta_total_score > 0 ? "+" : "";
      parts.push(`secondary score ${sign}${cf.delta_total_score.toFixed(3)}`);
    }
  } else {
    if (cf.delta_total_score <= -1e-4) {
      parts.push(`would reduce total score by ${Math.abs(cf.delta_total_score).toFixed(3)}`);
    } else if (cf.delta_total_score >= 1e-4) {
      parts.push(`would change total score by +${cf.delta_total_score.toFixed(3)}`);
    } else {
      parts.push("leaves total score unchanged");
    }
    if (cf.delta_perishables_spoiled < 0) {
      parts.push(`${cf.delta_perishables_spoiled} perishable spoiled`);
    }
  }
  if (Math.abs(cf.delta_mean_km) >= 0.01) {
    const sign = cf.delta_mean_km > 0 ? "+" : "";
    parts.push(`${sign}${cf.delta_mean_km.toFixed(2)} km/vol`);
  }
  return parts.join(", ");
}

export function AssignmentExplainPanel({
  order,
  explanation,
  loading,
  error,
  onSelectOrder,
  onRetry,
  onClose,
}: AssignmentExplainPanelProps) {
  const stackedData =
    explanation && explanation.status === "assigned" && explanation.chosen
      ? [
          {
            candidate: `Chosen V${explanation.chosen.volunteer_id}`,
            distance: Number(explanation.chosen.contributions.distance.toFixed(3)),
            freshness: Number(explanation.chosen.contributions.freshness.toFixed(3)),
            capacity: Number(explanation.chosen.contributions.capacity.toFixed(3)),
            urgency: Number(explanation.chosen.contributions.urgency.toFixed(3)),
          },
          ...explanation.alternatives.map((alt) => ({
            candidate: `Alt V${alt.volunteer_id}${alt.feasible ? "" : " (X)"}`,
            distance: Number(alt.contributions.distance.toFixed(3)),
            freshness: Number(alt.contributions.freshness.toFixed(3)),
            capacity: Number(alt.contributions.capacity.toFixed(3)),
            urgency: Number(alt.contributions.urgency.toFixed(3)),
          })),
        ]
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
              ? explanation.status === "assigned"
                ? `Match Explanation: Order #${explanation.request_id}`
                : `Unassigned Order #${explanation.request_id}`
              : order
              ? `Order #${order.request_id}`
              : "Order Explanation"}
          </h2>
          {explanation?.chosen && order && (
            <p className="mt-0.5 text-xs text-slate-600">
              Assigned to <strong>Volunteer V{explanation.chosen.volunteer_id}</strong> · Slot{" "}
              <strong>{explanation.chosen.slot_start.slice(0, 5)}</strong> (Wave{" "}
              {explanation.chosen.wave}) · {order.quantity}{" "}
              {order.quantity === 1 ? "unit" : "units"} ·{" "}
              {order.perishable ? "Perishable" : "Non-perishable"} ·{" "}
              {explanation.chosen.distance_km.toFixed(2)} km route ·{" "}
              {explanation.chosen.minutes_to_deadline}m to deadline
            </p>
          )}
          {explanation?.status === "unassigned" && order && (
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
          className="min-h-8 min-w-8 shrink-0 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 focus:outline-none focus:ring-2 focus:ring-blue-600"
        >
          Close
        </button>
      </div>

      {loading && (
        <div
          role="status"
          aria-busy="true"
          className="py-8 text-sm text-slate-600"
        >
          Computing counterfactual opportunity costs and feasibility checks…
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="mt-3 flex items-center justify-between gap-2 rounded-md border border-red-200 bg-red-50 p-3 text-xs text-red-800"
        >
          <span>{error}</span>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="shrink-0 rounded border border-red-300 bg-white px-2 py-1 font-semibold text-red-800 hover:bg-red-100 focus:outline-none focus:ring-2 focus:ring-red-600"
            >
              Retry
            </button>
          )}
        </div>
      )}

      {!loading && !error && explanation && (
        <div className="mt-4 space-y-5">
          {/* 1. Deterministic Summary Sentence at Top */}
          <div
            role="region"
            aria-label="Explanation summary"
            className={`rounded-md border p-3 text-xs leading-relaxed ${
              explanation.status === "assigned"
                ? "border-blue-200 bg-blue-50/70 text-slate-900"
                : "border-rose-200 bg-rose-50/70 text-rose-950"
            }`}
          >
            <div className="mb-1 flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                Why This Outcome
              </span>
              <span className="text-[10px] tabular-nums text-slate-500">
                {explanation.compute_time_ms.toFixed(1)} ms
              </span>
            </div>
            <p>{explanation.summary}</p>
          </div>

          {/* 2. Assigned Order View: Stacked Bar + Alternatives Table */}
          {explanation.status === "assigned" && explanation.chosen && (
            <>
              <figure>
                <figcaption className="mb-1 flex flex-wrap items-baseline justify-between gap-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                  <span>Weighted Component Contributions</span>
                  <span className="tabular-nums text-slate-900">
                    Chosen Total: {explanation.chosen.total_score.toFixed(3)}
                  </span>
                </figcaption>
                <div className="h-48 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={stackedData}
                      layout="vertical"
                      margin={{ top: 6, right: 16, left: 6, bottom: 6 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                      <XAxis
                        type="number"
                        domain={[0, 1]}
                        ticks={[0, 0.25, 0.5, 0.75, 1]}
                        tick={{ fontSize: 10, fill: "#475569" }}
                      />
                      <YAxis
                        type="category"
                        dataKey="candidate"
                        width={96}
                        tick={{ fontSize: 10, fill: "#1e293b" }}
                      />
                      <Tooltip
                        formatter={(val) =>
                          typeof val === "number" ? val.toFixed(3) : String(val)
                        }
                      />
                      <Legend wrapperStyle={{ fontSize: 10 }} />
                      <Bar dataKey="distance" name="Distance" stackId="c" fill="#0072B2" />
                      <Bar dataKey="freshness" name="Freshness" stackId="c" fill="#009E73" />
                      <Bar dataKey="capacity" name="Capacity" stackId="c" fill="#CC79A7" />
                      <Bar
                        dataKey="urgency"
                        name="Urgency"
                        stackId="c"
                        fill="#D55E00"
                        radius={[0, 3, 3, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </figure>

              <div>
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Alternatives &amp; Counterfactual Opportunity Cost
                </h3>
                <div className="overflow-x-auto rounded-md border border-slate-200">
                  <table
                    aria-label="Alternative volunteers and cost of choosing each instead"
                    className="w-full border-collapse text-left text-xs"
                  >
                    <thead className="bg-slate-50 text-slate-700">
                      <tr>
                        <th scope="col" className="px-2 py-2 font-semibold">
                          Candidate
                        </th>
                        <th scope="col" className="px-2 py-2 font-semibold">
                          Score
                        </th>
                        <th scope="col" className="px-2 py-2 font-semibold">
                          Cost of choosing this instead
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      <tr className="bg-emerald-50/40">
                        <th scope="row" className="px-2 py-2 font-semibold text-emerald-900">
                          Chosen V{explanation.chosen.volunteer_id}
                          <div className="text-[10px] font-normal text-slate-600">
                            Slot {explanation.chosen.slot_start.slice(0, 5)}
                          </div>
                        </th>
                        <td className="px-2 py-2 font-semibold tabular-nums text-emerald-900">
                          {explanation.chosen.total_score.toFixed(3)}
                        </td>
                        <td className="px-2 py-2 text-[11px] text-emerald-800">
                          Actual global optimum (0.000 score reduction)
                        </td>
                      </tr>
                      {explanation.alternatives.map((alt) => (
                        <tr key={`${alt.rank}-${alt.volunteer_id}`}>
                          <th scope="row" className="px-2 py-2 font-medium text-slate-800">
                            #{alt.rank} V{alt.volunteer_id}
                            <div className="text-[10px] font-normal text-slate-500">
                              {alt.slot_start
                                ? `Slot ${alt.slot_start.slice(0, 5)}`
                                : "Blocked"}
                            </div>
                          </th>
                          <td className="px-2 py-2 tabular-nums text-slate-800">
                            {alt.total_score.toFixed(3)}
                          </td>
                          <td
                            className={`px-2 py-2 text-[11px] ${
                              alt.feasible ? "text-slate-800" : "font-medium text-rose-700"
                            }`}
                          >
                            {formatCounterfactualCost(alt)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}

          {/* 3. Unassigned Order View */}
          {explanation.status === "unassigned" && (
            <div className="space-y-4">
              <div className="flex items-center gap-2">
                <span className="rounded bg-rose-100 px-2 py-0.5 text-xs font-semibold text-rose-900">
                  Status: Unassigned ({explanation.reason_code})
                </span>
              </div>

              {explanation.displaced_by.length > 0 && (
                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                    Orders Holding Feasible Slots
                  </h3>
                  <div className="overflow-x-auto rounded-md border border-slate-200">
                    <table
                      aria-label="Orders occupying feasible slots for this unassigned order"
                      className="w-full border-collapse text-left text-xs"
                    >
                      <thead className="bg-slate-50 text-slate-700">
                        <tr>
                          <th scope="col" className="px-2.5 py-2 font-semibold">
                            Occupant Order
                          </th>
                          <th scope="col" className="px-2.5 py-2 font-semibold">
                            Slot / Vol
                          </th>
                          <th scope="col" className="px-2.5 py-2 font-semibold">
                            Type
                          </th>
                          <th scope="col" className="px-2.5 py-2 font-semibold">
                            Score
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200">
                        {explanation.displaced_by.map((holder) => (
                          <tr key={`${holder.request_id}-${holder.slot_index}`}>
                            <td className="px-2.5 py-2">
                              <button
                                type="button"
                                onClick={() => onSelectOrder(holder.request_id)}
                                aria-label={`Inspect occupying Order #${holder.request_id}`}
                                className="font-semibold text-blue-700 underline hover:text-blue-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
                              >
                                Order #{holder.request_id}
                              </button>
                            </td>
                            <td className="px-2.5 py-2 tabular-nums text-slate-700">
                              {holder.slot_start.slice(0, 5)} · V{holder.volunteer_id}
                            </td>
                            <td className="px-2.5 py-2">
                              <span
                                className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                  holder.perishable
                                    ? "bg-amber-100 text-amber-900"
                                    : "bg-blue-100 text-blue-900"
                                }`}
                              >
                                {holder.perishable ? "Perishable" : "Standard"}
                              </span>
                            </td>
                            <td className="px-2.5 py-2 tabular-nums text-slate-800">
                              {holder.total_score.toFixed(3)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {explanation.alternatives.length > 0 && (
                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                    Nearest Volunteer Blockers
                  </h3>
                  <ul className="space-y-2">
                    {explanation.alternatives.map((alt) => (
                      <li
                        key={alt.volunteer_id}
                        className="rounded border border-rose-200 bg-rose-50/50 p-2 text-xs text-rose-900"
                      >
                        <strong>V{alt.volunteer_id}:</strong> {alt.hard_blockers.join(", ")}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </aside>
  );
}

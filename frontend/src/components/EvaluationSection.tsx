import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  Legend,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { EvaluationSuiteData, MetricsResponse } from "../types";

interface EvaluationSectionProps {
  evaluation: EvaluationSuiteData | null;
  loading: boolean;
  error: string | null;
  metrics: MetricsResponse;
}

const POLICY_META: Record<string, { label: string; color: string }> = {
  slot_lsa_strict: { label: "slot_lsa_strict", color: "#0072B2" },
  slot_lsa_soft: { label: "slot_lsa_soft", color: "#56B4E9" },
  slot_lsa_untuned: { label: "slot_lsa_untuned", color: "#94A3B8" },
  priority_greedy: { label: "priority_greedy", color: "#009E73" },
  edf_basic: { label: "edf_basic", color: "#D55E00" },
  rounds_hungarian: { label: "rounds_hungarian", color: "#CC79A7" },
  rounds_hungarian_soft: { label: "rounds_hungarian_soft", color: "#8B5CF6" },
  nearest_greedy: { label: "nearest_greedy", color: "#2B8A3E" },
  fifo: { label: "fifo", color: "#E69F00" },
  random: { label: "random", color: "#64748B" },
};

const BASELINE_KPI_OPTIONS = [
  { key: "perishable_served_pct", label: "Perishables Saved (%)", decimals: 1 },
  { key: "perishable_spoiled_count", label: "Spoiled Perishables", decimals: 1 },
  { key: "mean_volunteer_km", label: "Mean Volunteer km", decimals: 2 },
  { key: "mean_freshness_at_pickup", label: "Mean Freshness", decimals: 3 },
  { key: "served_pct", label: "Orders Served (%)", decimals: 1 },
] as const;

export function EvaluationSection({
  evaluation,
  loading,
  error,
  metrics,
}: EvaluationSectionProps) {
  const [selectedBaselineKpi, setSelectedBaselineKpi] =
    useState<(typeof BASELINE_KPI_OPTIONS)[number]["key"]>("perishable_served_pct");
  const [selectedSupplyKpi, setSelectedSupplyKpi] =
    useState<(typeof BASELINE_KPI_OPTIONS)[number]["key"]>("perishable_served_pct");

  if (loading) {
    return (
      <section className="rounded-lg border border-slate-200 bg-white p-4 text-sm text-slate-600 shadow-xs">
        Loading 30-seed baseline, urgency sweep, and supply sensitivity evaluations…
      </section>
    );
  }

  if (error || !evaluation) {
    return (
      <section
        role="alert"
        className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900"
      >
        Evaluation suite unavailable: {error ?? "No cached evaluation data returned."}
      </section>
    );
  }

  const baselineMeta =
    BASELINE_KPI_OPTIONS.find((item) => item.key === selectedBaselineKpi) ??
    BASELINE_KPI_OPTIONS[0];
  const supplyMeta =
    BASELINE_KPI_OPTIONS.find((item) => item.key === selectedSupplyKpi) ??
    BASELINE_KPI_OPTIONS[0];

  const baselineChartData = Object.keys(POLICY_META).map((policy) => {
    const stat = evaluation.baselines.methods[policy]?.[selectedBaselineKpi];
    return {
      policy: POLICY_META[policy].label,
      mean: stat ? Number(stat.mean.toFixed(baselineMeta.decimals)) : 0,
      ciHalf: stat ? Number(stat.ci_half_width.toFixed(baselineMeta.decimals)) : 0,
    };
  });

  const sweepChartData = evaluation.sweep.points.map((pt) => ({
    urgency: pt.urgency_weight,
    spoiled: pt.perishable_spoiled_count,
    km: Number(pt.mean_volunteer_km.toFixed(2)),
  }));

  const currentUrgency = Number(metrics.active_weights.urgency.toFixed(2));
  const supplyChartData = evaluation.supply.results.map((row) => {
    const entry: Record<string, number | string> = {
      slotLabel: `${row.slot_minutes}m`,
      slotMinutes: row.slot_minutes,
    };
    for (const policy of Object.keys(POLICY_META)) {
      const val = row.methods[policy]?.[selectedSupplyKpi]?.mean ?? 0;
      entry[policy] = Number(val.toFixed(supplyMeta.decimals));
    }
    return entry;
  });

  const strictRefPoint = evaluation.sweep.strict_reference
    ? [
        {
          km: Number(
            evaluation.sweep.strict_reference.mean_volunteer_km.mean.toFixed(2)
          ),
          spoiled: Number(
            evaluation.sweep.strict_reference.perishable_spoiled_count.mean.toFixed(2)
          ),
        },
      ]
    : [];

  return (
    <section aria-labelledby="evaluation-heading" className="space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2
          id="evaluation-heading"
          className="text-sm font-semibold uppercase tracking-wide text-slate-600"
        >
          Evaluation &amp; Trade-Off Analysis
        </h2>
        <span className="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-900">
          Simulated benchmark ({evaluation.baselines.num_seeds} scenario seeds · 95% t-CI)
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* 1. Baseline Comparison with 95% CI error bars */}
        <figure className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <figcaption className="text-base font-semibold text-slate-900">
              Baseline Comparison (30 Seeds, 95% CI)
            </figcaption>
            <select
              aria-label="Baseline comparison metric"
              value={selectedBaselineKpi}
              onChange={(e) =>
                setSelectedBaselineKpi(
                  e.target.value as (typeof BASELINE_KPI_OPTIONS)[number]["key"]
                )
              }
              className="rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800"
            >
              {BASELINE_KPI_OPTIONS.map((opt) => (
                <option key={opt.key} value={opt.key}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={baselineChartData}
                margin={{ top: 10, right: 16, left: 26, bottom: 36 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="policy"
                  tick={{ fontSize: 10, fill: "#334155" }}
                  interval={0}
                  angle={-22}
                  textAnchor="end"
                  height={54}
                />
                <YAxis tick={{ fontSize: 11, fill: "#334155" }} />
                <Tooltip />
                <Bar
                  dataKey="mean"
                  name={baselineMeta.label}
                  fill="#0072B2"
                  radius={[3, 3, 0, 0]}
                >
                  <ErrorBar
                    dataKey="ciHalf"
                    width={5}
                    strokeWidth={1.5}
                    stroke="#0f172a"
                    direction="y"
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </figure>

        {/* 2. Urgency Trade-off Curve with live slider marker */}
        <figure className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <figcaption className="text-base font-semibold text-slate-900">
              Urgency Trade-Off: Spoiled vs. Route km
            </figcaption>
            <span className="text-xs font-medium text-blue-800">
              Current slider urgency: {currentUrgency.toFixed(2)} ({metrics.perishable_spoiled_count}{" "}
              spoiled, {metrics.mean_volunteer_km.toFixed(2)} km)
            </span>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 12, right: 20, left: 8, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="km"
                  name="Mean Volunteer km"
                  domain={[55, "auto"]}
                  tick={{ fontSize: 11, fill: "#334155" }}
                  label={{
                    value: "Mean Volunteer km",
                    position: "insideBottom",
                    offset: -14,
                    fontSize: 12,
                    fill: "#475569",
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="spoiled"
                  name="Spoiled Perishables"
                  tick={{ fontSize: 11, fill: "#334155" }}
                  label={{
                    value: "Spoiled Count",
                    angle: -90,
                    position: "insideLeft",
                    fontSize: 12,
                    fill: "#475569",
                  }}
                />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                <Legend verticalAlign="top" height={28} />
                <Scatter
                  name="Balanced Urgency Sweep (30 Seeds)"
                  data={sweepChartData}
                  fill="#56B4E9"
                  line={{ stroke: "#56B4E9", strokeWidth: 2 }}
                />
                {strictRefPoint.length > 0 && (
                  <Scatter
                    name="slot_lsa_strict (30-Seed Mean)"
                    data={strictRefPoint}
                    fill="#0072B2"
                  />
                )}
                <ReferenceLine
                  x={metrics.mean_volunteer_km}
                  stroke="#dc2626"
                  strokeDasharray="4 4"
                />
                <ReferenceDot
                  x={metrics.mean_volunteer_km}
                  y={metrics.perishable_spoiled_count}
                  r={7}
                  fill="#dc2626"
                  stroke="#ffffff"
                  strokeWidth={2}
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </figure>
      </div>

      {/* 3. Supply Sensitivity Lines */}
      <figure className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <figcaption className="text-base font-semibold text-slate-900">
            Supply Sensitivity Across Slot Duration (15m – 60m, {evaluation.supply.num_seeds} Seeds)
          </figcaption>
          <select
            aria-label="Supply sensitivity metric"
            value={selectedSupplyKpi}
            onChange={(e) =>
              setSelectedSupplyKpi(
                e.target.value as (typeof BASELINE_KPI_OPTIONS)[number]["key"]
              )
            }
            className="rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800"
          >
            {BASELINE_KPI_OPTIONS.map((opt) => (
              <option key={opt.key} value={opt.key}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={supplyChartData}
              margin={{ top: 10, right: 20, left: 8, bottom: 24 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="slotLabel"
                tick={{ fontSize: 11, fill: "#334155" }}
                label={{
                  value: "Slot Duration",
                  position: "insideBottom",
                  offset: -14,
                  fontSize: 12,
                  fill: "#475569",
                }}
              />
              <YAxis tick={{ fontSize: 11, fill: "#334155" }} />
              <Tooltip />
              <Legend verticalAlign="top" height={48} wrapperStyle={{ fontSize: 11 }} />
              {Object.entries(POLICY_META).map(([policy, meta]) => (
                <Line
                  key={policy}
                  type="monotone"
                  dataKey={policy}
                  name={meta.label}
                  stroke={meta.color}
                  strokeWidth={policy === "slot_lsa_strict" ? 3 : 1.75}
                  dot={{ r: policy === "slot_lsa_strict" ? 4 : 3 }}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </figure>
    </section>
  );
}

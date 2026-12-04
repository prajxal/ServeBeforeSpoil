import type { BestBaselineComparison, MetricsResponse } from "../types";

interface KpiCardsProps {
  metrics: MetricsResponse;
}

interface CardSpec {
  key: string;
  label: string;
  value: string;
  detail: string;
  formatDelta: (delta: number) => string;
}

function formatSigned(val: number, decimals: number, suffix = ""): string {
  const rounded = Number(val.toFixed(decimals));
  if (Object.is(rounded, -0) || rounded === 0) {
    return `0${decimals > 0 ? `.${"0".repeat(decimals)}` : ""}${suffix}`;
  }
  const sign = rounded > 0 ? "+" : "";
  return `${sign}${rounded.toFixed(decimals)}${suffix}`;
}

function deltaStyle(comp: BestBaselineComparison | undefined): string {
  if (!comp || Math.abs(comp.delta) < 1e-4) {
    return "bg-slate-100 text-slate-700";
  }
  const improved = comp.higher_is_better ? comp.delta > 0 : comp.delta < 0;
  return improved ? "bg-emerald-50 text-emerald-800" : "bg-amber-50 text-amber-900";
}

export function KpiCards({ metrics }: KpiCardsProps) {
  const meanOrderKm =
    metrics.assigned_orders > 0 ? metrics.total_km / metrics.assigned_orders : 0.0;

  const cards: CardSpec[] = [
    {
      key: "perishable_served_pct",
      label: "Perishables Saved %",
      value: `${metrics.perishable_served_pct.toFixed(1)}%`,
      detail: `Avg wait ${metrics.mean_wait_min_perishable.toFixed(1)} min (perishable)`,
      formatDelta: (d) => formatSigned(d, 1, " pp"),
    },
    {
      key: "perishable_spoiled_count",
      label: "Spoiled Count",
      value: `${metrics.perishable_spoiled_count}`,
      detail: "Unserved perishable orders past deadline",
      formatDelta: (d) => formatSigned(d, 1),
    },
    {
      key: "served_pct",
      label: "Orders Served %",
      value: `${metrics.served_pct.toFixed(1)}%`,
      detail: `${metrics.assigned_orders} of ${metrics.total_orders} orders (${metrics.unassigned_orders} unserved)`,
      formatDelta: (d) => formatSigned(d, 1, " pp"),
    },
    {
      key: "mean_volunteer_km",
      label: "Mean Volunteer km",
      value: `${metrics.mean_volunteer_km.toFixed(2)} km`,
      detail: `${metrics.total_km.toFixed(0)} total km (${meanOrderKm.toFixed(2)} km/order)`,
      formatDelta: (d) => formatSigned(d, 2, " km"),
    },
    {
      key: "slot_utilisation",
      label: "Slot Utilisation",
      value: `${(metrics.slot_utilisation * 100).toFixed(1)}%`,
      detail: `${metrics.used_slots} / ${metrics.available_slots} volunteer-slots · Gini ${metrics.load_gini.toFixed(3)}`,
      formatDelta: (d) => formatSigned(d * 100, 1, " pp"),
    },
    {
      key: "mean_freshness_at_pickup",
      label: "Mean Freshness",
      value: metrics.mean_freshness_at_pickup.toFixed(3),
      detail: "Perishable freshness at pickup slot [0, 1]",
      formatDelta: (d) => formatSigned(d, 3),
    },
  ];

  return (
    <section aria-labelledby="kpi-heading">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="kpi-heading" className="text-sm font-semibold uppercase tracking-wide text-slate-600">
          Live Single-Run Operational KPIs vs. Best Baseline
        </h2>
        <span className="text-xs text-slate-500">
          Single run ({metrics.priority_mode === "strict" ? "Strict" : "Balanced"} mode) ·{" "}
          {metrics.simulated ? "Simulated windows/shelf lives" : "Dataset as-is"} · solved in{" "}
          {metrics.solve_time_ms.toFixed(1)} ms
        </span>
      </div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {cards.map((card) => {
          const comp = metrics.best_baselines[card.key];
          return (
            <div
              key={card.key}
              className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs"
            >
              <div className="flex items-start justify-between gap-2">
                <p className="text-sm font-medium text-slate-600">{card.label}</p>
                {comp && (
                  <span
                    title={`Best baseline on this scenario: ${comp.policy} (${
                      card.key === "slot_utilisation"
                        ? (comp.value * 100).toFixed(1) + "%"
                        : comp.value.toFixed(2)
                    })`}
                    className={`rounded px-1.5 py-0.5 text-[11px] font-semibold tabular-nums ${deltaStyle(
                      comp
                    )}`}
                  >
                    {card.formatDelta(comp.delta)} vs {comp.policy}
                  </span>
                )}
              </div>
              <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
                {card.value}
              </p>
              <p className="mt-1 text-xs text-slate-500">{card.detail}</p>
            </div>
          );
        })}
      </div>
    </section>
  );
}

import type { MetricsResponse } from "../types";

interface KpiCardsProps {
  metrics: MetricsResponse;
}

export function KpiCards({ metrics }: KpiCardsProps) {
  const cards = [
    {
      label: "Orders Served",
      value: `${metrics.pct_orders_assigned.toFixed(1)}%`,
      detail: `${metrics.assigned_orders} of ${metrics.total_orders} orders (${metrics.total_slots} slots, ${metrics.unassigned_orders} unserved)`,
    },
    {
      label: "Avg Distance Score",
      value: metrics.avg_distance_score.toFixed(3),
      detail: "Normalized route proximity in [0, 1]",
    },
    {
      label: "Perishable Covered",
      value: `${metrics.pct_perishable_within_pickup_window.toFixed(1)}%`,
      detail: "Perishables matched in valid slot before spoilage",
    },
    {
      label: "Volunteer Utilization",
      value: `${metrics.volunteer_utilization_rate.toFixed(1)}%`,
      detail: `Avg load/cap ${metrics.avg_capacity_utilization_pct.toFixed(1)}% (${metrics.total_volunteers} volunteers)`,
    },
  ];

  return (
    <section aria-labelledby="kpi-heading">
      <h2 id="kpi-heading" className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-600">
        Dispatch Metrics
      </h2>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {cards.map((card) => (
          <div
            key={card.label}
            className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs"
          >
            <p className="text-sm font-medium text-slate-600">{card.label}</p>
            <p className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
              {card.value}
            </p>
            <p className="mt-1 text-xs text-slate-500">{card.detail}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

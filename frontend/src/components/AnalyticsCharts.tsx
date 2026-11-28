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
import type { AssignmentOut, OrderOut, VolunteerOut } from "../types";

interface AnalyticsChartsProps {
  orders: OrderOut[];
  volunteers: VolunteerOut[];
  assignments: AssignmentOut[];
}

export function AnalyticsCharts({
  orders,
  volunteers,
  assignments,
}: AnalyticsChartsProps) {
  // 1. Histogram of assignment total_score across 10 equal bins [0.0, 1.0].
  const scoreBins = Array.from({ length: 10 }, (_, idx) => {
    const low = idx * 0.1;
    const high = (idx + 1) * 0.1;
    return {
      bin: `${low.toFixed(1)}-${high.toFixed(1)}`,
      count: 0,
    };
  });
  for (const a of assignments) {
    const binIdx = Math.min(9, Math.max(0, Math.floor(a.total_score * 10)));
    scoreBins[binIdx].count += 1;
  }

  // 2. Order counts by perishability.
  const perishableCount = orders.filter((o) => o.perishable).length;
  const nonPerishableCount = orders.length - perishableCount;
  const perishabilityData = [
    { category: "Perishable", count: perishableCount },
    { category: "Non-Perishable", count: nonPerishableCount },
  ];

  // 3. Stacked bar per volunteer: assigned orders vs. volunteer capacity.
  const assignedPerVol = new Map<number, number>();
  for (const a of assignments) {
    assignedPerVol.set(a.volunteer_id, (assignedPerVol.get(a.volunteer_id) ?? 0) + 1);
  }
  const volunteerLoadData = [...volunteers]
    .sort((a, b) => a.volunteer_id - b.volunteer_id)
    .map((v) => ({
      label: `V${v.volunteer_id}`,
      assignedOrders: assignedPerVol.get(v.volunteer_id) ?? 0,
      capacity: v.capacity,
    }));

  return (
    <section aria-labelledby="charts-heading" className="space-y-4">
      <h2 id="charts-heading" className="text-sm font-semibold uppercase tracking-wide text-slate-600">
        Assignment &amp; Dataset Analytics
      </h2>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <figure className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs">
          <figcaption className="mb-3 text-base font-semibold text-slate-900">
            Assignment Total Score Distribution
          </figcaption>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={scoreBins} margin={{ top: 10, right: 16, left: 8, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="bin"
                  tick={{ fontSize: 11, fill: "#334155" }}
                  label={{ value: "Total Score Bin", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: "#334155" }}
                  label={{ value: "Assignments", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }}
                />
                <Tooltip />
                <Legend verticalAlign="top" height={28} />
                <Bar dataKey="count" name="Assignments" fill="#2563eb" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </figure>

        <figure className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs">
          <figcaption className="mb-3 text-base font-semibold text-slate-900">
            Order Counts by Perishability
          </figcaption>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perishabilityData} margin={{ top: 10, right: 16, left: 8, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="category"
                  tick={{ fontSize: 12, fill: "#334155" }}
                  label={{ value: "Order Type", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: "#334155" }}
                  label={{ value: "Order Count", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }}
                />
                <Tooltip />
                <Legend verticalAlign="top" height={28} />
                <Bar dataKey="count" name="Orders" fill="#059669" barSize={64} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </figure>
      </div>

      <figure className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs">
        <figcaption className="mb-3 text-base font-semibold text-slate-900">
          Assigned Orders vs. Capacity per Volunteer
        </figcaption>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={volunteerLoadData} margin={{ top: 10, right: 16, left: 8, bottom: 24 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="label"
                interval={1}
                tick={{ fontSize: 10, fill: "#334155" }}
                label={{ value: "Volunteer", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }}
              />
              <YAxis
                tick={{ fontSize: 11, fill: "#334155" }}
                label={{ value: "Count / Capacity", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }}
              />
              <Tooltip />
              <Legend verticalAlign="top" height={28} />
              <Bar dataKey="assignedOrders" name="Assigned Orders" stackId="vol" fill="#2563eb" />
              <Bar dataKey="capacity" name="Volunteer Capacity" stackId="vol" fill="#94a3b8" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </figure>
    </section>
  );
}

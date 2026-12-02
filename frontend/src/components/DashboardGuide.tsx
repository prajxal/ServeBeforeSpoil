export function DashboardGuide() {
  return (
    <details className="rounded-lg border border-slate-200 bg-white px-4 py-3 shadow-xs">
      <summary className="cursor-pointer select-none text-sm font-semibold text-slate-800 hover:text-blue-700">
        How to read this dashboard
      </summary>
      <div className="mt-3 space-y-2 border-t border-slate-200 pt-3 text-sm leading-relaxed text-slate-700">
        <p>
          This dashboard evaluates an exact one-shot slot-based assignment (<code>slot_lsa</code>)
          across <strong>500 food rescue orders</strong> and <strong>50 volunteer couriers</strong>{" "}
          over discrete 30-minute slots. Because the original FoodGo CSVs assign every order an
          identical 09:00–17:00 window, the default scenario uses <strong>simulated</strong> ready
          times and perishable shelf lives (seed 42).
        </p>
        <ul className="list-disc space-y-1 pl-5">
          <li>
            <strong>Operational KPIs vs. best baseline:</strong> Replace 100%-by-construction
            metrics with honest rates (Perishables Saved %, Spoiled Count, Orders Served %, Mean
            Volunteer km, Slot Utilisation, and Mean Freshness) plus live deltas against the best
            slot-feasible baseline (e.g., <code>priority_greedy</code>, <code>edf_basic</code>, or{" "}
            <code>nearest_greedy</code>). Tuned defaults (45% urgency) prioritize near-zero spoilage,
            while adjusting the Urgency slider explores the spoilage vs. route-distance trade-off.
          </li>
          <li>
            <strong>Map, Dispatch Timeline &amp; Explanation panel:</strong> Inspect served vs.
            unassigned orders on the map or in the volunteer shift timeline (<code>P</code> =
            perishable, <code>S</code> = standard, with deadline ticks). Click any cell, marker, or
            unassigned order to view component scores, runner-ups, or unserved reasons.
          </li>
          <li>
            <strong>Evaluation section:</strong> Summarizes 30-seed baseline comparisons (95% t-CIs),
            the urgency-weight trade-off curve with your current slider setting marked, and supply
            sensitivity across 15–60 minute slots.
          </li>
        </ul>
      </div>
    </details>
  );
}

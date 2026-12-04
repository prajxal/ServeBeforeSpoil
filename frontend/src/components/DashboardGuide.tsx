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
            <strong>Strict vs. Balanced priority modes:</strong> <code>Strict</code> mode (default)
            attaches skip penalty <code>N_orders + 1</code> to perishables so no secondary-score
            gain can sacrifice a savable perishable order. Presets include{" "}
            <em>Fresh &amp; short (default)</em> (0.90 distance / 0.10 freshness, selected on
            tuning seeds 100–129 for &ge;95% of greedy freshness), <em>Shortest routes</em>{" "}
            (1.0 distance), or <em>Balanced criteria</em> (0.4375 distance, 0.3125 freshness,
            0.25 capacity). Switch to <code>Balanced</code> mode to explore the legacy
            urgency-weight trade-off (default 45% urgency, tuned strictly on seeds 100–129).
          </li>
          <li>
            <strong>Live Single-Run KPIs vs. 30-Test-Seed Evaluation:</strong> The top cards report
            single-run metrics for the active scenario vs. slot-feasible baselines on that same
            run, while the Evaluation section below summarizes 30-test-seed means (seeds 42–71)
            with 95% confidence intervals.
          </li>
          <li>
            <strong>Map, Dispatch Timeline &amp; Explanation panel:</strong> Inspect served vs.
            unassigned orders on the map or in the volunteer shift timeline (<code>P</code> =
            perishable, <code>S</code> = standard, with deadline ticks). Click any order to view
            component contributions, hard blockers, and exact counterfactual opportunity costs
            (highlighting when an alternative <em>would spoil k more perishable(s)</em>).
          </li>
        </ul>
      </div>
    </details>
  );
}

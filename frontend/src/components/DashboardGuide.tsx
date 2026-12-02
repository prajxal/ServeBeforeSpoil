export function DashboardGuide() {
  return (
    <details className="rounded-lg border border-slate-200 bg-white px-4 py-3 shadow-xs">
      <summary className="cursor-pointer select-none text-sm font-semibold text-slate-800 hover:text-blue-700">
        How to read this dashboard
      </summary>
      <div className="mt-3 space-y-2 border-t border-slate-200 pt-3 text-sm leading-relaxed text-slate-700">
        <p>
          This dashboard solves an exact one-shot slot-based assignment across{" "}
          <strong>500 food rescue orders</strong> and <strong>50 volunteer couriers</strong> over{" "}
          30-minute dispatch slots so perishable food is matched within simulated ready and spoilage
          windows.
        </p>
        <ul className="list-disc space-y-1 pl-5">
          <li>
            <strong>Top KPI cards:</strong> Summarize orders served vs. unserved across discrete
            slots, average route distance score, perishable coverage before spoilage, and volunteer
            utilization.
          </li>
          <li>
            <strong>Map &amp; explanation panel:</strong> Green dots are volunteer starting points,
            amber/blue dots are served perishable/standard orders, dashed red circles are unassigned
            orders, and lines connect matched pairs. Click any order dot, unassigned row, or line to
            inspect slot timing, scores, runner-ups, or unserved reasons.
          </li>
          <li>
            <strong>What-if priority sliders:</strong> Drag any of the four sliders (Distance
            Proximity, Freshness, Capacity Fit, Spoilage Urgency) and release to recompute the exact
            global slot assignment live.
          </li>
          <li>
            <strong>Bottom charts:</strong> Show the distribution of match quality scores (0 to 1),
            the mix of perishable vs. non-perishable orders, and each volunteer&apos;s assigned
            order load alongside their vehicle capacity.
          </li>
        </ul>
      </div>
    </details>
  );
}

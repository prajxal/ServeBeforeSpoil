export function DashboardGuide() {
  return (
    <details className="rounded-lg border border-slate-200 bg-white px-4 py-3 shadow-xs">
      <summary className="cursor-pointer select-none text-sm font-semibold text-slate-800 hover:text-blue-700">
        How to read this dashboard
      </summary>
      <div className="mt-3 space-y-2 border-t border-slate-200 pt-3 text-sm leading-relaxed text-slate-700">
        <p>
          This dashboard shows how <strong>500 food rescue orders</strong> are matched with{" "}
          <strong>50 volunteer couriers</strong> across multiple dispatch rounds so perishable food is picked up before it spoils.
        </p>
        <ul className="list-disc space-y-1 pl-5">
          <li>
            <strong>Top KPI cards:</strong> Summarize how many orders are assigned, how close volunteers start to pickups (higher distance score is closer), whether perishable orders are covered during their pickup window, and how actively volunteers are used.
          </li>
          <li>
            <strong>Map &amp; explanation panel:</strong> Green dots are volunteer starting points, amber dots are perishable orders, blue dots are standard orders, and lines connect matched pairs. Click any order dot or line to open the side panel showing why that volunteer was chosen over the next two runner-ups.
          </li>
          <li>
            <strong>What-if priority sliders:</strong> Drag any of the four sliders (Distance, Time Fit, Capacity, Urgency) and release to recalculate all 500 matches live and observe how changing priorities reshuffles assignments.
          </li>
          <li>
            <strong>Bottom charts:</strong> Show the distribution of match quality scores (0 to 1), the mix of perishable vs. non-perishable orders, and each volunteer&apos;s assigned order load alongside their vehicle capacity.
          </li>
        </ul>
      </div>
    </details>
  );
}

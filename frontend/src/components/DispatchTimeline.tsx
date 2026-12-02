import { useMemo } from "react";
import type {
  AssignmentOut,
  OrderOut,
  ScenarioConfigOut,
  VolunteerOut,
} from "../types";

interface DispatchTimelineProps {
  volunteers: VolunteerOut[];
  orders: OrderOut[];
  assignments: AssignmentOut[];
  scenario: ScenarioConfigOut;
  selectedOrderId: number | null;
  onSelectOrder: (orderId: number) => void;
}

function toMinutes(hhmm: string): number {
  const [h, m] = hhmm.split(":").map(Number);
  return h * 60 + m;
}

function formatMinutes(totalMin: number): string {
  const h = Math.floor(totalMin / 60);
  const m = totalMin % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}

export function DispatchTimeline({
  volunteers,
  orders,
  assignments,
  scenario,
  selectedOrderId,
  onSelectOrder,
}: DispatchTimelineProps) {
  const slots = useMemo(() => {
    const start = toMinutes(scenario.day_start);
    const end = toMinutes(scenario.day_end);
    const step = scenario.slot_minutes;
    const out: { index: number; startMin: number; endMin: number; label: string }[] = [];
    for (let cursor = start, idx = 0; cursor + step <= end; cursor += step, idx += 1) {
      out.push({
        index: idx,
        startMin: cursor,
        endMin: cursor + step,
        label: formatMinutes(cursor),
      });
    }
    return out;
  }, [scenario.day_start, scenario.day_end, scenario.slot_minutes]);

  const sortedVolunteers = useMemo(() => {
    return [...volunteers].sort((a, b) => {
      const aStart = a.availability[0] ? toMinutes(a.availability[0].start) : 9999;
      const bStart = b.availability[0] ? toMinutes(b.availability[0].start) : 9999;
      if (aStart !== bStart) {
        return aStart - bStart;
      }
      const aEnd = a.availability[0] ? toMinutes(a.availability[0].end) : 9999;
      const bEnd = b.availability[0] ? toMinutes(b.availability[0].end) : 9999;
      if (aEnd !== bEnd) {
        return aEnd - bEnd;
      }
      return a.volunteer_id - b.volunteer_id;
    });
  }, [volunteers]);

  const orderById = useMemo(
    () => new Map(orders.map((o) => [o.request_id, o])),
    [orders]
  );

  const assignmentByVolSlot = useMemo(() => {
    const map = new Map<string, AssignmentOut>();
    for (const a of assignments) {
      map.set(`${a.volunteer_id}:${a.slot_index}`, a);
    }
    return map;
  }, [assignments]);

  return (
    <section
      aria-labelledby="timeline-heading"
      className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 id="timeline-heading" className="text-base font-semibold text-slate-900">
            Volunteer Shift &amp; Slot Dispatch Timeline
          </h2>
          <p className="text-xs text-slate-600">
            Volunteers sorted by shift ({scenario.day_start}–{scenario.day_end}, {scenario.slot_minutes}m slots). Click any assigned cell (P = perishable, S = standard) to inspect on map &amp; panel.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs text-slate-700">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-flex h-4 w-4 items-center justify-center rounded border border-[#D55E00] bg-[#FFF0E5] text-[10px] font-bold text-[#9A3412]">
              P
            </span>
            Perishable
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-flex h-4 w-4 items-center justify-center rounded border border-[#0072B2] bg-[#E6F3FA] text-[10px] font-bold text-[#075985]">
              S
            </span>
            Standard
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-flex h-4 w-4 items-center justify-center rounded border border-slate-300 bg-slate-50 text-[10px] text-slate-500">
              ·
            </span>
            Idle in shift
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-4 w-4 rounded border border-slate-300"
              style={{
                backgroundImage:
                  "repeating-linear-gradient(135deg, #e2e8f0 0px, #e2e8f0 3px, #f8fafc 3px, #f8fafc 6px)",
              }}
            />
            Outside shift
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-4 w-1 rounded-xs bg-rose-700" />
            Tight deadline (≤ 1 slot)
          </span>
        </div>
      </div>

      <div className="max-h-[420px] overflow-auto rounded border border-slate-200">
        <table className="w-full border-collapse text-[11px]">
          <thead className="sticky top-0 z-10 bg-slate-100 text-slate-700">
            <tr>
              <th
                scope="col"
                className="sticky left-0 z-20 border-b border-r border-slate-200 bg-slate-100 px-2.5 py-1.5 text-left font-semibold"
              >
                Volunteer (Shift)
              </th>
              {slots.map((slot) => (
                <th
                  key={slot.index}
                  scope="col"
                  className="min-w-[44px] border-b border-r border-slate-200 px-1 py-1.5 text-center font-medium tabular-nums"
                >
                  {slot.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200">
            {sortedVolunteers.map((vol) => {
              const shiftSummary = vol.availability
                .map((iv) => `${iv.start.slice(0, 5)}–${iv.end.slice(0, 5)}`)
                .join(", ");

              return (
                <tr key={vol.volunteer_id} className="hover:bg-slate-50/50">
                  <th
                    scope="row"
                    className="sticky left-0 z-10 whitespace-nowrap border-r border-slate-200 bg-white px-2.5 py-1 text-left font-medium text-slate-800"
                  >
                    V{vol.volunteer_id}{" "}
                    <span className="text-[10px] font-normal text-slate-500">
                      ({shiftSummary})
                    </span>
                  </th>
                  {slots.map((slot) => {
                    const inShift = vol.availability.some(
                      (iv) =>
                        toMinutes(iv.start) <= slot.startMin &&
                        slot.endMin <= toMinutes(iv.end)
                    );
                    const assigned = assignmentByVolSlot.get(
                      `${vol.volunteer_id}:${slot.index}`
                    );
                    const order = assigned ? orderById.get(assigned.request_id) : undefined;

                    if (!inShift) {
                      return (
                        <td
                          key={slot.index}
                          title={`V${vol.volunteer_id} outside shift at ${slot.label}`}
                          className="border-r border-slate-200 p-0.5 text-center text-slate-300"
                          style={{
                            backgroundImage:
                              "repeating-linear-gradient(135deg, #e2e8f0 0px, #e2e8f0 3px, #f8fafc 3px, #f8fafc 6px)",
                          }}
                        >
                          <span className="sr-only">Outside shift</span>
                        </td>
                      );
                    }

                    if (!assigned || !order) {
                      return (
                        <td
                          key={slot.index}
                          title={`V${vol.volunteer_id} idle in shift at ${slot.label}`}
                          className="border-r border-slate-200 bg-slate-50/50 p-0.5 text-center text-slate-400"
                        >
                          ·
                        </td>
                      );
                    }

                    const isPerishable = order.perishable;
                    const isSelected = assigned.request_id === selectedOrderId;
                    const deadlineTick =
                      isPerishable && assigned.minutes_to_deadline <= scenario.slot_minutes;

                    return (
                      <td key={slot.index} className="border-r border-slate-200 p-0.5">
                        <button
                          type="button"
                          onClick={() => onSelectOrder(assigned.request_id)}
                          title={
                            `Order #${assigned.request_id} (${isPerishable ? "Perishable" : "Standard"})\n` +
                            `Volunteer V${vol.volunteer_id} @ ${slot.label}\n` +
                            `Ready ${order.ready_time.slice(0, 5)} → Deadline ${order.spoil_deadline.slice(0, 5)}\n` +
                            `${assigned.minutes_to_deadline} min to deadline · ${assigned.distance_km.toFixed(2)} km`
                          }
                          aria-label={`Order ${assigned.request_id}, ${
                            isPerishable ? "Perishable" : "Standard"
                          }, Volunteer ${vol.volunteer_id}, slot ${slot.label}`}
                          className={`relative flex h-6 w-full items-center justify-center rounded-xs border text-[10px] font-bold transition ${
                            isPerishable
                              ? "border-[#D55E00] bg-[#FFF0E5] text-[#9A3412] hover:bg-[#FFE2CC]"
                              : "border-[#0072B2] bg-[#E6F3FA] text-[#075985] hover:bg-[#D0EAF8]"
                          } ${isSelected ? "ring-2 ring-slate-900" : ""} ${
                            deadlineTick ? "border-r-4 border-r-rose-700" : ""
                          }`}
                        >
                          {isPerishable ? "P" : "S"}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

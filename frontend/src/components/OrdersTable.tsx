import { useMemo, useState } from "react";
import type { AssignmentOut, OrderOut, UnassignedOrderOut } from "../types";

interface OrdersTableProps {
  orders: OrderOut[];
  assignments: AssignmentOut[];
  unassigned: UnassignedOrderOut[];
  selectedOrderId: number | null;
  onSelectOrder: (orderId: number) => void;
}

type StatusFilter = "all" | "assigned" | "unassigned" | "perishable";
const PAGE_SIZE = 15;

export function OrdersTable({
  orders,
  assignments,
  unassigned,
  selectedOrderId,
  onSelectOrder,
}: OrdersTableProps) {
  const [filter, setFilter] = useState<StatusFilter>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(1);

  const assignmentByOrder = useMemo(
    () => new Map(assignments.map((a) => [a.request_id, a])),
    [assignments]
  );
  const unassignedByOrder = useMemo(
    () => new Map(unassigned.map((u) => [u.request_id, u])),
    [unassigned]
  );

  const filteredOrders = useMemo(() => {
    const trimmed = searchQuery.trim();
    return orders.filter((order) => {
      if (trimmed && !String(order.request_id).includes(trimmed)) {
        return false;
      }
      if (filter === "assigned" && !assignmentByOrder.has(order.request_id)) {
        return false;
      }
      if (filter === "unassigned" && !unassignedByOrder.has(order.request_id)) {
        return false;
      }
      if (filter === "perishable" && !order.perishable) {
        return false;
      }
      return true;
    });
  }, [orders, filter, searchQuery, assignmentByOrder, unassignedByOrder]);

  const totalPages = Math.max(1, Math.ceil(filteredOrders.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pageItems = filteredOrders.slice(
    (safePage - 1) * PAGE_SIZE,
    safePage * PAGE_SIZE
  );

  return (
    <section
      aria-labelledby="orders-table-heading"
      className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 id="orders-table-heading" className="text-base font-semibold text-slate-900">
            Keyboard-Accessible Orders Directory ({filteredOrders.length})
          </h2>
          <p className="text-xs text-slate-600">
            Keyboard-navigable alternative to the map for inspecting any assigned or unassigned order.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="sr-only" htmlFor="orders-search-input">
            Filter orders by ID
          </label>
          <input
            id="orders-search-input"
            type="search"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setPage(1);
            }}
            placeholder="Order #ID…"
            aria-label="Filter orders by request ID"
            className="w-28 rounded border border-slate-300 px-2.5 py-1 text-xs text-slate-800"
          />

          <select
            aria-label="Filter orders by dispatch status"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value as StatusFilter);
              setPage(1);
            }}
            className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs text-slate-800"
          >
            <option value="all">All ({orders.length})</option>
            <option value="assigned">Assigned ({assignments.length})</option>
            <option value="unassigned">Unassigned ({unassigned.length})</option>
            <option value="perishable">
              Perishable ({orders.filter((o) => o.perishable).length})
            </option>
          </select>
        </div>
      </div>

      <div className="overflow-x-auto rounded border border-slate-200">
        <table
          aria-label="Orders dispatch directory"
          className="w-full border-collapse text-left text-xs"
        >
          <thead className="bg-slate-50 text-slate-700">
            <tr>
              <th scope="col" className="px-3 py-2 font-semibold">
                Order #
              </th>
              <th scope="col" className="px-3 py-2 font-semibold">
                Type
              </th>
              <th scope="col" className="px-3 py-2 font-semibold">
                Qty
              </th>
              <th scope="col" className="px-3 py-2 font-semibold">
                Window
              </th>
              <th scope="col" className="px-3 py-2 font-semibold">
                Dispatch Status
              </th>
              <th scope="col" className="px-3 py-2 font-semibold">
                Score
              </th>
              <th scope="col" className="px-3 py-2 text-right font-semibold">
                Inspect
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 tabular-nums">
            {pageItems.map((order) => {
              const assigned = assignmentByOrder.get(order.request_id);
              const unserved = unassignedByOrder.get(order.request_id);
              const isSelected = order.request_id === selectedOrderId;

              return (
                <tr
                  key={order.request_id}
                  className={isSelected ? "bg-blue-50/70" : "hover:bg-slate-50"}
                >
                  <th scope="row" className="px-3 py-1.5 font-semibold text-slate-900">
                    #{order.request_id}
                  </th>
                  <td className="px-3 py-1.5">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${
                        order.perishable
                          ? "bg-amber-100 text-amber-900"
                          : "bg-blue-100 text-blue-900"
                      }`}
                    >
                      {order.perishable ? "Perishable" : "Standard"}
                    </span>
                  </td>
                  <td className="px-3 py-1.5 text-slate-700">{order.quantity}</td>
                  <td className="px-3 py-1.5 text-slate-700">
                    {order.ready_time.slice(0, 5)}–{order.spoil_deadline.slice(0, 5)}
                  </td>
                  <td className="px-3 py-1.5">
                    {assigned ? (
                      <span className="text-emerald-800">
                        V{assigned.volunteer_id} @ {assigned.slot_start.slice(0, 5)} (Wave{" "}
                        {assigned.wave})
                      </span>
                    ) : (
                      <span className="font-medium text-rose-700">
                        Unassigned ({unserved?.reason ?? "unserved"})
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-1.5 text-slate-800">
                    {assigned ? assigned.total_score.toFixed(3) : "—"}
                  </td>
                  <td className="px-3 py-1.5 text-right">
                    <button
                      type="button"
                      onClick={() => onSelectOrder(order.request_id)}
                      aria-label={`Explain Order #${order.request_id}`}
                      aria-pressed={isSelected}
                      className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                        isSelected
                          ? "border-blue-700 bg-blue-700 text-white"
                          : "border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
                      }`}
                    >
                      {isSelected ? "Selected" : "Explain"}
                    </button>
                  </td>
                </tr>
              );
            })}
            {pageItems.length === 0 && (
              <tr>
                <td colSpan={7} className="px-3 py-6 text-center text-slate-500">
                  No orders match the current filter.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <div className="mt-2.5 flex items-center justify-between text-xs text-slate-600">
        <span>
          Page {safePage} of {totalPages}
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            aria-label="Previous orders page"
            className="rounded border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Previous
          </button>
          <button
            type="button"
            disabled={safePage >= totalPages}
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            aria-label="Next orders page"
            className="rounded border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Next
          </button>
        </div>
      </div>
    </section>
  );
}

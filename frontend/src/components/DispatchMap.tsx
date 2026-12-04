import { useEffect, useId, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type {
  AssignmentOut,
  OrderOut,
  UnassignedOrderOut,
  VolunteerOut,
} from "../types";

interface DispatchMapProps {
  orders: OrderOut[];
  volunteers: VolunteerOut[];
  assignments: AssignmentOut[];
  unassigned: UnassignedOrderOut[];
  selectedOrderId: number | null;
  onSelectOrder: (orderId: number) => void;
}

function formatTimeShort(hhmmss: string): string {
  return hhmmss.slice(0, 5);
}

function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 6371 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

export function DispatchMap({
  orders,
  volunteers,
  assignments,
  unassigned,
  selectedOrderId,
  onSelectOrder,
}: DispatchMapProps) {
  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const markersLayerRef = useRef<L.LayerGroup | null>(null);
  const linesLayerRef = useRef<L.LayerGroup | null>(null);
  const hasFittedBoundsRef = useRef(false);
  const onSelectOrderRef = useRef(onSelectOrder);
  onSelectOrderRef.current = onSelectOrder;

  const [showLines, setShowLines] = useState(true);
  const [showCoverage, setShowCoverage] = useState(false);
  const switchId = useId();
  const coverageSwitchId = useId();

  const nearestVolunteerKm = useMemo(() => {
    const out = new Map<number, number>();
    if (volunteers.length === 0) return out;
    for (const order of orders) {
      let best = Infinity;
      for (const vol of volunteers) {
        const d = haversineKm(order.pickup_lat, order.pickup_lon, vol.start_lat, vol.start_lon);
        if (d < best) best = d;
      }
      out.set(order.request_id, best);
    }
    return out;
  }, [orders, volunteers]);

  const assignmentByOrder = useMemo(
    () => new Map(assignments.map((a) => [a.request_id, a])),
    [assignments]
  );
  const unassignedByOrder = useMemo(
    () => new Map(unassigned.map((u) => [u.request_id, u])),
    [unassigned]
  );
  const orderById = useMemo(
    () => new Map(orders.map((o) => [o.request_id, o])),
    [orders]
  );

  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) {
      return;
    }

    const map = L.map(mapContainerRef.current, {
      center: [40.4406, -79.9959],
      zoom: 11,
    });

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 19,
    }).addTo(map);

    linesLayerRef.current = L.layerGroup().addTo(map);
    markersLayerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      markersLayerRef.current = null;
      linesLayerRef.current = null;
      hasFittedBoundsRef.current = false;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    const markersLayer = markersLayerRef.current;
    if (!map || !markersLayer) {
      return;
    }

    markersLayer.clearLayers();
    const bounds = L.latLngBounds([]);

    for (const order of orders) {
      const latLng: L.LatLngExpression = [order.pickup_lat, order.pickup_lon];
      bounds.extend(latLng);
      const isSelected = order.request_id === selectedOrderId;
      const assigned = assignmentByOrder.get(order.request_id);
      const unserved = unassignedByOrder.get(order.request_id);

      const nearestKm = nearestVolunteerKm.get(order.request_id);
      const isCoverageUnserved = showCoverage && Boolean(unserved) && !order.perishable;
      const coverageFill =
        nearestKm === undefined
          ? "#a78bfa"
          : nearestKm >= 80
          ? "#5b21b6"
          : nearestKm >= 40
          ? "#8b5cf6"
          : "#ddd6fe";

      const markerOptions: L.CircleMarkerOptions = isCoverageUnserved
        ? {
            radius: isSelected ? 9 : 7,
            color: isSelected ? "#0f172a" : "#4c1d95",
            fillColor: coverageFill,
            fillOpacity: isSelected ? 1 : 0.92,
            weight: isSelected ? 3 : 2,
          }
        : unserved
        ? {
            radius: isSelected ? 8 : 5,
            color: isSelected ? "#0f172a" : "#dc2626",
            fillColor: "#fee2e2",
            fillOpacity: isSelected ? 1 : 0.85,
            weight: isSelected ? 3 : 2,
            dashArray: "3 3",
          }
        : {
            radius: isSelected ? 8 : order.perishable ? 5 : 4,
            color: isSelected ? "#0f172a" : order.perishable ? "#b45309" : "#1d4ed8",
            fillColor: order.perishable ? "#f59e0b" : "#3b82f6",
            fillOpacity: isSelected ? 1 : showCoverage ? 0.35 : 0.8,
            weight: isSelected ? 3 : 1,
          };

      const marker = L.circleMarker(latLng, markerOptions);

      const windowText = `${formatTimeShort(order.ready_time)}–${formatTimeShort(order.spoil_deadline)}${
        order.simulated ? " (simulated)" : ""
      }`;
      const statusText = assigned
        ? `Assigned: V${assigned.volunteer_id} @ Slot ${formatTimeShort(assigned.slot_start)} (Wave ${assigned.wave})`
        : unserved
        ? `Unassigned (${unserved.reason})`
        : "Unassigned";

      marker.bindPopup(
        `<strong>Order #${order.request_id}</strong><br/>` +
          `Type: ${order.perishable ? "Perishable" : "Non-perishable"} · Qty: ${order.quantity}<br/>` +
          `Window: ${windowText}<br/>` +
          `Status: ${statusText}<br/>` +
          (nearestKm !== undefined ? `Nearest volunteer: ${nearestKm.toFixed(1)} km<br/>` : "") +
          `Urgency: ${order.urgency_score.toFixed(3)}`
      );
      marker.on("click", () => {
        onSelectOrderRef.current(order.request_id);
      });
      marker.addTo(markersLayer);
    }

    for (const vol of volunteers) {
      const latLng: L.LatLngExpression = [vol.start_lat, vol.start_lon];
      bounds.extend(latLng);
      L.circleMarker(latLng, {
        radius: 7,
        color: "#065f46",
        fillColor: "#10b981",
        fillOpacity: 0.9,
        weight: 2,
      })
        .bindPopup(
          `<strong>Volunteer V${vol.volunteer_id}</strong><br/>` +
            `Capacity: ${vol.capacity}`
        )
        .addTo(markersLayer);
    }

    if (!hasFittedBoundsRef.current && bounds.isValid()) {
      map.fitBounds(bounds, { padding: [24, 24] });
      hasFittedBoundsRef.current = true;
    }
  }, [
    orders,
    volunteers,
    assignmentByOrder,
    unassignedByOrder,
    selectedOrderId,
    showCoverage,
    nearestVolunteerKm,
  ]);

  useEffect(() => {
    const linesLayer = linesLayerRef.current;
    if (!linesLayer) {
      return;
    }

    linesLayer.clearLayers();
    if (!showLines) {
      return;
    }

    const volById = new Map(volunteers.map((v) => [v.volunteer_id, v]));

    for (const assignment of assignments) {
      const order = orderById.get(assignment.request_id);
      const vol = volById.get(assignment.volunteer_id);
      if (!order || !vol) {
        continue;
      }

      const isSelected = assignment.request_id === selectedOrderId;
      const line = L.polyline(
        [
          [vol.start_lat, vol.start_lon],
          [order.pickup_lat, order.pickup_lon],
        ],
        {
          color: isSelected ? "#dc2626" : "#475569",
          weight: isSelected ? 4 : 1.75,
          opacity: isSelected ? 0.95 : 0.35,
        }
      );

      line.on("click", () => {
        onSelectOrderRef.current(assignment.request_id);
      });
      line.addTo(linesLayer);
      if (isSelected) {
        line.bringToFront();
      }
    }
  }, [showLines, orderById, volunteers, assignments, selectedOrderId]);

  // Reflow Leaflet canvas when the side panel opens or closes.
  useEffect(() => {
    const map = mapRef.current;
    if (!map) {
      return;
    }
    const timer = window.setTimeout(() => {
      map.invalidateSize();
    }, 50);
    return () => window.clearTimeout(timer);
  }, [selectedOrderId]);

  return (
    <section
      aria-labelledby="map-heading"
      className="rounded-lg border border-slate-200 bg-white p-4 shadow-xs"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 id="map-heading" className="text-base font-semibold text-slate-900">
            Pickup &amp; Volunteer Dispatch Map
          </h2>
          <p className="text-xs text-slate-600">
            Click any order marker or assignment line to inspect slot timing, component scores, or unserved reasons.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            id={coverageSwitchId}
            type="button"
            role="switch"
            aria-checked={showCoverage}
            aria-label="Coverage overlay (unserved non-perishable distance)"
            onClick={() => setShowCoverage((prev) => !prev)}
            className="inline-flex min-h-8 cursor-pointer items-center gap-2.5 rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm font-medium text-slate-800 hover:bg-slate-100"
          >
            <span
              aria-hidden="true"
              className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors ${
                showCoverage ? "bg-violet-700" : "bg-slate-300"
              }`}
            >
              <span
                className={`inline-block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                  showCoverage ? "translate-x-4.5" : "translate-x-1"
                }`}
              />
            </span>
            <span>Coverage overlay</span>
          </button>

          <button
            id={switchId}
            type="button"
            role="switch"
            aria-checked={showLines}
            aria-label={`Show assignment lines (${assignments.length})`}
            onClick={() => setShowLines((prev) => !prev)}
            className="inline-flex min-h-8 cursor-pointer items-center gap-2.5 rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm font-medium text-slate-800 hover:bg-slate-100"
          >
            <span
              aria-hidden="true"
              className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors ${
                showLines ? "bg-blue-600" : "bg-slate-300"
              }`}
            >
              <span
                className={`inline-block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                  showLines ? "translate-x-4.5" : "translate-x-1"
                }`}
              />
            </span>
            <span>Show assignment lines ({assignments.length})</span>
          </button>
        </div>
      </div>

      <div
        ref={mapContainerRef}
        role="region"
        aria-label="Order pickup and volunteer start locations map"
        className="h-[460px] w-full rounded-md border border-slate-200"
      />

      <div className="mt-3 flex flex-wrap items-center gap-5 text-xs text-slate-700">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3 w-3 rounded-full border-2 border-emerald-800 bg-emerald-500" />
          Volunteer Start ({volunteers.length})
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-full border border-amber-700 bg-amber-500" />
          Served Perishable
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-full border border-blue-700 bg-blue-500" />
          Served Non-Perishable
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-3 w-3 rounded-full border-2 border-dashed border-red-600 bg-red-100" />
          Unassigned ({unassigned.length})
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 bg-slate-600" />
          Volunteer → Assigned Order
        </span>
        {showCoverage && (
          <span className="inline-flex items-center gap-1.5 font-medium text-violet-900">
            <span className="inline-block h-3 w-3 rounded-full border-2 border-violet-900 bg-violet-600" />
            Unserved Non-Perishable (&lt;40 / 40–80 / &ge;80 km to nearest volunteer)
          </span>
        )}
        {selectedOrderId !== null && (
          <span className="inline-flex items-center gap-1.5 font-medium text-red-700">
            <span className="inline-block h-0.5 w-4 bg-red-600" />
            Selected (Order #{selectedOrderId})
          </span>
        )}
      </div>

      {unassigned.length > 0 && (
        <div className="mt-4 rounded-md border border-red-200 bg-red-50/40 p-3">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-red-900">
              Unassigned Orders ({unassigned.length})
            </h3>
            <span className="text-[11px] text-red-800">
              Click an order to locate it on the map
            </span>
          </div>
          <div className="max-h-40 overflow-y-auto rounded border border-red-200 bg-white">
            <ul className="divide-y divide-slate-100 text-xs">
              {unassigned.map((item) => {
                const order = orderById.get(item.request_id);
                const isSelected = item.request_id === selectedOrderId;
                return (
                  <li key={item.request_id}>
                    <button
                      type="button"
                      onClick={() => onSelectOrder(item.request_id)}
                      className={`flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left hover:bg-red-50/60 ${
                        isSelected ? "bg-red-50 font-semibold" : ""
                      }`}
                    >
                      <span className="text-slate-800">
                        Order #{item.request_id}
                        {order && (
                          <span className="ml-2 text-slate-500">
                            {order.perishable ? "Perishable" : "Standard"} · Qty {order.quantity} ·{" "}
                            {formatTimeShort(order.ready_time)}–{formatTimeShort(order.spoil_deadline)}
                          </span>
                        )}
                      </span>
                      <span
                        className={`shrink-0 rounded px-1.5 py-0.5 text-[11px] font-medium ${
                          item.reason === "no_feasible_slot"
                            ? "bg-rose-100 text-rose-800"
                            : "bg-amber-100 text-amber-800"
                        }`}
                      >
                        {item.reason}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}

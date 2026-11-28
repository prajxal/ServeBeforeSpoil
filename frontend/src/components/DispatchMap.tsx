import { useEffect, useId, useRef, useState } from "react";
import L from "leaflet";
import type { AssignmentOut, OrderOut, VolunteerOut } from "../types";

interface DispatchMapProps {
  orders: OrderOut[];
  volunteers: VolunteerOut[];
  assignments: AssignmentOut[];
  selectedOrderId: number | null;
  onSelectOrder: (orderId: number) => void;
}

export function DispatchMap({
  orders,
  volunteers,
  assignments,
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
  const switchId = useId();

  useEffect(() => {
    if (typeof HTMLInputElement !== "undefined" && !("switch" in HTMLInputElement.prototype)) {
      void import("input-switch-polyfill");
    }
  }, []);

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

      const marker = L.circleMarker(latLng, {
        radius: isSelected ? 8 : order.perishable ? 5 : 4,
        color: isSelected ? "#0f172a" : order.perishable ? "#b45309" : "#1d4ed8",
        fillColor: order.perishable ? "#f59e0b" : "#3b82f6",
        fillOpacity: isSelected ? 1 : 0.8,
        weight: isSelected ? 3 : 1,
      });

      marker.bindPopup(
        `<strong>Order #${order.request_id}</strong><br/>` +
          `Type: ${order.perishable ? "Perishable" : "Non-perishable"}<br/>` +
          `Quantity: ${order.quantity}<br/>` +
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
  }, [orders, volunteers, selectedOrderId]);

  useEffect(() => {
    const linesLayer = linesLayerRef.current;
    if (!linesLayer) {
      return;
    }

    linesLayer.clearLayers();
    if (!showLines) {
      return;
    }

    const orderById = new Map(orders.map((o) => [o.request_id, o]));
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
  }, [showLines, orders, volunteers, assignments, selectedOrderId]);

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
            Click any order marker or assignment line to inspect candidate scores and runner-up explanations.
          </p>
        </div>

        <label
          htmlFor={switchId}
          className="inline-flex min-h-8 cursor-pointer items-center gap-2.5 rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm font-medium text-slate-800"
        >
          <input
            id={switchId}
            type="checkbox"
            checked={showLines}
            onChange={(e) => setShowLines(e.target.checked)}
            {...({ switch: "" } as Record<string, unknown>)}
          />
          <span>Show assignment lines ({assignments.length})</span>
        </label>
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
          Perishable Order Pickup
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-full border border-blue-700 bg-blue-500" />
          Non-Perishable Order Pickup
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 bg-slate-600" />
          Volunteer → Assigned Order
        </span>
        {selectedOrderId !== null && (
          <span className="inline-flex items-center gap-1.5 font-medium text-red-700">
            <span className="inline-block h-0.5 w-4 bg-red-600" />
            Selected Match (Order #{selectedOrderId})
          </span>
        )}
      </div>
    </section>
  );
}

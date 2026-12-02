# Modeling and Data Limitations

ServeBeforeSpoil is an evaluation and decision-support prototype built on the FoodGo Test Dataset. Every result reported by the system is subject to the following concrete limitations:

1. **Haversine distance rather than road-network travel distance**
   All spatial distances (`distance_km`) are computed using great-circle haversine distance (`R = 6371.0 km`) between coordinates in Pittsburgh. This ignores one-way streets, bridges, river crossings, elevation, traffic congestion, and parking/loading overhead.

2. **Hub-and-spoke start/end simplification with no trip chaining**
   Route distance for an assignment `(volunteer v, order o)` is modeled independently as `haversine(v.start -> o.pickup) + haversine(o.dropoff -> v.end)` (when `use_end_location=True`). Consecutive assignments by the same volunteer across adjacent slots do not chain `order_k.dropoff -> order_{k+1}.pickup`, so multi-trip deadhead distances and vehicle locations between slots are not tracked.

3. **Fixed discrete slot length with no explicit travel-time constraint**
   The dispatch day (`09:00–17:00`) is discretized into fixed slots (default `30` minutes), and each volunteer can serve at most one order per slot. Slot feasibility does not verify whether actual driving + loading time between `v.start`, `o.pickup`, and `o.dropoff` fits inside `slot_minutes`, nor does it prevent back-to-back assignments whose drop-off and next pickup are far apart.

4. **Simulated order ready times and perishable shelf lives**
   In the raw FoodGo CSVs (`foodgo-orders.csv`), all 500 orders share an identical `09:00–17:00` pickup and drop-off window. To evaluate time-aware dispatch, the default `"simulated"` scenario synthesizes `ready_time` (uniformly over `09:00–15:00` in 15-minute increments) and `shelf_life_min` (`{90, 120, 180, 240}` minutes with probabilities `[0.25, 0.35, 0.25, 0.15]` for the 89 perishable orders). These temporal values are **simulated**, not observed timestamps from 412 Food Rescue.

5. **Single static offline day (clairvoyant batch solve)**
   The exact solver `solve_slot_assignment` assumes all order ready times, quantities, and spoilage deadlines for the full day are known up front (`offline` optimization). By contrast, time-stepped baselines (`fifo`, `nearest_greedy`, `edf`, `random`, `rounds_hungarian`) only inspect orders available at each slot. In real operations, donations arrive dynamically and volunteers can cancel or run late.

6. **Small dataset size (`N = 500` orders, `V = 50` volunteers)**
   The FoodGo test instance contains 500 orders (89 perishable, 411 non-perishable) and 50 volunteers with 332 available 30-minute volunteer-slots. Because `linear_sum_assignment` scales as $O((R + N)^3)$ on dense rectangular matrices, solve time is fast here (`~34 ms`), but much larger city-scale fleets would require sparse min-cost max-flow or rolling-horizon solvers.

7. **Sensitivity to simulation parameters**
   KPI gaps between `slot_lsa` and baselines (e.g. `edf`, `nearest_greedy`) depend directly on `slot_minutes`, `ready_window`, `shelf_life_probs`, and component weights. For example, at default weights (`urgency=0.20`, `slot_minutes=30`), `edf` spoils fewer perishables at higher route distance, whereas shifting `urgency >= 0.30` or shortening `slot_minutes` reverses that ordering.

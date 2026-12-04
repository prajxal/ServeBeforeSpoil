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
   The exact solver `solve_slot_assignment` assumes all order ready times, quantities, and spoilage deadlines for the full day are known up front (`offline` optimization). By contrast, time-stepped baselines (`fifo`, `nearest_greedy`, `edf_basic`, `priority_greedy`, `random`, `rounds_hungarian`) only inspect orders available at each slot. In real operations, donations arrive dynamically and volunteers can cancel or run late.

6. **Small dataset size (`N = 500` orders, `V = 50` volunteers) and simulation-replicate seeds**
   The FoodGo test instance contains 500 orders (89 perishable, 411 non-perishable) and 50 volunteers with 332 available 30-minute volunteer-slots. Because `linear_sum_assignment` scales as $O((R + N)^3)$ on dense rectangular matrices, solve time is fast at FoodGo scale (`31.4 ms` in strict default mode at `N = 500`, `12,798.8 ms` on synthetic `N = 5,000`), but much larger city-scale fleets would require sparse min-cost max-flow or rolling-horizon solvers. In addition, the 30 `TEST_SEEDS` (`42..71`) are simulation replicates over the same 500 orders and 50 volunteers, not independent cities or days. `TUNING_SEEDS = 100..129` (disjoint) are used for selecting the strict default freshness weight (`w_freshness = 0.10`) and for the retained balanced/soft-mode urgency comparison (`w_urgency = 0.45`).

7. **Demand-starved early slots vs. invariant saturation later in the day**
   Across all 30 test seeds (`slot_minutes = 30`), `09:00–09:30` has `22` volunteers available while on average only `19.80` orders are ready (`19.03` served, `2.97 +/- 1.11` idle slots). From `09:30` onward, cumulative ready orders (`60.3` to `500.0`) strictly exceed available volunteer-slots (`12` to `38` per slot), saturating all remaining shifts (`0` idle slots). Consequently, `served_pct` (`65.80%`), `slot_utilisation` (`0.991`), and `load_gini` (`0.0743`) are identical across all full-day policies by construction.

   | Hour | Slot Window | Volunteers Available | Newly Ready (Mean) | Cumulative Ready (Mean) | Slots Used (Mean) | Idle Slots (Mean +/- 95% CI) | Regime |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | 09:00-10:00 | 09:00-09:30 | 22 | 19.80 | 19.80 | 19.03 | 2.97 +/- 1.11 | Demand-starved |
   | 09:00-10:00 | 09:30-10:00 | 22 | 40.50 | 60.30 | 21.97 | 0.03 +/- 0.07 | Transition |
   | 10:00-11:00 | 10:00-10:30 | 22 | 42.33 | 102.63 | 22.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 10:00-11:00 | 10:30-11:00 | 22 | 38.40 | 141.03 | 22.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 11:00-12:00 | 11:00-11:30 | 38 | 40.83 | 181.87 | 38.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 11:00-12:00 | 11:30-12:00 | 38 | 38.17 | 220.03 | 38.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 12:00-13:00 | 12:00-12:30 | 16 | 41.60 | 261.63 | 16.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 12:00-13:00 | 12:30-13:00 | 16 | 41.30 | 302.93 | 16.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 13:00-14:00 | 13:00-13:30 | 16 | 39.70 | 342.63 | 16.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 13:00-14:00 | 13:30-14:00 | 16 | 39.57 | 382.20 | 16.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 14:00-15:00 | 14:00-14:30 | 28 | 40.40 | 422.60 | 28.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 14:00-15:00 | 14:30-15:00 | 28 | 37.67 | 460.27 | 28.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 15:00-16:00 | 15:00-15:30 | 12 | 39.73 | 500.00 | 12.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 15:00-16:00 | 15:30-16:00 | 12 | 0.00 | 500.00 | 12.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 16:00-17:00 | 16:00-16:30 | 12 | 0.00 | 500.00 | 12.00 | 0.00 +/- 0.00 | Supply-saturated |
   | 16:00-17:00 | 16:30-17:00 | 12 | 0.00 | 500.00 | 12.00 | 0.00 +/- 0.00 | Supply-saturated |

8. **Sensitivity to objective priority mode, secondary criteria weights, and the `0.95` freshness rule**
   Under strict mode (`priority_mode="strict"`, `penalty=N+1`), the zero-tuning distance reference `slot_lsa_strict_shortest` (`distance=1.0`) saves `100.00%` of feasibly savable perishables (`0.00` spoiled) at `62.58 +/- 0.48 km/vol` — only `+3.10 +/- 0.12 km/vol` (`+5.19%`) above `pure_distance_optimum` (`59.72 +/- 0.51 km/vol`, `35.70` spoiled) and `-5.28 km/vol` shorter than `priority_greedy` (`67.86 +/- 0.60 km/vol`, `0.00` spoiled). However, pure distance tie-breaking yields lower mean perishable pickup freshness (`0.752 +/- 0.010` vs. `0.944 +/- 0.003` for `priority_greedy`). Adding `0.10` secondary weight on freshness (`slot_lsa_strict`, `"Fresh & short"`: `distance=0.90, freshness=0.10`) achieves `0.905 +/- 0.004` freshness (`0.00` spoiled) at `62.82 +/- 0.47 km/vol` (`+0.24 km/vol` over `slot_lsa_strict_shortest`, `-5.04 km/vol` / `-7.42%` shorter than `priority_greedy`). **Methodological disclosure:** `w_freshness = 0.10` was selected strictly on `TUNING_SEEDS = 100..129` via the fixed rule "smallest `w_freshness` with tuning-seed mean freshness `>= 0.95 * mean_freshness(priority_greedy)` (`0.896`)" — however, the `0.95` threshold factor itself was chosen after inspecting the Task 8 test-seed secondary sensitivity table (`freshness=0.10` yielding `0.905` vs. `0.944`), making `0.95` a post-hoc design choice rather than an independently cross-validated parameter. Soft balanced mode (`slot_lsa_soft`, `0.2406/0.1719/0.1375/0.45`, penalty `0`) leaves `0.40 +/- 0.23` perishables spoiled and adds `+9.94 km/vol` over `slot_lsa_strict`.

9. **Spatial equity limitation: remote non-perishable orders are preferentially left unserved**
   Because slot availability (`332` volunteer-slots) cannot cover all `500` orders (`171` orders remain unserved per seed), distance-weighted optimization concentrates unserved orders in neighborhoods farther from volunteer start locations. Across `30` test seeds over the `411` non-perishable orders, `slot_lsa_strict` serves **`78.6 +/- 1.6%`** of the nearest quintile (`Q1`) versus only **`42.0 +/- 1.4%`** of the farthest quintile (`Q5`), a quintile spread of `38.3 +/- 2.0` percentage points; unserved non-perishable orders lie `2.69 +/- 0.03 km` from the nearest volunteer start versus `1.83 +/- 0.02 km` for served ones (`slot_lsa_strict_shortest`: `78.6%` vs `42.4%`, `priority_greedy`: `78.1%` vs `40.8%`, `pure_distance_optimum`: `86.5%` vs `48.3%`). We intentionally keep the solver unmodified and document this structural trade-off rather than hiding or post-hoc re-weighting remote routes.

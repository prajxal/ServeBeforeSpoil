| Method | Mode | Explicit Weights (D/F/C/U) | Priority Handling |
| --- | --- | --- | --- |
| slot_lsa_strict | strict | D=0.9000, F=0.1000, C=0.0000, U=0.0000 | Strict skip penalty M = N_orders + 1 on perishables ('Fresh & short', tuned w_f=0.10 on TUNING_SEEDS) |
| slot_lsa_strict_shortest | strict | D=1.0000, F=0.0000, C=0.0000, U=0.0000 | Strict skip penalty M = N_orders + 1 on perishables ('Shortest routes', zero tuning) |
| slot_lsa_strict_balanced | strict | D=0.4375, F=0.3125, C=0.2500, U=0.0000 | Strict skip penalty M = N_orders + 1 on perishables ('Balanced criteria', fixed secondary weights) |
| slot_lsa_soft | balanced | D=0.2406, F=0.1719, C=0.1375, U=0.4500 | Soft penalty 0; urgency weight 0.45 tuned on TUNING_SEEDS (Task 7 operating point) |
| slot_lsa_untuned | balanced | D=0.3500, F=0.2500, C=0.2000, U=0.2000 | Soft penalty 0; pre-tuning weights (0.35/0.25/0.20/0.20) |
| priority_greedy | heuristic | D=1.0000, F=0.0000, C=0.0000, U=0.0000 | Per-slot phase 1: perishables by (spoil_deadline, min_km); phase 2: nearest non-perishable pairs |
| edf_basic | heuristic | D=1.0000, F=0.0000, C=0.0000, U=0.0000 | Per-slot ordering by (spoil_deadline, ready_time, request_id) + nearest eligible volunteer |
| rounds_hungarian | balanced | D=1.0000, F=0.0000, C=0.0000, U=0.0000 | Myopic per-slot LSA with distance-only weights (same secondary weights as strict_shortest), penalty 0 |
| rounds_hungarian_soft | balanced | D=0.2406, F=0.1719, C=0.1375, U=0.4500 | Myopic per-slot LSA with Step 7 SOFT_TUNED_WEIGHTS, penalty 0 |
| nearest_greedy | heuristic | D=1.0000, F=0.0000, C=0.0000, U=0.0000 | Per-slot globally shortest feasible (volunteer, order) pairs without perishable priority |
| fifo | heuristic | D=1.0000, F=0.0000, C=0.0000, U=0.0000 | Per-slot request_id arrival order + nearest eligible volunteer without perishable priority |
| random | heuristic | D=1.0000, F=0.0000, C=0.0000, U=0.0000 | Per-slot uniform random eligible volunteer assignment (seeded RNG) without perishable priority |
| pure_distance_optimum | balanced | D=1.0000, F=0.0000, C=0.0000, U=0.0000 | Exact global max-cardinality then minimum total km (penalty 0, distance floor) |
| perishable_upper_bound | reference | N/A (graph matching) | Exact maximum-cardinality bipartite matching on perishable orders (graph bound) |

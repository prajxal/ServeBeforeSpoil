# ServeBeforeSpoil Reproducible Results

- **Git provenance:** `7a7466e` (commit `7a7466e`)
- **Default Scenario ID:** `dbd8c181607a` (`mode="simulated"`, `slot_minutes=30`, `use_end_location=True`)
- **Seed Split:** Disjoint `TUNING_SEEDS = 100..129` (`30` seeds) for weight selection; `TEST_SEEDS = 42..71` (`30` held-out seeds) for evaluation.
- **Tuned `DEFAULT_WEIGHTS`:** `distance=0.2406`, `freshness=0.1719`, `capacity=0.1375`, `urgency=0.45`
- **Provenance:** Every deterministic scalar cited here is stored in `docs/results/numbers.json` with experiment name, seeds, `scenario_id`, `git_commit`, and `git_describe`.

---

## 1. Dataset Description
| Entity | Value | Details | Provenance |
| --- | --- | --- | --- |
| Orders (Total) | 500 | 0 dropped; Pittsburgh FoodGo CSV | Real |
| Orders (Perishable) | 89 (17.8%) | Raw window 09:00-17:00 for all rows | Real |
| Orders (Non-Perishable) | 411 (82.2%) | Raw window 09:00-17:00 for all rows | Real |
| Volunteers (Total) | 50 | 3 shift patterns: 08-12, 11-15, 14-18 | Real |
| Available 30m Volunteer-Slots | 332 | Across 16 discrete slots (09:00-17:00) | Real shifts / Slot grid |

## 2. Scenario Configuration & Seed Split
| Parameter | Value | Provenance |
| --- | --- | --- |
| mode | simulated | Simulated |
| tuning_seeds | 100..129 (30 disjoint seeds) | Simulated |
| test_seeds | 42..71 (30 held-out seeds) | Simulated |
| day_window | 09:00-17:00 (30m slots) | Real / Config |
| ready_window | 09:00-15:00 (15m step) | Simulated |
| shelf_life_choices_min | 90, 120, 180, 240 (probs 0.25, 0.35, 0.25, 0.15) | Simulated |
| use_end_location | True | Config |
| untuned_weights | D=0.35, F=0.25, C=0.20, U=0.20 | Config (slot_lsa_untuned) |
| tuned_default_weights | D=0.2406, F=0.1719, C=0.1375, U=0.45 | Tuned on TUNING_SEEDS |

## 3. Urgency Weight Tuning on `TUNING_SEEDS` (`100..129`)
Selection rule fixed before running on test seeds: choose minimum mean `perishable_spoiled_count`, then among candidates within `0.5` spoiled of that minimum, pick the lowest `mean_volunteer_km`.

| Urgency Weight | Weights (D/F/C/U) | Spoiled | Perish Saved % | Vol km | Freshness | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| 0.20 | 0.3500/0.2500/0.2000/0.20 | 17.63 +/- 0.86 | 80.19 +/- 0.97 | 69.99 +/- 0.46 | 0.948 +/- 0.003 |  |
| 0.25 | 0.3281/0.2344/0.1875/0.25 | 11.27 +/- 0.80 | 87.34 +/- 0.90 | 70.62 +/- 0.47 | 0.945 +/- 0.003 |  |
| 0.30 | 0.3062/0.2188/0.1750/0.30 | 5.87 +/- 0.65 | 93.41 +/- 0.73 | 71.43 +/- 0.46 | 0.943 +/- 0.002 |  |
| 0.35 | 0.2844/0.2031/0.1625/0.35 | 2.67 +/- 0.57 | 97.00 +/- 0.64 | 71.93 +/- 0.46 | 0.943 +/- 0.003 |  |
| 0.40 | 0.2625/0.1875/0.1500/0.40 | 0.73 +/- 0.26 | 99.18 +/- 0.29 | 72.31 +/- 0.46 | 0.942 +/- 0.003 |  |
| 0.45 | 0.2406/0.1719/0.1375/0.45 | 0.17 +/- 0.17 | 99.81 +/- 0.19 | 72.45 +/- 0.47 | 0.941 +/- 0.003 | YES |
| 0.50 | 0.2187/0.1562/0.1250/0.50 | 0.03 +/- 0.07 | 99.96 +/- 0.08 | 72.48 +/- 0.47 | 0.941 +/- 0.003 |  |
| 0.55 | 0.1969/0.1406/0.1125/0.55 | 0.00 +/- 0.00 | 100.00 +/- 0.00 | 72.50 +/- 0.47 | 0.941 +/- 0.003 |  |
| 0.60 | 0.1750/0.1250/0.1000/0.60 | 0.00 +/- 0.00 | 100.00 +/- 0.00 | 72.50 +/- 0.47 | 0.941 +/- 0.003 |  |

## 4. Test-Seed Comparison (`TEST_SEEDS = 42..71`, Mean +/- 95% Student's *t* CI)
**Omitted invariant KPIs note:** `served_pct` (`65.80 +/- 0.22%`), `slot_utilisation` (`0.991 +/- 0.003`), and `load_gini` (`0.0743 +/- 0.0031`) are identical across every full-day policy by construction because demand (`500` orders) far exceeds post-09:30 volunteer capacity (`332` fixed slots across `50` volunteers), saturating all shifts after the first slot. The feasibility upper bound `perishable_upper_bound` shows at most `89.00 +/- 0.00` of `89` perishables (`100.00%`) can be served under slot/shift/capacity feasibility.

Why `edf_basic` matches `fifo` distance (`~100 km/vol`): all `411` non-perishable orders share `spoil_deadline = 17:00`, so breaking equal-deadline ties by `(ready_time, request_id)` dispatches non-perishables in an order uncorrelated with distance; `priority_greedy` fixes this by dispatching remaining non-perishables with global nearest-pair greedy.

| Method | Perish Saved % | Pct of Bound % | Spoiled | Freshness | Wait P (m) | Wait NP (m) | Vol km |
| --- | --- | --- | --- | --- | --- | --- | --- |
| slot_lsa | 99.55 +/- 0.26 | 99.55 +/- 0.26 | 0.40 +/- 0.23 | 0.943 +/- 0.003 | 7.4 +/- 0.3 | 49.8 +/- 2.0 | 72.76 +/- 0.52 |
| slot_lsa_untuned | 79.81 +/- 0.99 | 79.81 +/- 0.99 | 17.97 +/- 0.89 | 0.950 +/- 0.003 | 6.4 +/- 0.3 | 48.2 +/- 1.9 | 70.45 +/- 0.51 |
| priority_greedy | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 0.00 +/- 0.00 | 0.944 +/- 0.003 | 7.1 +/- 0.3 | 59.3 +/- 1.9 | 67.86 +/- 0.60 |
| edf_basic | 89.29 +/- 1.18 | 89.29 +/- 1.18 | 9.53 +/- 1.05 | 0.942 +/- 0.003 | 7.3 +/- 0.4 | 104.1 +/- 2.9 | 100.40 +/- 0.86 |
| rounds_hungarian | 98.39 +/- 0.50 | 98.39 +/- 0.50 | 1.43 +/- 0.45 | 0.944 +/- 0.003 | 7.1 +/- 0.3 | 45.1 +/- 1.9 | 76.35 +/- 0.45 |
| nearest_greedy | 52.88 +/- 1.80 | 52.88 +/- 1.80 | 41.93 +/- 1.60 | 0.835 +/- 0.009 | 24.2 +/- 1.6 | 49.3 +/- 1.7 | 62.53 +/- 0.63 |
| fifo | 51.91 +/- 1.18 | 51.91 +/- 1.18 | 42.80 +/- 1.05 | 0.846 +/- 0.010 | 22.0 +/- 1.7 | 32.7 +/- 1.2 | 100.49 +/- 0.73 |
| random | 54.98 +/- 1.84 | 54.98 +/- 1.84 | 40.07 +/- 1.64 | 0.753 +/- 0.012 | 36.1 +/- 2.1 | 62.5 +/- 1.8 | 156.54 +/- 0.94 |
| lexi_reference | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 0.00 +/- 0.00 | 0.943 +/- 0.003 | 7.4 +/- 0.3 | 49.7 +/- 2.0 | 72.88 +/- 0.50 |
| perishable_upper_bound | 100.00 +/- 0.00 | 100.00 +/- 0.00 | 0.00 +/- 0.00 | N/A | N/A | N/A | N/A |

## 5. Per-Seed Win Counts & Paired Mean Differences (`TEST_SEEDS = 42..71`)
| Comparison | Metric | Wins | Ties | Losses | Paired Diff +/- 95% CI |
| --- | --- | --- | --- | --- | --- |
| slot_lsa vs priority_greedy | Spoiled Count | 0 of 30 | 20 | 10 | +0.400 +/- 0.232 |
| slot_lsa vs priority_greedy | Mean Vol km | 0 of 30 | 0 | 30 | +4.898 +/- 0.264 |
| slot_lsa vs priority_greedy | Perishables Saved % | 0 of 30 | 20 | 10 | -0.449 +/- 0.261 |
| slot_lsa vs priority_greedy | Freshness | 2 of 30 | 7 | 21 | -0.002 +/- 0.001 |
| slot_lsa vs edf_basic | Spoiled Count | 30 of 30 | 0 | 0 | -9.133 +/- 1.022 |
| slot_lsa vs edf_basic | Mean Vol km | 30 of 30 | 0 | 0 | -27.649 +/- 0.864 |
| slot_lsa vs edf_basic | Perishables Saved % | 30 of 30 | 0 | 0 | +10.264 +/- 1.148 |
| slot_lsa vs edf_basic | Freshness | 18 of 30 | 0 | 12 | +0.001 +/- 0.001 |
| slot_lsa vs slot_lsa_untuned | Spoiled Count | 30 of 30 | 0 | 0 | -17.567 +/- 0.886 |
| slot_lsa vs slot_lsa_untuned | Mean Vol km | 0 of 30 | 0 | 30 | +2.308 +/- 0.220 |
| slot_lsa vs slot_lsa_untuned | Perishables Saved % | 30 of 30 | 0 | 0 | +19.738 +/- 0.996 |
| slot_lsa vs slot_lsa_untuned | Freshness | 0 of 30 | 0 | 30 | -0.007 +/- 0.001 |
| slot_lsa vs rounds_hungarian | Spoiled Count | 19 of 30 | 11 | 0 | -1.033 +/- 0.422 |
| slot_lsa vs rounds_hungarian | Mean Vol km | 30 of 30 | 0 | 0 | -3.592 +/- 0.304 |
| slot_lsa vs rounds_hungarian | Perishables Saved % | 19 of 30 | 11 | 0 | +1.161 +/- 0.474 |
| slot_lsa vs rounds_hungarian | Freshness | 4 of 30 | 6 | 20 | -0.001 +/- 0.001 |

## 6. Supply Sensitivity Across Slot Durations (`15m..60m`, `TEST_SEEDS = 42..71`, Fixed Tuned Weights)
| Slot (m) | Avail Slots | Method | Served % | Perish Saved % | Pct of Bound % | Spoiled | Vol km |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 664 | slot_lsa | 100.00 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 108.51 +/- 0.51 |
| 15 | 664 | slot_lsa_untuned | 100.00 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 108.51 +/- 0.51 |
| 15 | 664 | priority_greedy | 100.00 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 127.98 +/- 0.83 |
| 15 | 664 | edf_basic | 100.00 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 144.80 +/- 0.87 |
| 15 | 664 | rounds_hungarian | 100.00 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 126.59 +/- 0.42 |
| 15 | 664 | nearest_greedy | 99.75 | 98.58 +/- 0.57 | 98.58 | 1.27 +/- 0.51 | 126.87 +/- 0.82 |
| 15 | 664 | fifo | 99.66 | 98.09 +/- 0.63 | 98.09 | 1.70 +/- 0.56 | 144.50 +/- 0.76 |
| 15 | 664 | random | 99.95 | 99.70 +/- 0.22 | 99.70 | 0.27 +/- 0.19 | 238.23 +/- 0.90 |
| 15 | 664 | lexi_reference | 100.00 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 108.51 +/- 0.51 |
| 15 | 664 | perishable_upper_bound | N/A | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | N/A |
| 20 | 498 | slot_lsa | 94.39 | 99.96 +/- 0.08 | 99.96 | 0.03 +/- 0.07 | 107.97 +/- 1.65 |
| 20 | 498 | slot_lsa_untuned | 94.39 | 97.90 +/- 0.60 | 97.90 | 1.87 +/- 0.53 | 107.68 +/- 1.71 |
| 20 | 498 | priority_greedy | 94.39 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 113.57 +/- 2.03 |
| 20 | 498 | edf_basic | 94.39 | 96.44 +/- 0.95 | 96.44 | 3.17 +/- 0.85 | 142.88 +/- 2.00 |
| 20 | 498 | rounds_hungarian | 94.39 | 99.51 +/- 0.21 | 99.51 | 0.43 +/- 0.19 | 116.19 +/- 1.69 |
| 20 | 498 | nearest_greedy | 94.17 | 84.79 +/- 1.23 | 84.79 | 13.53 +/- 1.09 | 111.92 +/- 2.07 |
| 20 | 498 | fifo | 94.21 | 84.91 +/- 1.68 | 84.91 | 13.43 +/- 1.49 | 142.93 +/- 1.59 |
| 20 | 498 | random | 94.31 | 87.87 +/- 1.60 | 87.87 | 10.80 +/- 1.42 | 225.59 +/- 2.28 |
| 20 | 498 | lexi_reference | 94.39 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 107.98 +/- 1.65 |
| 20 | 498 | perishable_upper_bound | N/A | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | N/A |
| 30 | 332 | slot_lsa | 65.80 | 99.55 +/- 0.26 | 99.55 | 0.40 +/- 0.23 | 72.76 +/- 0.52 |
| 30 | 332 | slot_lsa_untuned | 65.80 | 79.81 +/- 0.99 | 79.81 | 17.97 +/- 0.89 | 70.45 +/- 0.51 |
| 30 | 332 | priority_greedy | 65.80 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 67.86 +/- 0.60 |
| 30 | 332 | edf_basic | 65.80 | 89.29 +/- 1.18 | 89.29 | 9.53 +/- 1.05 | 100.40 +/- 0.86 |
| 30 | 332 | rounds_hungarian | 65.80 | 98.39 +/- 0.50 | 98.39 | 1.43 +/- 0.45 | 76.35 +/- 0.45 |
| 30 | 332 | nearest_greedy | 65.80 | 52.88 +/- 1.80 | 52.88 | 41.93 +/- 1.60 | 62.53 +/- 0.63 |
| 30 | 332 | fifo | 65.80 | 51.91 +/- 1.18 | 51.91 | 42.80 +/- 1.05 | 100.49 +/- 0.73 |
| 30 | 332 | random | 65.80 | 54.98 +/- 1.84 | 54.98 | 40.07 +/- 1.64 | 156.54 +/- 0.94 |
| 30 | 332 | lexi_reference | 65.80 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 72.88 +/- 0.50 |
| 30 | 332 | perishable_upper_bound | N/A | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | N/A |
| 45 | 204 | slot_lsa | 40.21 | 94.94 +/- 0.75 | 94.94 | 4.50 +/- 0.66 | 44.99 +/- 0.39 |
| 45 | 204 | slot_lsa_untuned | 40.21 | 51.54 +/- 1.21 | 51.54 | 43.13 +/- 1.08 | 41.49 +/- 0.39 |
| 45 | 204 | priority_greedy | 40.21 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 43.76 +/- 0.52 |
| 45 | 204 | edf_basic | 40.21 | 89.25 +/- 1.19 | 89.25 | 9.57 +/- 1.06 | 61.53 +/- 0.52 |
| 45 | 204 | rounds_hungarian | 40.21 | 93.11 +/- 0.67 | 93.11 | 6.13 +/- 0.59 | 45.72 +/- 0.41 |
| 45 | 204 | nearest_greedy | 40.21 | 29.36 +/- 1.36 | 29.36 | 62.87 +/- 1.21 | 33.88 +/- 0.43 |
| 45 | 204 | fifo | 40.21 | 26.29 +/- 1.17 | 26.29 | 65.60 +/- 1.04 | 61.85 +/- 0.48 |
| 45 | 204 | random | 40.21 | 30.00 +/- 1.74 | 30.00 | 62.30 +/- 1.55 | 95.53 +/- 0.83 |
| 45 | 204 | lexi_reference | 40.21 | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 45.84 +/- 0.38 |
| 45 | 204 | perishable_upper_bound | N/A | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | N/A |
| 60 | 166 | slot_lsa | 32.61 | 82.96 +/- 1.47 | 88.06 | 15.17 +/- 1.31 | 35.86 +/- 0.37 |
| 60 | 166 | slot_lsa_untuned | 32.61 | 37.83 +/- 1.53 | 40.18 | 55.33 +/- 1.36 | 33.02 +/- 0.36 |
| 60 | 166 | priority_greedy | 32.61 | 94.20 +/- 0.96 | 100.00 | 5.17 +/- 0.85 | 37.42 +/- 0.50 |
| 60 | 166 | edf_basic | 32.61 | 83.45 +/- 1.26 | 88.61 | 14.73 +/- 1.12 | 50.01 +/- 0.48 |
| 60 | 166 | rounds_hungarian | 32.61 | 81.05 +/- 1.45 | 86.03 | 16.87 +/- 1.29 | 36.09 +/- 0.40 |
| 60 | 166 | nearest_greedy | 32.61 | 21.39 +/- 1.43 | 22.69 | 69.97 +/- 1.28 | 26.66 +/- 0.41 |
| 60 | 166 | fifo | 32.61 | 18.13 +/- 1.22 | 19.23 | 72.87 +/- 1.09 | 50.10 +/- 0.48 |
| 60 | 166 | random | 32.61 | 22.51 +/- 1.37 | 23.87 | 68.97 +/- 1.21 | 77.62 +/- 1.15 |
| 60 | 166 | lexi_reference | 32.61 | 94.20 +/- 0.96 | 100.00 | 5.17 +/- 0.85 | 37.62 +/- 0.41 |
| 60 | 166 | perishable_upper_bound | N/A | 94.20 +/- 0.96 | 100.00 | 5.17 +/- 0.85 | N/A |

## 7. Shelf-Life Sensitivity (`x0.5, x1.0, x1.5`, `TEST_SEEDS = 42..71`, Fixed Tuned Weights)
| Multiplier | Shelf Lives (m) | Method | Perish Saved % | Pct of Bound % | Spoiled | Vol km | Freshness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| x0.5 | [45, 60, 90, 120] | slot_lsa | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 73.01 +/- 0.52 | 0.890 |
| x0.5 | [45, 60, 90, 120] | slot_lsa_untuned | 84.61 +/- 1.21 | 84.61 | 13.70 +/- 1.07 | 71.08 +/- 0.50 | 0.908 |
| x0.5 | [45, 60, 90, 120] | priority_greedy | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 67.85 +/- 0.59 | 0.890 |
| x0.5 | [45, 60, 90, 120] | edf_basic | 99.33 +/- 0.30 | 99.33 | 0.60 +/- 0.27 | 100.62 +/- 0.79 | 0.890 |
| x0.5 | [45, 60, 90, 120] | lexi_reference | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 73.01 +/- 0.52 | 0.890 |
| x0.5 | [45, 60, 90, 120] | perishable_upper_bound | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | N/A | N/A |
| x1.0 | [90, 120, 180, 240] | slot_lsa | 99.55 +/- 0.26 | 99.55 | 0.40 +/- 0.23 | 72.76 +/- 0.52 | 0.943 |
| x1.0 | [90, 120, 180, 240] | slot_lsa_untuned | 79.81 +/- 0.99 | 79.81 | 17.97 +/- 0.89 | 70.45 +/- 0.51 | 0.950 |
| x1.0 | [90, 120, 180, 240] | priority_greedy | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 67.86 +/- 0.60 | 0.944 |
| x1.0 | [90, 120, 180, 240] | edf_basic | 89.29 +/- 1.18 | 89.29 | 9.53 +/- 1.05 | 100.40 +/- 0.86 | 0.942 |
| x1.0 | [90, 120, 180, 240] | lexi_reference | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 72.88 +/- 0.50 | 0.943 |
| x1.0 | [90, 120, 180, 240] | perishable_upper_bound | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | N/A | N/A |
| x1.5 | [135, 180, 270, 360] | slot_lsa | 98.05 +/- 0.52 | 98.05 | 1.73 +/- 0.46 | 72.34 +/- 0.49 | 0.958 |
| x1.5 | [135, 180, 270, 360] | slot_lsa_untuned | 75.58 +/- 0.95 | 75.58 | 21.73 +/- 0.84 | 70.09 +/- 0.52 | 0.963 |
| x1.5 | [135, 180, 270, 360] | priority_greedy | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 67.77 +/- 0.59 | 0.961 |
| x1.5 | [135, 180, 270, 360] | edf_basic | 78.24 +/- 1.79 | 78.24 | 19.37 +/- 1.59 | 100.32 +/- 0.91 | 0.913 |
| x1.5 | [135, 180, 270, 360] | lexi_reference | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | 72.74 +/- 0.50 | 0.958 |
| x1.5 | [135, 180, 270, 360] | perishable_upper_bound | 100.00 +/- 0.00 | 100.00 | 0.00 +/- 0.00 | N/A | N/A |

## 8. Weight Ablation (`TEST_SEEDS = 42..71`, Fixed Tuned Weights Base)
| Variant | Weights (D/F/C/U) | Perish Saved % | Spoiled | Vol km | Delta Spoiled | Delta Vol km |
| --- | --- | --- | --- | --- | --- | --- |
| full_default | 0.2406/0.1719/0.1375/0.4500 | 99.55 +/- 0.26 | 0.40 +/- 0.23 | 72.76 +/- 0.52 | +0.00 +/- 0.00 | +0.00 +/- 0.00 |
| no_distance | 0.0000/0.2263/0.1811/0.5926 | 100.00 +/- 0.00 | 0.00 +/- 0.00 | 156.47 +/- 0.88 | -0.40 +/- 0.23 | +83.71 +/- 0.93 |
| no_freshness | 0.2906/0.0000/0.1660/0.5434 | 99.85 +/- 0.14 | 0.13 +/- 0.13 | 71.85 +/- 0.50 | -0.27 +/- 0.19 | -0.91 +/- 0.17 |
| no_capacity | 0.2790/0.1993/0.0000/0.5217 | 99.96 +/- 0.08 | 0.03 +/- 0.07 | 63.79 +/- 0.50 | -0.37 +/- 0.23 | -8.97 +/- 0.18 |
| no_urgency | 0.4375/0.3125/0.2500/0.0000 | 54.64 +/- 1.10 | 40.37 +/- 0.98 | 69.35 +/- 0.52 | +39.97 +/- 0.98 | -3.41 +/- 0.21 |

## 9. Slot-by-Slot Demand-Starved Idle Slots (`TEST_SEEDS = 42..71`)
Early `09:00-09:30` volunteer capacity exceeds initially ready orders (`19-20` orders on average vs. `22` available shifts), leaving the only idle slots of the day (`~2-3` slots). From `09:30` onward, cumulative ready orders strictly exceed available volunteer-slots.

| hour_bucket | slot_window | volunteers_available | newly_ready_mean | cum_ready_mean | used_slots_mean | idle_slots_mean | idle_slots_ci | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 09:00-10:00 | 09:00-09:30 | 22 | 19.8 | 19.8 | 19.03 | 2.97 | 1.11 | Demand-starved (ready < avail) |
| 09:00-10:00 | 09:30-10:00 | 22 | 40.5 | 60.3 | 21.97 | 0.03 | 0.07 | Demand-starved (ready < avail) |
| 10:00-11:00 | 10:00-10:30 | 22 | 42.33 | 102.63 | 22.0 | 0.0 | 0.0 | Supply-saturated |
| 10:00-11:00 | 10:30-11:00 | 22 | 38.4 | 141.03 | 22.0 | 0.0 | 0.0 | Supply-saturated |
| 11:00-12:00 | 11:00-11:30 | 38 | 40.83 | 181.87 | 38.0 | 0.0 | 0.0 | Supply-saturated |
| 11:00-12:00 | 11:30-12:00 | 38 | 38.17 | 220.03 | 38.0 | 0.0 | 0.0 | Supply-saturated |
| 12:00-13:00 | 12:00-12:30 | 16 | 41.6 | 261.63 | 16.0 | 0.0 | 0.0 | Supply-saturated |
| 12:00-13:00 | 12:30-13:00 | 16 | 41.3 | 302.93 | 16.0 | 0.0 | 0.0 | Supply-saturated |
| 13:00-14:00 | 13:00-13:30 | 16 | 39.7 | 342.63 | 16.0 | 0.0 | 0.0 | Supply-saturated |
| 13:00-14:00 | 13:30-14:00 | 16 | 39.57 | 382.2 | 16.0 | 0.0 | 0.0 | Supply-saturated |
| 14:00-15:00 | 14:00-14:30 | 28 | 40.4 | 422.6 | 28.0 | 0.0 | 0.0 | Supply-saturated |
| 14:00-15:00 | 14:30-15:00 | 28 | 37.67 | 460.27 | 28.0 | 0.0 | 0.0 | Supply-saturated |
| 15:00-16:00 | 15:00-15:30 | 12 | 39.73 | 500.0 | 12.0 | 0.0 | 0.0 | Supply-saturated |
| 15:00-16:00 | 15:30-16:00 | 12 | 0.0 | 500.0 | 12.0 | 0.0 | 0.0 | Supply-saturated |
| 16:00-17:00 | 16:00-16:30 | 12 | 0.0 | 500.0 | 12.0 | 0.0 | 0.0 | Supply-saturated |
| 16:00-17:00 | 16:30-17:00 | 12 | 0.0 | 500.0 | 12.0 | 0.0 | 0.0 | Supply-saturated |

## 10. Perishable Orders Ready vs. Served by Hour (`TEST_SEEDS = 42..71`)
| hour_window | perishable_ready_mean | slot_lsa_served_mean | slot_lsa_saved_pct | priority_greedy_served_mean | priority_greedy_saved_pct | edf_basic_served_mean | edf_basic_saved_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 09:00-10:00 | 14.1 | 14.1 | 100.0 | 14.1 | 100.0 | 14.1 | 100.0 |
| 10:00-11:00 | 14.77 | 14.77 | 100.0 | 14.77 | 100.0 | 14.77 | 100.0 |
| 11:00-12:00 | 15.0 | 15.0 | 100.0 | 15.0 | 100.0 | 15.0 | 100.0 |
| 12:00-13:00 | 14.33 | 14.3 | 99.77 | 14.33 | 100.0 | 14.33 | 100.0 |
| 13:00-14:00 | 14.27 | 14.2 | 99.53 | 14.27 | 100.0 | 12.67 | 88.79 |
| 14:00-15:00 | 13.4 | 13.17 | 98.26 | 13.4 | 100.0 | 8.07 | 60.2 |
| 15:00-16:00 | 3.13 | 3.07 | 97.87 | 3.13 | 100.0 | 0.53 | 17.02 |
| 16:00-17:00 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 11. Synthetic Scalability (Jittered Replication, Tuned Weights)
| n_orders | n_volunteers | feasible_edges | served_orders | solve_time_ms | synthetic_replicated | simulated |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 50 | 82204 | 329 | 34.28 | False | True |
| 1000 | 100 | 328852 | 656 | 180.55 | True | True |
| 2000 | 200 | 1320848 | 1317 | 1061.69 | True | True |
| 5000 | 500 | 8289640 | 3281 | 14421.42 | True | True |

## 12. Observed Runtime Breakdown
| Stage | Duration_ms |
| --- | --- |
| Cleaning pipeline (500 orders, 50 volunteers) | 16.91 |
| Urgency tuning (9 candidates x 30 TUNING_SEEDS) | 10153.27 |
| Exact slot_lsa solve (N=500, V=50) | 34.44 |
| Order explanation (3 counterfactual re-solves) | 53.26 |
| Full 30-seed test evaluation suite | 72444.87 |
| Tableau CSV export (8 CSVs) | 57.36 |
| Scalability N=5000 (synthetic) | 14421.42 |

---

## 13. Figures

- `figures/fig1_baseline_comparison.png` (`.svg`): 30-test-seed mean and 95% CI bars for perishables saved (%) and volunteer route distance (km) across all methods and `lexi_reference`.
- `figures/fig2_pareto_tradeoff.png` (`.svg`): 30-test-seed Pareto trade-off between mean volunteer distance (km) and spoiled perishable count with 95% x/y CIs per method plus the `slot_lsa` urgency sweep curve and highlighted tuned point (`w_u=0.45`).
- `figures/fig3_supply_sensitivity.png` (`.svg`): 30-test-seed perishables saved (%) across slot durations (`15m–60m`) at fixed tuned weights.
- `figures/fig4_paired_differences.png` (`.svg`): Per-seed differences (`slot_lsa` tuned minus `priority_greedy`) across `TEST_SEEDS` (`42..71`).
- `figures/fig5_dispatch_timeline.png` (`.svg`): Tuned `slot_lsa` volunteer shift-by-slot schedule on seed `42`.
- `figures/fig6_scalability.png` (`.svg`): Log-log runtime scaling across synthetic order counts `N` in `{500, 1000, 2000, 5000}`.
- `figures/fig7_pct_upper_bound.png` (`.svg`): 30-test-seed perishables saved expressed as percentage of `perishable_upper_bound` with 95% CI bars.
- `figures/fig8_map_screenshot.png`: Dashboard map view.
- `figures/fig9_explain_panel_screenshot.png`: Counterfactual order explanation panel.

---

## Appendix: Paired Wilcoxon Signed-Rank Tests (`TEST_SEEDS = 42..71`)
*Statistical scope note: The 30 test seeds are Monte Carlo simulation replicates over the same 500 Pittsburgh FoodGo orders and 50 volunteers. Small p-values reflect simulation replication count for the fixed instance rather than real-world out-of-sample generalisation.*

| comparison | kpi | mean_diff | ci_low | ci_high | ci_half_width | wilcoxon_statistic | p_value | rank_biserial_r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| slot_lsa - priority_greedy | perishable_spoiled_count | 0.4 | 0.1679 | 0.6321 | 0.2321 | 0.0 | 0.001953125 | 1.0 |
| slot_lsa - priority_greedy | mean_volunteer_km | 4.8978 | 4.6336 | 5.1619 | 0.2641 | 0.0 | 1.862645e-09 | 1.0 |
| slot_lsa - priority_greedy | perishable_served_pct | -0.4487 | -0.7092 | -0.1881 | 0.2606 | 0.0 | 0.001953125 | -1.0 |
| slot_lsa - priority_greedy | mean_freshness_at_pickup | -0.0016 | -0.0022 | -0.001 | 0.0006 | 4.0 | 1.66893e-06 | -0.971 |
| slot_lsa - edf_basic | perishable_spoiled_count | -9.1333 | -10.1559 | -8.1108 | 1.0225 | 0.0 | 1.862645e-09 | -1.0 |
| slot_lsa - edf_basic | mean_volunteer_km | -27.6488 | -28.5123 | -26.7853 | 0.8635 | 0.0 | 1.862645e-09 | -1.0 |
| slot_lsa - edf_basic | perishable_served_pct | 10.264 | 9.1157 | 11.4123 | 1.1483 | 0.0 | 1.862645e-09 | 1.0 |
| slot_lsa - edf_basic | mean_freshness_at_pickup | 0.0009 | -0.0003 | 0.0021 | 0.0012 | 164.5 | 0.1705984 | 0.2925 |
| slot_lsa - slot_lsa_untuned | perishable_spoiled_count | -17.5667 | -18.4529 | -16.6804 | 0.8863 | 0.0 | 1.862645e-09 | -1.0 |
| slot_lsa - slot_lsa_untuned | mean_volunteer_km | 2.3077 | 2.0881 | 2.5272 | 0.2195 | 0.0 | 1.862645e-09 | 1.0 |
| slot_lsa - slot_lsa_untuned | perishable_served_pct | 19.738 | 18.7421 | 20.7339 | 0.9959 | 0.0 | 1.862645e-09 | 1.0 |
| slot_lsa - slot_lsa_untuned | mean_freshness_at_pickup | -0.0071 | -0.0085 | -0.0057 | 0.0014 | 0.0 | 1.862645e-09 | -1.0 |
| slot_lsa - rounds_hungarian | perishable_spoiled_count | -1.0333 | -1.4549 | -0.6117 | 0.4216 | 0.0 | 3.814697e-06 | -1.0 |
| slot_lsa - rounds_hungarian | mean_volunteer_km | -3.5919 | -3.8956 | -3.2882 | 0.3037 | 0.0 | 1.862645e-09 | -1.0 |
| slot_lsa - rounds_hungarian | perishable_served_pct | 1.1613 | 0.6874 | 1.6353 | 0.474 | 0.0 | 3.814697e-06 | 1.0 |
| slot_lsa - rounds_hungarian | mean_freshness_at_pickup | -0.0013 | -0.0021 | -0.0006 | 0.0007 | 27.5 | 0.0001754761 | -0.8167 |

---

## Reproduction Commands

```bash
make setup
make results
```

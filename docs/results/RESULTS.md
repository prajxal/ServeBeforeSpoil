# ServeBeforeSpoil Reproducible Results

- **Git commit:** `7a41ab9`
- **Default Scenario ID:** `dbd8c181607a` (`mode="simulated"`, `seed=42`, `slot_minutes=30`, `use_end_location=True`)
- **Multi-seed Evaluation:** `30` simulated scenario seeds (`42..71`)
- **Provenance:** Every deterministic scalar cited here is stored in `docs/results/numbers.json` with experiment name, seeds, `scenario_id`, and `git_commit`.

---

## 1. Dataset Description
| Entity | Value | Details | Provenance |
| --- | --- | --- | --- |
| Orders (Total) | 500 | 0 dropped during cleaning; Pittsburgh FoodGo CSV | Real |
| Orders (Perishable) | 89 (17.8%) | Raw window 09:00-17:00 for all rows | Real |
| Orders (Non-Perishable) | 411 (82.2%) | Raw window 09:00-17:00 for all rows | Real |
| Order Quantity | mean 2.07 (min 1, max 3) | Total 1036 units | Real |
| Volunteers (Total) | 50 | 3 shift patterns: 08-12, 11-15, 14-18 | Real |
| Volunteer Capacity | mean 3.84 (min 3, max 5) | Total single-trip capacity 192 | Real |
| Available 30m Volunteer-Slots | 332 | Across 16 slots (09:00-17:00) | Real shifts / Scenario grid |

## 2. Simulated Scenario Parameters
| Parameter | Value | Provenance |
| --- | --- | --- |
| mode | simulated | Simulated |
| default_seed | 42 | Simulated |
| evaluation_seeds | 42..71 (30 seeds) | Simulated |
| day_window | 09:00-17:00 | Real / Config |
| slot_minutes | 30 (16 slots) | Config |
| ready_window | 09:00-15:00 (15m step) | Simulated |
| shelf_life_choices_min | 90, 120, 180, 240 | Simulated |
| shelf_life_probs | 0.25, 0.35, 0.25, 0.15 | Simulated |
| use_end_location | True | Config |
| weights | distance=0.35, freshness=0.25, capacity=0.20, urgency=0.20 | Config |

## 3. Baseline Comparison (30 Simulated Seeds, Mean +/- 95% Student's t CI)
| Method | Served % | Perish Saved % | Spoiled | Freshness | Wait P (m) | Wait NP (m) | Vol km | Slot Util | Load Gini |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fifo | 65.80 +/- 0.22 | 51.91 +/- 1.18 | 42.80 +/- 1.05 | 0.846 +/- 0.010 | 22.0 +/- 1.7 | 32.7 +/- 1.2 | 100.49 +/- 0.73 | 0.991 +/- 0.003 | 0.0743 +/- 0.0031 |
| nearest_greedy | 65.80 +/- 0.22 | 52.88 +/- 1.80 | 41.93 +/- 1.60 | 0.835 +/- 0.009 | 24.2 +/- 1.6 | 49.3 +/- 1.7 | 62.53 +/- 0.63 | 0.991 +/- 0.003 | 0.0743 +/- 0.0031 |
| edf | 65.80 +/- 0.22 | 89.29 +/- 1.18 | 9.53 +/- 1.05 | 0.942 +/- 0.003 | 7.3 +/- 0.4 | 104.1 +/- 2.9 | 100.40 +/- 0.86 | 0.991 +/- 0.003 | 0.0743 +/- 0.0031 |
| random | 65.80 +/- 0.22 | 54.98 +/- 1.84 | 40.07 +/- 1.64 | 0.753 +/- 0.012 | 36.1 +/- 2.1 | 62.5 +/- 1.8 | 156.54 +/- 0.94 | 0.991 +/- 0.003 | 0.0743 +/- 0.0031 |
| rounds_hungarian | 65.80 +/- 0.22 | 67.68 +/- 1.24 | 28.77 +/- 1.11 | 0.952 +/- 0.003 | 6.2 +/- 0.3 | 41.7 +/- 1.5 | 74.17 +/- 0.56 | 0.991 +/- 0.003 | 0.0743 +/- 0.0031 |
| slot_lsa | 65.80 +/- 0.22 | 79.81 +/- 0.99 | 17.97 +/- 0.89 | 0.950 +/- 0.003 | 6.4 +/- 0.3 | 48.2 +/- 1.9 | 70.45 +/- 0.51 | 0.991 +/- 0.003 | 0.0743 +/- 0.0031 |

## 4. Paired Comparison: `slot_lsa` vs. `edf` (30 Seeds, Wilcoxon Signed-Rank)
| kpi | mean_diff_lsa_minus_edf | ci_low | ci_high | ci_half_width | wilcoxon_statistic | p_value | rank_biserial_r | cohen_dz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| perishable_served_pct | -9.474 | -10.8963 | -8.0517 | 1.4223 | 0.0 | 1.862645e-09 | -1.0 | -2.4873 |
| perishable_spoiled_count | 8.4333 | 7.1673 | 9.6994 | 1.266 | 0.0 | 1.862645e-09 | 1.0 | 2.4874 |
| mean_volunteer_km | -29.9564 | -30.793 | -29.1199 | 0.8365 | 0.0 | 1.862645e-09 | -1.0 | -13.3715 |
| mean_freshness_at_pickup | 0.008 | 0.0065 | 0.0096 | 0.0016 | 2.0 | 5.587935e-09 | 0.9914 | 1.9217 |
| mean_wait_min_perishable | -0.911 | -1.1703 | -0.6517 | 0.2593 | 12.0 | 1.303852e-07 | -0.9484 | -1.3119 |

## 5. Weight Ablation (Seed 42, Simulated)
| Variant | Weights (D/F/C/U) | Served % | Perish Saved % | Spoiled | Freshness | Vol km | Delta Spoiled | Delta Vol km |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_default | 0.35/0.25/0.20/0.20 | 65.80 | 79.78 | 18 | 0.9495 | 71.28 | +0 | +0.00 |
| no_distance | 0.00/0.38/0.31/0.31 | 65.80 | 82.02 | 16 | 0.9533 | 155.94 | -2 | +84.66 |
| no_freshness | 0.47/0.00/0.27/0.27 | 65.80 | 89.89 | 9 | 0.8026 | 71.36 | -9 | +0.08 |
| no_capacity | 0.44/0.31/0.00/0.25 | 65.80 | 86.52 | 12 | 0.9483 | 62.64 | -6 | -8.63 |
| no_urgency | 0.44/0.31/0.25/0.00 | 65.80 | 53.93 | 41 | 0.9529 | 69.92 | +23 | -1.36 |

## 6. Supply Sensitivity (Slot Duration 15m–60m, Seed 42, Simulated)
| Slot (m) | Avail Slots | Method | Served % | Perish Saved % | Spoiled | Vol km | Slot Util |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 664 | fifo | 99.80 | 98.88 | 1.0 | 141.40 | 0.7515 |
| 15 | 664 | nearest_greedy | 100.00 | 100.00 | 0.0 | 128.18 | 0.7530 |
| 15 | 664 | edf | 100.00 | 100.00 | 0.0 | 142.95 | 0.7530 |
| 15 | 664 | random | 99.98 | 99.89 | 0.1 | 237.81 | 0.7529 |
| 15 | 664 | rounds_hungarian | 100.00 | 100.00 | 0.0 | 126.54 | 0.7530 |
| 15 | 664 | slot_lsa | 100.00 | 100.00 | 0.0 | 109.23 | 0.7530 |
| 20 | 498 | fifo | 93.80 | 86.52 | 12.0 | 142.03 | 0.9418 |
| 20 | 498 | nearest_greedy | 94.00 | 88.76 | 10.0 | 111.22 | 0.9438 |
| 20 | 498 | edf | 94.00 | 95.51 | 4.0 | 140.80 | 0.9438 |
| 20 | 498 | random | 93.95 | 86.97 | 11.6 | 224.87 | 0.9433 |
| 20 | 498 | rounds_hungarian | 94.00 | 84.27 | 14.0 | 116.52 | 0.9438 |
| 20 | 498 | slot_lsa | 94.00 | 100.00 | 0.0 | 107.67 | 0.9438 |
| 30 | 332 | fifo | 65.80 | 51.69 | 43.0 | 101.37 | 0.9910 |
| 30 | 332 | nearest_greedy | 65.80 | 52.81 | 42.0 | 64.26 | 0.9910 |
| 30 | 332 | edf | 65.80 | 91.01 | 8.0 | 98.59 | 0.9910 |
| 30 | 332 | random | 65.80 | 56.18 | 39.0 | 157.37 | 0.9910 |
| 30 | 332 | rounds_hungarian | 65.80 | 69.66 | 27.0 | 75.84 | 0.9910 |
| 30 | 332 | slot_lsa | 65.80 | 79.78 | 18.0 | 71.28 | 0.9910 |
| 45 | 204 | fifo | 40.20 | 24.72 | 67.0 | 61.37 | 0.9853 |
| 45 | 204 | nearest_greedy | 40.20 | 32.58 | 60.0 | 35.03 | 0.9853 |
| 45 | 204 | edf | 40.20 | 91.01 | 8.0 | 59.05 | 0.9853 |
| 45 | 204 | random | 40.20 | 29.66 | 62.6 | 96.06 | 0.9853 |
| 45 | 204 | rounds_hungarian | 40.20 | 44.94 | 49.0 | 44.77 | 0.9853 |
| 45 | 204 | slot_lsa | 40.20 | 50.56 | 44.0 | 42.77 | 0.9853 |
| 60 | 166 | fifo | 32.60 | 13.48 | 77.0 | 49.52 | 0.9819 |
| 60 | 166 | nearest_greedy | 32.60 | 22.47 | 69.0 | 27.45 | 0.9819 |
| 60 | 166 | edf | 32.60 | 84.27 | 14.0 | 50.72 | 0.9819 |
| 60 | 166 | random | 32.60 | 21.57 | 69.8 | 77.12 | 0.9819 |
| 60 | 166 | rounds_hungarian | 32.60 | 38.20 | 55.0 | 34.85 | 0.9819 |
| 60 | 166 | slot_lsa | 32.60 | 42.70 | 51.0 | 34.02 | 0.9819 |

## 7. Shelf-Life Sensitivity (x0.5, x1.0, x1.5 across 30 Simulated Seeds)
| Multiplier | Shelf Lives (m) | Method | Perish Saved % | Spoiled | Vol km | Freshness |
| --- | --- | --- | --- | --- | --- | --- |
| x0.5 | [45, 60, 90, 120] | slot_lsa | 84.61 +/- 1.21 | 13.70 +/- 1.07 | 71.08 +/- 0.50 | 0.908 +/- 0.005 |
| x0.5 | [45, 60, 90, 120] | edf | 99.33 +/- 0.30 | 0.60 +/- 0.27 | 100.62 +/- 0.79 | 0.890 +/- 0.006 |
| x1.0 | [90, 120, 180, 240] | slot_lsa | 79.81 +/- 0.99 | 17.97 +/- 0.89 | 70.45 +/- 0.51 | 0.950 +/- 0.003 |
| x1.0 | [90, 120, 180, 240] | edf | 89.29 +/- 1.18 | 9.53 +/- 1.05 | 100.40 +/- 0.86 | 0.942 +/- 0.003 |
| x1.5 | [135, 180, 270, 360] | slot_lsa | 75.58 +/- 0.95 | 21.73 +/- 0.84 | 70.09 +/- 0.52 | 0.963 +/- 0.002 |
| x1.5 | [135, 180, 270, 360] | edf | 78.24 +/- 1.79 | 19.37 +/- 1.59 | 100.32 +/- 0.91 | 0.913 +/- 0.008 |

## 8. Perishable Orders Ready vs. Served by Hour (Seed 42, Simulated)
| hour_window | perishable_ready_count | slot_lsa_served | slot_lsa_saved_pct | edf_served | edf_saved_pct |
| --- | --- | --- | --- | --- | --- |
| 09:00-10:00 | 17 | 14 | 82.35 | 17 | 100.0 |
| 10:00-11:00 | 16 | 15 | 93.75 | 16 | 100.0 |
| 11:00-12:00 | 16 | 12 | 75.0 | 16 | 100.0 |
| 12:00-13:00 | 12 | 11 | 91.67 | 12 | 100.0 |
| 13:00-14:00 | 13 | 10 | 76.92 | 10 | 76.92 |
| 14:00-15:00 | 12 | 8 | 66.67 | 10 | 83.33 |
| 15:00-16:00 | 3 | 1 | 33.33 | 0 | 0.0 |
| 16:00-17:00 | 0 | 0 | 0.0 | 0 | 0.0 |

## 9. Volunteer Load Balance (Gini Coefficient)
| Method | 30-Seed Gini (mean +/- CI) | Seed 42 Min Orders | Seed 42 Median Orders | Seed 42 Max Orders |
| --- | --- | --- | --- | --- |
| fifo | 0.0743 +/- 0.0031 | 5 | 6.0 | 8 |
| nearest_greedy | 0.0743 +/- 0.0031 | 5 | 6.0 | 8 |
| edf | 0.0743 +/- 0.0031 | 5 | 6.0 | 8 |
| random | 0.0743 +/- 0.0031 | 5 | 6.0 | 8 |
| rounds_hungarian | 0.0743 +/- 0.0031 | 5 | 6.0 | 8 |
| slot_lsa | 0.0743 +/- 0.0031 | 5 | 6.0 | 8 |

## 10. Synthetic Scalability (Jittered Replication, Seed 42)
| n_orders | n_volunteers | feasible_edges | served_orders | solve_time_ms | synthetic_replicated | simulated |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 50 | 82204 | 329 | 35.9 | False | True |
| 1000 | 100 | 328852 | 656 | 182.17 | True | True |
| 2000 | 200 | 1320848 | 1317 | 1183.31 | True | True |
| 5000 | 500 | 8289640 | 3281 | 14967.35 | True | True |

## 11. Observed Runtime Breakdown
| Stage | Duration_ms |
| --- | --- |
| Cleaning pipeline (500 orders, 50 volunteers) | 16.69 |
| Exact slot_lsa solve (default N=500, V=50) | 36.16 |
| Order explanation (3 counterfactual re-solves) | 51.42 |
| Core evaluation suite (30-seed + sweep + supply + ablation) | 6245.09 |
| Tableau CSV export (8 CSVs) | 65.5 |
| Scalability N=5000 (synthetic) | 14967.35 |

---

## 12. Figures

- `figures/fig1_baseline_comparison.png` (`.svg`): Mean and 95% CI bars for perishables saved (%) and volunteer route km across all six policies over 30 simulated seeds.
- `figures/fig2_urgency_tradeoff.png` (`.svg`): Spoiled perishable count versus mean volunteer km as urgency weight increases from 0.0 to 1.0 on seed 42.
- `figures/fig3_supply_sensitivity.png` (`.svg`): Perishables saved (%) across slot durations of 15, 20, 30, 45, and 60 minutes for all six policies.
- `figures/fig4_paired_differences.png` (`.svg`): Per-seed differences (`slot_lsa - edf`) across seeds 42–71 for perishables saved (pp) and mean volunteer km.
- `figures/fig5_dispatch_timeline.png` (`.svg`): Volunteer shift-by-slot schedule for `slot_lsa` on seed 42 showing perishable, standard, idle, and outside-shift cells.
- `figures/fig6_scalability.png` (`.svg`): Log-log runtime scaling of `solve_slot_assignment` across synthetic order counts `N` in `{500, 1000, 2000, 5000}`.
- `figures/fig7_map_screenshot.png`: Dashboard map view showing 50 volunteer starts, served perishable/standard orders, unassigned markers, and selected route line.
- `figures/fig8_explain_panel_screenshot.png`: Counterfactual order explanation panel showing summary, weighted component stacked bars, and opportunity cost table.

---

## Reproduction Commands

```bash
make setup
make results
```

| Parameter | Value | Provenance |
| --- | --- | --- |
| mode | simulated | Simulated |
| test_seeds | 42..71 (30 held-out seeds) | Simulated |
| tuning_seeds | 100..129 (30 disjoint seeds) | Simulated |
| day_window | 09:00-17:00 (30m slots) | Real / Config |
| ready_window | 09:00-15:00 (15m step) | Simulated |
| shelf_life_choices_min | 90, 120, 180, 240 (probs 0.25, 0.35, 0.25, 0.15) | Simulated |
| use_end_location | True | Config |
| strict_default_weights | D=0.90, F=0.10, C=0.0, U=0.0 (penalty=N+1) | Selected on TUNING_SEEDS (>=0.95 greedy freshness) |
| strict_shortest_weights | D=1.0, F=0.0, C=0.0, U=0.0 (penalty=N+1) | Declared (zero tuning) |
| strict_balanced_weights | D=0.4375, F=0.3125, C=0.25, U=0.0 (penalty=N+1) | Declared (zero tuning) |
| soft_tuned_weights | D=0.2406, F=0.1719, C=0.1375, U=0.45 (penalty=0) | Retained Step 7 tuning |
| untuned_weights | D=0.35, F=0.25, C=0.20, U=0.20 (penalty=0) | Config (slot_lsa_untuned) |

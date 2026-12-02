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

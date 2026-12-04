# Task 9 Evaluation & Results Freeze

- **Status:** Frozen (branch `step-9-freshness-default-freeze`, not tagged or pushed)
- **Frozen Results Snapshot Commit:** `d19d2a65282101eebb9c7ea1e84cfe7686e04fc0` (`d19d2a6`)
- **Clean Generation Source Commit:** `4f24650`
- **SHA-256 (`docs/results/numbers.json`):** `1507c5b3098d7a4065a5ba8d3c3a1497086d1dea63d0599439cb84b2b826ee05`

---

## Frozen Design Constants

- **Scenario configuration (`ScenarioConfig` defaults, `scenario_id = dbd8c181607a`):**
  - `mode = "simulated"`, `seed = 42`
  - `day_start = 09:00:00`, `day_end = 17:00:00`, `slot_minutes = 30`, `use_end_location = True`
  - `ready_window = (09:00:00, 15:00:00)` at 15-minute increments
  - `shelf_life_choices = (90, 120, 180, 240)` min with probabilities `(0.25, 0.35, 0.25, 0.15)` (perishables only)
- **Disjoint Seed Split:**
  - `TUNING_SEEDS = 100..129` (`30` seeds; freshness weight & retained soft urgency weight selection)
  - `TEST_SEEDS = 42..71` (`30` held-out seeds; all reported evaluation benchmarks)
- **Default Objective & Named Strict Presets:**
  - **`slot_lsa_strict` ("Fresh & short (default)")**: `priority_mode = "strict"` (`perishable_skip_penalty = N_orders + 1`), weights `distance=0.90, freshness=0.10, capacity=0.0, urgency=0.0` (selected on `TUNING_SEEDS` as smallest `w_freshness in {0, .05, .10, .15, .20, .25, .30}` with mean perishable freshness `>= 0.95 * mean_freshness(priority_greedy)`).
  - **`slot_lsa_strict_shortest` ("Shortest routes")**: `priority_mode = "strict"`, weights `distance=1.0, freshness=0.0, capacity=0.0, urgency=0.0` (zero tuning).
  - **`slot_lsa_strict_balanced` ("Balanced criteria")**: `priority_mode = "strict"`, weights `distance=0.4375, freshness=0.3125, capacity=0.25, urgency=0.0`.
  - **Explicit per-method configs (`METHOD_CONFIGS`)**: All `14` benchmark methods and reference bounds declare explicit weights and priority handling (`docs/results/tables/method_configs.md`), including both distance-only `rounds_hungarian` and tuned-soft `rounds_hungarian_soft`.

---

## Determinism & Verification Record

- **Reproducibility check (`--out /tmp/sbs9-verify` cleanly on `d19d2a6`):**
  - `docs/results/numbers.json`: `1,096` scalar entries verified (`0` value diffs, `0` non-commit provenance diffs).
  - `docs/results/tables/*.csv`: `15 / 15` non-timing tables byte-identical (`runtime.csv` and `scalability.csv` differ only in measured wall-clock durations).
  - `docs/tableau/data/*.csv`: `8 / 8` Tableau CSV exports byte-identical.
- **Test & build suites:**
  - Backend: `78 passed` (`cd backend && .venv/bin/pytest`)
  - Frontend: `5 test files, 10 tests passed` + production Vite build (`cd frontend && npm test -- --run && npm run build`)

---

## Exact Reproduction Commands

```bash
# 1. Clean data, verify vendored CSV SHA-256 checksums, and build backend/data/clean/evaluation.json
cd backend
.venv/bin/python data/raw/fetch_data.py --verify-only
.venv/bin/python -m app.engine.cleaning
.venv/bin/python -m app.engine.evaluation --out data/clean/evaluation.json

# 2. Regenerate all 1,096 scalars, 17 tables (CSV/MD/TeX), 11 figures (PNG/SVG), 8 Tableau CSVs, and RESULTS.md
.venv/bin/python ../docs/results/generate_results.py

# 3. Verify tests & frontend production bundle
.venv/bin/pytest
cd ../frontend && npm test -- --run && npm run build
```

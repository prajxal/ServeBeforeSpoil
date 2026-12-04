# ServeBeforeSpoil

ServeBeforeSpoil is an exact, time-aware perishable food rescue dispatch and evaluation platform built on the Pittsburgh **FoodGo Test Dataset** (`500` orders, `50` volunteer couriers). It solves exact global `(volunteer, slot) -> order` assignments via `scipy.optimize.linear_sum_assignment`, defaults to **strict lexicographic perishable priority** (`perishable_skip_penalty = N_orders + 1`) with freshness-aware secondary weights (`distance=0.90, freshness=0.10, capacity=0.0, urgency=0.0`), quantifies exact counterfactual opportunity costs for every match, and benchmarks against slot-feasible heuristics plus distance-floor and feasibility upper-bound references.

---

## Screenshots

| Dispatch Map, Strict KPIs & Counterfactual Panel | Shift Timeline & 30-Test-Seed Evaluation Suite |
| --- | --- |
| ![Dispatch Dashboard](docs/screenshots/dashboard_overview.png) | ![Evaluation and Timeline](docs/screenshots/evaluation_and_timeline.png) |

---

## Architecture & Pipeline

```mermaid
flowchart LR
    Raw["Raw FoodGo CSVs<br/>(500 orders, 50 volunteers)"] --> Clean["app.engine.cleaning<br/>Parquet + Data Quality Report"]
    Clean --> Scen["app.engine.scenario<br/>Simulated / As-Is Windows & Slot Grid"]
    Scen --> Solver["app.engine.assignment<br/>Exact Slot LSA (Strict or Balanced Mode)"]
    Scen --> Eval["app.engine.evaluation<br/>30-Seed Benchmarks, Bounds & Sensitivity"]
    Solver --> Explain["app.engine.explain<br/>Blockers, Penalized Counterfactuals, Contributions"]
    Solver --> Export["app.engine.export<br/>Tidy Tableau CSVs"]
    Clean --> API["FastAPI Backend<br/>32-Run LRU + Explain Cache"]
    Eval --> API
    Explain --> API
    API --> UI["React 19 + TypeScript + Vite<br/>Leaflet Map, Timeline, Recharts"]
```

---

## Data & Simulation Disclosure

- **Real dataset**: `backend/data/raw/foodgo-orders.csv` (`500` orders: `89` perishable, `411` non-perishable) and `backend/data/raw/foodgo-volunteers.csv` (`50` volunteers) are vendored unmodified from Zenodo DOI `10.5281/zenodo.3801643` and verified via SHA-256 in `backend/data/raw/CHECKSUMS.txt`.
- **Simulated scenario layer**: Every order in the raw FoodGo CSVs has an identical `09:00–17:00` window. In default `"simulated"` mode (seed `42`), `app.engine.scenario` deterministically synthesizes `ready_time` (`09:00–15:00`, 15-minute steps) and perishable `shelf_life_min` (`90, 120, 180, 240` min with probabilities `0.25, 0.35, 0.25, 0.15`), clipping `spoil_deadline` to `17:00`. All simulated fields are explicitly flagged `"simulated": true` in Parquet/CSV exports, API payloads, and UI badges. Switch to `"mode": "dataset_as_is"` on `POST /assignments` to disable synthetic windows.

---

## Quick Start

### Option 1: Docker Compose (Recommended)
```bash
docker compose up --build
# or: make up
```
- Dashboard UI: `http://localhost:3000`
- FastAPI Swagger Docs: `http://localhost:8000/docs`

### Option 2: Native Local Development
```bash
make setup    # creates backend/.venv with requirements-dev.txt + npm ci in frontend/
make data     # verifies CSV checksums, builds clean Parquet + evaluation.json
make dev-backend   # http://127.0.0.1:8000
make dev-frontend  # http://127.0.0.1:5173
```

---

## API Overview

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | `GET` | Service liveness check |
| `/orders` | `GET` | Paginated orders with `ready_time`, `spoil_deadline`, `shelf_life_min`, `simulated` |
| `/volunteers` | `GET` | Paginated volunteer capacities, coordinates, and shift intervals |
| `/assignments` | `POST` | Run exact slot assignment (`{priority_mode?, weights?, scenario?}`), cached in a 32-run LRU by `run_id` |
| `/assignments/{order_id}/explain` | `GET` | Three-layer `OrderExplanation` (blockers, penalized counterfactual cost, contributions, or `displaced_by`) |
| `/metrics` | `GET` | Single-run KPIs (`mean_capacity_utilisation`, spoilage, distance, etc.) + deltas vs. best baseline (`?run_id=...`) |
| `/evaluation/baselines` | `GET` | Cached 30-test-seed mean and 95% Student's *t* CIs across public policies |
| `/evaluation/sweep` | `GET` | Cached 30-test-seed balanced-mode urgency sweep + strict-mode reference |
| `/evaluation/supply` | `GET` | Cached 30-test-seed slot-duration sensitivity (`15, 20, 30, 45, 60` min) |
| `/evaluation/ablation` | `GET` | Cached 30-test-seed balanced-mode scoring weight ablation |
| `/evaluation/live` | `GET` | Live single-scenario comparison across all 8 interactive policies for a `run_id` |

---

## Method Summary

1. **Feasibility**: A `(volunteer v, slot s, order o)` edge is feasible iff `v` covers the entire `[slot_start, slot_end]`, `slot_start >= o.ready_time`, `slot_end <= o.spoil_deadline`, and `o.quantity <= v.capacity`.
2. **Two Objective Modes**:
   - **`"strict"` (product default)**: Perishable dummy skip rows carry penalty `N_orders + 1` so maximizing the global objective strictly minimizes spoiled perishables before optimizing secondary route criteria. Three named UI presets are provided: **`"Fresh & short (default)"`** (`0.90 distance / 0.10 freshness`, selected on disjoint `TUNING_SEEDS = 100..129` as the smallest freshness weight achieving `>= 0.95` of `priority_greedy` mean freshness), **`"Shortest routes"`** (`1.0 / 0.0 / 0.0 / 0.0`, zero-tuning distance reference), and **`"Balanced criteria"`** (`0.4375 / 0.3125 / 0.25 / 0.0`). Because `urgency` is constant per order and priority is enforced by the skip penalty, the Urgency slider is disabled in strict mode.
   - **`"balanced"` (Step 7 soft mode)**: Skip penalty `0`, allowing the active Urgency slider (`0.45` soft default tuned strictly on `TUNING_SEEDS = 100..129`) to trade spoilage off against route criteria.
3. **Exact One-Shot Solver (`slot_lsa`)**: Builds the `(R + N) x N` cost matrix over active `(volunteer, slot)` rows (`cost = 1 - total_score`) plus `N` diagonal dummy skip rows (`1.0` for non-perishable, `1.0 + penalty` for perishable) and solves globally via one `scipy.optimize.linear_sum_assignment` call. Every benchmark method declares explicit weights in `METHOD_CONFIGS` (see `docs/results/tables/method_configs.md`).
4. **Counterfactual Explainability**: Forces an alternative `(v_alt, s_alt)` edge and re-solves the remaining problem under the active objective (including `perishable_skip_penalty` in strict mode) to report exact objective opportunity cost, secondary `delta_total_score`, `delta_perishables_spoiled`, and `delta_mean_km`, prominently surfacing when an alternative `"would spoil k more perishable(s)"`.

---

## Results Summary (`TEST_SEEDS = 42..71`)

Evaluated across `30` held-out test seeds (`slot_minutes=30`, `use_end_location=True`, explicit per-method configs; `TUNING_SEEDS = 100..129` used strictly for parameter selection):

- **`slot_lsa_strict` (default, `0.90/0.10`)** saves **`100.00 +/- 0.00%`** of perishables (**`0.00 +/- 0.00`** spoiled — matching `perishable_upper_bound` on `30/30` seeds) with **`0.905 +/- 0.004`** pickup freshness at **`62.82 +/- 0.47 km/volunteer`** (`31.4 ms` solve time). Compared to `slot_lsa_strict_shortest` (`1.0/0/0/0`: `62.58 +/- 0.48 km/vol`, `0.752` freshness), `+0.10` freshness restores `+0.152` freshness for `+0.24 km/vol`.
- **Against every baseline & variant (`14` methods total)**:
  - **`priority_greedy`** (`0.00` spoiled, `0.944` freshness, `67.86 +/- 0.60 km/vol`): `slot_lsa_strict` ties `30/30` on spoilage while cutting route distance on **`30/30` seeds** (`-5.04 +/- 0.22 km/vol`, `7.42%` reduction).
  - **`rounds_hungarian`** (distance-only myopic per-slot LSA, same weights as `strict_shortest`): spoils **`41.67 +/- 1.42`** perishables (`53.18%` saved, `61.37 km/vol`); `slot_lsa_strict` wins `30/30` on spoilage (`-41.67` spoiled).
  - **`rounds_hungarian_soft`** (`SOFT_TUNED_WEIGHTS` per-slot LSA): spoils **`1.43 +/- 0.45`** perishables (`98.39%` saved, `76.35 km/vol`); `slot_lsa_strict` wins `23/30` on spoilage (7 ties) and `30/30` on distance (`-13.53 km/vol`).
  - **`slot_lsa_soft`** (`0.40` spoiled, `72.76 km/vol`) and **`edf_basic`** (`9.53` spoiled, `100.40 km/vol`): `slot_lsa_strict` wins `10/30` (20 ties) and `30/30` on spoilage respectively while beating both `30/30` on distance.
- **Price of priority**: `slot_lsa_strict_shortest` costs **`+3.10 +/- 0.12 km/vol`** (`+5.19%`) over unprioritized `pure_distance_optimum` (`59.72 +/- 0.51 km/vol`, `35.70` spoiled).
- **Spatial equity caveat**: Because `332` volunteer-slots cannot serve all `500` orders, unserved non-perishables skew farther from volunteer starts (`2.69 km` unserved vs. `1.83 km` served; `Q1` nearest quintile `78.6%` served vs. `Q5` farthest quintile `42.0%` for `slot_lsa_strict`). Full disclosure and `0.95` freshness-rule caveat are documented in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

Full test-seed tables (all `14` methods), freshness & urgency tuning tables, spatial equity quintiles, and 300-dpi figures are auto-generated from the shared evaluation engine in [docs/results/RESULTS.md](docs/results/RESULTS.md) via `make results`.

---

## Limitations

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for modeling, distance, slot-discretization, and simulation assumptions.

---

## Reproducibility

```bash
# Verify vendored raw CSV checksums and build clean Parquet + evaluation.json (TEST_SEEDS 42..71)
cd backend
.venv/bin/python data/raw/fetch_data.py --verify-only
.venv/bin/python -m app.engine.cleaning
.venv/bin/python -m app.engine.evaluation --out data/clean/evaluation.json
.venv/bin/python -m app.engine.export --out ../docs/tableau/data

# Run backend unit/integration tests + frontend build & unit tests
make test
```

---

## Dataset Citation & License

**Citation:**
Rubinstein, Z. B. (2020). *FoodGo Test Dataset* (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.3801643

**License:**
The vendored FoodGo CSVs are redistributed under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license. See [DATA_LICENSE.md](DATA_LICENSE.md) for full attribution details.

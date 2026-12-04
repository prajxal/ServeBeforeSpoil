# ServeBeforeSpoil

ServeBeforeSpoil is an exact, time-aware perishable food rescue dispatch and evaluation platform built on the Pittsburgh **FoodGo Test Dataset** (`500` orders, `50` volunteer couriers). It solves exact global `(volunteer, slot) -> order` assignments via `scipy.optimize.linear_sum_assignment`, defaults to **strict lexicographic perishable priority** (`perishable_skip_penalty = N_orders + 1` with **zero tuned hyperparameters**), quantifies exact counterfactual opportunity costs for every match, and benchmarks against slot-feasible heuristics plus distance-floor and feasibility upper-bound references.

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
| `/evaluation/live` | `GET` | Live single-scenario comparison across all 7 interactive policies for a `run_id` |

---

## Method Summary

1. **Feasibility**: A `(volunteer v, slot s, order o)` edge is feasible iff `v` covers the entire `[slot_start, slot_end]`, `slot_start >= o.ready_time`, `slot_end <= o.spoil_deadline`, and `o.quantity <= v.capacity`.
2. **Two Objective Modes**:
   - **`"strict"` (product default, zero tuned hyperparameters)**: Perishable dummy skip rows carry penalty `N_orders + 1` so maximizing the global objective strictly minimizes spoiled perishables before optimizing secondary route criteria. Declared default weights are `"Shortest routes (default)"` (`distance=1.0, freshness=0.0, capacity=0.0, urgency=0.0`), alongside preset `"Balanced criteria"` (`0.4375 / 0.3125 / 0.25 / 0.0`). Because `urgency` is constant per order and priority is enforced by the skip penalty, the Urgency slider is disabled in strict mode.
   - **`"balanced"` (Step 7 soft mode)**: Skip penalty `0`, allowing the active Urgency slider (`0.45` soft default tuned strictly on separate `TUNING_SEEDS = 100..129`) to trade spoilage off against route criteria.
3. **Exact One-Shot Solver (`slot_lsa`)**: Builds the `(R + N) x N` cost matrix over active `(volunteer, slot)` rows (`cost = 1 - total_score`) plus `N` diagonal dummy skip rows (`1.0` for non-perishable, `1.0 + penalty` for perishable) and solves globally via one `scipy.optimize.linear_sum_assignment` call.
4. **Counterfactual Explainability**: Forces an alternative `(v_alt, s_alt)` edge and re-solves the remaining problem under the active objective (including `perishable_skip_penalty` in strict mode) to report exact objective opportunity cost, secondary `delta_total_score`, `delta_perishables_spoiled`, and `delta_mean_km`, prominently surfacing when an alternative `"would spoil k more perishable(s)"`.

---

## Results Summary (`TEST_SEEDS = 42..71`)

Evaluated across `30` held-out test seeds (`slot_minutes=30`, `use_end_location=True`, fixed modes & weights; `TUNING_SEEDS = 100..129` used exclusively for the retained `slot_lsa_soft` comparison):

- **`slot_lsa_strict` (default, zero tuning)** saves **`100.00 +/- 0.00%`** of perishables (**`0.00 +/- 0.00`** spoiled — achieving `100.00%` of the `perishable_upper_bound` on all `30/30` seeds) at **`62.58 +/- 0.48 km/volunteer`** (`~32.5 ms` solve time).
- **Price of priority & heuristic gap**: Against the unprioritized distance floor `pure_distance_optimum` (`59.72 +/- 0.51 km/vol`, `35.70 +/- 0.94` spoiled perishables), strict perishable priority costs only **`+2.86 +/- 0.11 km/vol`** (`+4.80%`). Against the strongest heuristic `priority_greedy` (`100.00%` saved, `67.86 +/- 0.60 km/vol`), `slot_lsa_strict` ties on spoilage (`30/30` seeds) while reducing distance on **`30/30` seeds** (`-5.28 +/- 0.22 km/vol`, **`7.77%`** heuristic gap).
- **Across all supply (`15m–60m`) and shelf-life (`x0.5–x1.5`) regimes**, `slot_lsa_strict` achieves **`100.00%` of the feasibility upper bound** (`0.00` spoiled for `15–45m`; `5.17 +/- 0.85` at `60m`) and beats `priority_greedy` on volunteer km in every regime (`100.99` vs `127.98`, `102.41` vs `113.57`, `62.58` vs `67.86`, `39.16` vs `43.76`, `33.37` vs `37.42` km/vol).
- **Secondary criteria sensitivity**: Adding `0.1` Freshness weight (`distance=0.9`) raises `mean_freshness_at_pickup` from `0.752` to `0.905` (`+0.152`) for `+0.24 km/vol`, while `0.1` Capacity weight raises `mean_capacity_utilisation` from `0.561` to `0.598` (`+0.037`) for `+0.77 km/vol`, both with `0.00` spoilage.

Full test-seed tables (with `slot_lsa_strict_balanced`, `slot_lsa_soft`, `slot_lsa_untuned`, reference bounds), secondary sensitivity sweeps, and 300-dpi figures are auto-generated from the shared evaluation engine in [docs/results/RESULTS.md](docs/results/RESULTS.md) via `make results`.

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

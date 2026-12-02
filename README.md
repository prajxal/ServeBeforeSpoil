# ServeBeforeSpoil

ServeBeforeSpoil is an exact, time-aware perishable food rescue dispatch and evaluation platform built on the Pittsburgh **FoodGo Test Dataset** (`500` orders, `50` volunteer couriers). It replaces greedy round-by-round matching with a single global `linear_sum_assignment` formulation over discrete `(volunteer, slot)` pairs, quantifies real counterfactual opportunity costs for every match, and benchmarks against five slot-feasible dispatch baselines.

---

## Screenshots

| Dispatch Map, KPIs & Counterfactual Panel | Shift Timeline & Evaluation Suite |
| --- | --- |
| ![Dispatch Dashboard](docs/screenshots/dashboard_overview.png) | ![Evaluation and Timeline](docs/screenshots/evaluation_and_timeline.png) |

---

## Architecture & Pipeline

```mermaid
flowchart LR
    Raw["Raw FoodGo CSVs<br/>(500 orders, 50 volunteers)"] --> Clean["app.engine.cleaning<br/>Parquet + Data Quality Report"]
    Clean --> Scen["app.engine.scenario<br/>Simulated / As-Is Windows & Slot Grid"]
    Scen --> Solver["app.engine.assignment<br/>Exact Slot LSA (linear_sum_assignment)"]
    Scen --> Eval["app.engine.evaluation<br/>30-Seed Baselines, Sweep, Supply, Ablation"]
    Solver --> Explain["app.engine.explain<br/>Blockers, Counterfactuals, Contributions"]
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
| `/assignments` | `POST` | Run exact slot assignment (`{weights?, scenario?}`), cached in a 32-run LRU by `run_id` |
| `/assignments/{order_id}/explain` | `GET` | Three-layer `OrderExplanation` (blockers, counterfactual opportunity cost, contributions, or `displaced_by`) |
| `/metrics` | `GET` | Non-vacuous KPIs + deltas vs. best baseline on the run (`?run_id=...`) |
| `/evaluation/baselines` | `GET` | Cached 30-seed mean and 95% Student's *t* CIs across all 6 policies |
| `/evaluation/sweep` | `GET` | Cached urgency-weight trade-off sweep (`0.0` to `1.0`) |
| `/evaluation/supply` | `GET` | Cached slot-duration sensitivity (`15, 20, 30, 45, 60` min) |
| `/evaluation/ablation` | `GET` | Cached single-component zero-weight ablation results |
| `/evaluation/live` | `GET` | Live single-scenario comparison across all 6 policies for a `run_id` |

---

## Method Summary

1. **Feasibility**: A `(volunteer v, slot s, order o)` edge is feasible iff `v` covers the entire `[slot_start, slot_end]`, `slot_start >= o.ready_time`, `slot_end <= o.spoil_deadline`, and `o.quantity <= v.capacity`.
2. **Scoring (`[0, 1]`, normalized weights)**:
   - `distance_score = 1 - d / d_max` (`d = start->pickup + dropoff->end` when `use_end_location=True`, `d_max` over all `(v, o)` pairs)
   - `freshness_score = 1 - (slot_start - ready) / (deadline - ready)` for perishables (`1.0` for non-perishables)
   - `capacity_score = quantity / capacity`
   - `urgency_score = 1 / (1 + shelf_life_min / 60)` for perishables (`0.0` otherwise)
3. **Exact One-Shot Solver (`slot_lsa`)**: Builds the `(R + N) x N` cost matrix over active `(volunteer, slot)` rows (`cost = 1 - total_score`, infeasible `1e6`) plus `N` diagonal dummy skip rows (`cost = 1.0`) and solves globally via one `scipy.optimize.linear_sum_assignment` call.
4. **Counterfactual Explainability**: Forces an alternative `(v_alt, s_alt)` edge and re-solves the remaining matrix to report exact `delta_total_score`, `delta_perishables_spoiled`, and `delta_mean_km`.

---

## Results Summary

Across **30 simulated scenario seeds** (`42..71`, `slot_minutes=30`, `use_end_location=True`):

- **`slot_lsa` (proposed)** saves **`79.81 +/- 0.99%`** of perishables (`17.97 +/- 0.89` spoiled), achieves **`0.950 +/- 0.003`** mean freshness, and routes volunteers **`70.45 +/- 0.51 km`** (`99.1%` slot utilisation, `65.80%` overall orders served, `~35 ms` solve time).
- **Strong practical baseline (`edf`)** saves **`89.29 +/- 1.18%`** of perishables (`9.53 +/- 1.05` spoiled), outperforming default-weight `slot_lsa` on perishables saved (`p = 1.86e-09`, paired Wilcoxon), at the cost of **`42.5%` longer routes** (`100.40 +/- 0.86 km/volunteer`, `+29.96 km` vs. `slot_lsa`).
- **Urgency trade-off (`seed=42`)**: Increasing `urgency` weight from `0.2` to `0.3` cuts `slot_lsa` spoilage from `18` (`79.78%` saved) to `6` (`93.26%` saved) for `+1.85 km/volunteer` (`71.28 -> 73.13 km`); `urgency >= 0.5` saves `100%` (`0` spoiled) at `74.04 km/volunteer`.
- **Legacy baseline (`rounds_hungarian`)**: `67.68 +/- 1.24%` perishables saved and `74.17 +/- 0.56 km/volunteer` (strictly dominated by `slot_lsa`).

Full tables, 95% CIs, Wilcoxon tests, ablation, supply/shelf-life sensitivity, synthetic scalability, and 300-dpi figures are auto-generated in [docs/results/RESULTS.md](docs/results/RESULTS.md) via `make results`.

---

## Limitations

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for the full list of modeling, distance, slot-discretization, and simulation assumptions.

---

## Reproducibility

```bash
# Verify vendored raw CSV checksums and build clean Parquet + evaluation.json (seeds 42..71)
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

"""Unit and schema tests for evaluation KPIs, baselines, reproducibility, and JSON report."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from app.engine.assignment import SlotAssignmentRecord, SlotAssignmentResult, UnassignedOrderRecord
from app.engine.cleaning import CLEAN_DATA_DIR, compute_urgency_score, load_clean_data
from app.engine.evaluation import (
    ALL_POLICIES,
    BENCHMARK_METHODS,
    EQUITY_METHODS,
    KPI_KEYS,
    METHOD_CONFIGS,
    compute_evaluation_kpis,
    compute_gini,
    compute_non_perishable_nearest_volunteer_km,
    compute_perishable_upper_bound,
    eval_benchmark_method,
    run_baseline_experiment,
    run_baseline_policy,
    run_coverage_equity_analysis,
    run_freshness_tuning,
    run_secondary_criteria_sensitivity_experiment,
    run_urgency_tuning,
    select_freshness_candidate,
    select_tuned_urgency_candidate,
    solve_pure_distance_optimum,
    solve_slot_lsa_strict_balanced,
)
from app.engine.scenario import (
    TEST_SEEDS,
    TUNING_SEEDS,
    ScenarioConfig,
    build_scenario,
    build_slot_grid,
    is_feasible,
)
from app.engine import scoring as scoring_mod
from app.engine.scoring import (
    DEFAULT_WEIGHTS,
    SOFT_TUNED_WEIGHTS,
    STRICT_BALANCED_WEIGHTS,
    STRICT_DEFAULT_WEIGHTS,
    STRICT_SHORTEST_WEIGHTS,
    UNTUNED_WEIGHTS,
)


def _tiny_dataset() -> tuple[pd.DataFrame, pd.DataFrame, ScenarioConfig]:
    cfg = ScenarioConfig(
        mode="dataset_as_is",
        day_start=dt.time(9, 0),
        day_end=dt.time(11, 0),
        slot_minutes=30,
        use_end_location=True,
    )
    vols = pd.DataFrame(
        [
            {
                "volunteer_id": 1,
                "capacity": 4,
                "start_lat": 40.4400,
                "start_lon": -79.9900,
                "end_lat": 40.4400,
                "end_lon": -79.9900,
                "availability": [(dt.time(9, 0), dt.time(10, 0))],  # 2 slots
            },
            {
                "volunteer_id": 2,
                "capacity": 4,
                "start_lat": 40.4500,
                "start_lon": -79.9800,
                "end_lat": 40.4500,
                "end_lon": -79.9800,
                "availability": [(dt.time(9, 0), dt.time(10, 0))],  # 2 slots
            },
        ]
    )
    orders = pd.DataFrame(
        [
            {
                "request_id": 1,
                "quantity": 2,
                "perishable": True,
                "pickup_lat": 40.4400,
                "pickup_lon": -79.9900,
                "pickup_earliest": dt.time(9, 0),
                "pickup_latest": dt.time(10, 0),
                "dropoff_lat": 40.4400,
                "dropoff_lon": -79.9900,
                "dropoff_earliest": dt.time(9, 0),
                "dropoff_latest": dt.time(10, 0),
                "urgency_score": compute_urgency_score(True, dt.time(9, 0), dt.time(10, 0)),
            },
            {
                "request_id": 2,
                "quantity": 2,
                "perishable": True,
                "pickup_lat": 40.4500,
                "pickup_lon": -79.9800,
                "pickup_earliest": dt.time(9, 0),
                "pickup_latest": dt.time(9, 30),
                "dropoff_lat": 40.4500,
                "dropoff_lon": -79.9800,
                "dropoff_earliest": dt.time(9, 0),
                "dropoff_latest": dt.time(9, 30),
                "urgency_score": compute_urgency_score(True, dt.time(9, 0), dt.time(9, 30)),
            },
            {
                "request_id": 3,
                "quantity": 2,
                "perishable": False,
                "pickup_lat": 40.4450,
                "pickup_lon": -79.9850,
                "pickup_earliest": dt.time(9, 0),
                "pickup_latest": dt.time(11, 0),
                "dropoff_lat": 40.4450,
                "dropoff_lon": -79.9850,
                "dropoff_earliest": dt.time(9, 0),
                "dropoff_latest": dt.time(11, 0),
                "urgency_score": 0.0,
            },
        ]
    )
    scen_orders, scen_vols = build_scenario(orders, vols, cfg)
    return scen_orders, scen_vols, cfg


class TestEvaluationKPIs:
    def test_kpi_definitions_on_hand_built_tiny_case(self) -> None:
        scen_orders, scen_vols, cfg = _tiny_dataset()
        # Hand-construct a deterministic result:
        # - Order 1 (perishable) served by Vol 1 at slot 1 (09:30 -> wait 30m, freshness 0.5, km 2.0)
        # - Order 2 (perishable) unserved -> spoiled count = 1
        # - Order 3 (non-perishable) served by Vol 1 at slot 0 (09:00 -> wait 0m, km 4.0)
        # Volunteer 1 serves 2 orders, Volunteer 2 serves 0 orders -> loads [2, 0] -> Gini = 0.5
        # Available slots = 4 (2 per volunteer), used slots = 2 -> slot_utilisation = 0.5
        result = SlotAssignmentResult(
            assignments=[
                SlotAssignmentRecord(
                    volunteer_id=1,
                    request_id=3,
                    slot_start=dt.time(9, 0),
                    slot_end=dt.time(9, 30),
                    slot_index=0,
                    wave=1,
                    total_score=0.7,
                    distance_score=0.8,
                    freshness_score=1.0,
                    capacity_score=0.5,
                    urgency_score=0.0,
                    distance_km=4.0,
                    minutes_to_deadline=120,
                    runner_ups=[],
                ),
                SlotAssignmentRecord(
                    volunteer_id=1,
                    request_id=1,
                    slot_start=dt.time(9, 30),
                    slot_end=dt.time(10, 0),
                    slot_index=1,
                    wave=2,
                    total_score=0.6,
                    distance_score=0.9,
                    freshness_score=0.5,
                    capacity_score=0.5,
                    urgency_score=0.5,
                    distance_km=2.0,
                    minutes_to_deadline=30,
                    runner_ups=[],
                ),
            ],
            unassigned=[UnassignedOrderRecord(request_id=2, reason="outcompeted")],
            weights={"distance": 0.35, "freshness": 0.25, "capacity": 0.20, "urgency": 0.20},
            scenario_config=cfg,
            total_slots=4,
            feasible_edges=6,
            solve_time_ms=1.0,
        )

        kpis = compute_evaluation_kpis(result, scen_orders, scen_vols, cfg=cfg)
        assert kpis.served_pct == pytest.approx(66.67, abs=0.01)
        assert kpis.perishable_served_pct == pytest.approx(50.0)
        assert kpis.perishable_spoiled_count == 1
        assert kpis.mean_freshness_at_pickup == pytest.approx(0.5)
        assert kpis.mean_wait_min_perishable == pytest.approx(30.0)
        assert kpis.mean_wait_min_non_perishable == pytest.approx(0.0)
        assert kpis.total_km == pytest.approx(6.0)
        assert kpis.mean_volunteer_km == pytest.approx(3.0)
        assert kpis.slot_utilisation == pytest.approx(0.5)
        assert kpis.mean_capacity_utilisation == pytest.approx(0.5)
        assert kpis.load_gini == pytest.approx(0.5)
        assert compute_gini([3, 3, 3]) == pytest.approx(0.0)


class TestBaselinesAndEvaluationSchema:
    def test_all_baselines_respect_hard_feasibility_on_foodgo(self) -> None:
        orders_df, vols_df = load_clean_data()
        cfg = ScenarioConfig(mode="simulated", seed=42)
        scen_orders, scen_vols = build_scenario(orders_df, vols_df, cfg)

        vol_map = {int(r.volunteer_id): r for r in scen_vols.itertuples(index=False)}
        order_map = {int(r.request_id): r for r in scen_orders.itertuples(index=False)}
        slots = build_slot_grid(cfg.day_start, cfg.day_end, cfg.slot_minutes)

        for policy in ALL_POLICIES:
            res = run_baseline_policy(policy, scen_vols, scen_orders, cfg=cfg, random_seed=42)
            assert len(res.assignments) + len(res.unassigned) == 500
            seen_orders: set[int] = set()
            seen_vol_slots: set[tuple[int, int]] = set()

            for a in res.assignments:
                assert a.request_id not in seen_orders
                seen_orders.add(a.request_id)
                vs_key = (a.volunteer_id, a.slot_index)
                assert vs_key not in seen_vol_slots
                seen_vol_slots.add(vs_key)
                assert a.slot_start == slots[a.slot_index][0]

                vol = vol_map[a.volunteer_id]
                order = order_map[a.request_id]
                assert is_feasible(
                    vol.availability,
                    int(vol.capacity),
                    (a.slot_start, a.slot_end),
                    order.ready_time,
                    order.spoil_deadline,
                    int(order.quantity),
                )

    def test_random_and_multi_seed_reproducibility(self) -> None:
        orders_df, vols_df = load_clean_data()
        cfg = ScenarioConfig(mode="simulated", seed=42)
        scen_orders, scen_vols = build_scenario(orders_df, vols_df, cfg)

        r1 = run_baseline_policy("random", scen_vols, scen_orders, cfg=cfg, random_seed=777)
        r2 = run_baseline_policy("random", scen_vols, scen_orders, cfg=cfg, random_seed=777)
        assert [(a.volunteer_id, a.request_id, a.slot_index) for a in r1.assignments] == [
            (a.volunteer_id, a.request_id, a.slot_index) for a in r2.assignments
        ]

        exp1 = run_baseline_experiment(orders_df, vols_df, seeds=[42, 43])
        exp2 = run_baseline_experiment(orders_df, vols_df, seeds=[42, 43])
        for exp in (exp1, exp2):
            for method_stats in exp["methods"].values():
                method_stats.pop("solve_time_ms", None)
        assert exp1 == exp2

    def test_cached_evaluation_json_schema(self) -> None:
        eval_path: Path = CLEAN_DATA_DIR / "evaluation.json"
        assert eval_path.exists(), "Run `python -m app.engine.evaluation` to generate evaluation.json"
        data = json.loads(eval_path.read_text(encoding="utf-8"))

        assert data["simulated"] is True
        assert set(data.keys()) >= {
            "method_configs",
            "baselines",
            "sweep",
            "supply",
            "shelf_life",
            "ablation",
            "secondary_sensitivity",
            "coverage_equity",
            "tuning",
            "tuning_freshness",
        }

        # Baselines section: 30 TEST_SEEDS, all 14 methods & references with valid 95% CIs
        baselines = data["baselines"]
        assert baselines["num_seeds"] == 30
        assert baselines["seeds"] == list(TEST_SEEDS)
        assert len(BENCHMARK_METHODS) == 14
        assert set(baselines["methods"].keys()) == set(BENCHMARK_METHODS)
        for method_name, method_stats in baselines["methods"].items():
            if method_name == "perishable_upper_bound":
                assert "perishable_spoiled_count" in method_stats
                continue
            assert set(method_stats.keys()) >= set(KPI_KEYS)
            for stat in method_stats.values():
                assert stat["ci_low"] <= stat["mean"] <= stat["ci_high"]
                assert stat["ci_half_width"] >= 0.0

        # Sweep section: 30 TEST_SEEDS balanced sweep + strict reference
        sweep = data["sweep"]
        assert sweep["num_seeds"] == 30
        assert len(sweep["points"]) == 14
        assert sweep["strict_reference"]["method"] == "slot_lsa_strict"

        # Supply section: {15, 20, 30, 45, 60} across all 12 methods on 30 TEST_SEEDS
        supply_rows = data["supply"]["results"]
        assert data["supply"]["num_seeds"] == 30
        assert [r["slot_minutes"] for r in supply_rows] == [15, 20, 30, 45, 60]
        for row in supply_rows:
            assert set(row["methods"].keys()) == set(BENCHMARK_METHODS)

        # Ablation section: 5 variants (balanced mode)
        ablation_vars = data["ablation"]["variants"]
        assert data["ablation"]["num_seeds"] == 30
        assert [v["variant"] for v in ablation_vars] == [
            "full_default",
            "no_distance",
            "no_freshness",
            "no_capacity",
            "no_urgency",
        ]

        # Secondary criteria sensitivity (freshness & capacity in {0, .1, .2, .3, .4})
        sec = data["secondary_sensitivity"]
        assert sec["num_seeds"] == 30
        assert [r["weight"] for r in sec["freshness"]] == [0.0, 0.1, 0.2, 0.3, 0.4]
        assert [r["weight"] for r in sec["capacity"]] == [0.0, 0.1, 0.2, 0.3, 0.4]

    def test_generated_results_artifacts(self) -> None:
        results_dir = Path(__file__).resolve().parents[2] / "docs" / "results"
        numbers_path = results_dir / "numbers.json"
        results_md = results_dir / "RESULTS.md"
        assert numbers_path.exists()
        assert results_md.exists()

        md_text = results_md.read_text(encoding="utf-8")
        assert md_text.count("```") % 2 == 0, "Unclosed code fence in RESULTS.md"

        numbers = json.loads(numbers_path.read_text(encoding="utf-8"))
        assert len(numbers) >= 300
        assert not any("cohen_dz" in k for k in numbers.keys())
        for key, entry in numbers.items():
            assert isinstance(key, str) and "." in key
            assert "value" in entry
            assert set(entry["provenance"].keys()) == {
                "experiment",
                "seeds",
                "scenario_id",
                "git_commit",
                "git_describe",
            }

        baseline_csv = pd.read_csv(results_dir / "tables" / "baseline_comparison.csv")
        assert "Served %" not in baseline_csv.columns
        assert "Slot Util" not in baseline_csv.columns
        assert "Load Gini" not in baseline_csv.columns
        assert set(baseline_csv["Method"]) == set(BENCHMARK_METHODS)

        for stem in (
            "dataset_description",
            "scenario_parameters",
            "method_configs",
            "tuning",
            "tuning_freshness",
            "baseline_comparison",
            "win_counts",
            "appendix_wilcoxon",
            "weight_ablation",
            "secondary_sensitivity",
            "coverage_equity",
            "supply_sensitivity",
            "runtime",
            "shelf_life_sensitivity",
            "scalability",
            "hourly_perishables",
            "idle_slots",
        ):
            for ext in (".csv", ".md", ".tex"):
                assert (results_dir / "tables" / f"{stem}{ext}").exists()

        for fig_stem in (
            "fig1_baseline_comparison",
            "fig2_pareto_tradeoff",
            "fig3_supply_sensitivity",
            "fig4_paired_differences",
            "fig5_dispatch_timeline",
            "fig6_scalability",
            "fig7_pct_upper_bound",
            "fig10_secondary_sensitivity",
            "fig11_coverage_equity",
        ):
            assert (results_dir / "figures" / f"{fig_stem}.png").exists()
            assert (results_dir / "figures" / f"{fig_stem}.svg").exists()

        assert (results_dir / "figures" / "fig8_map_screenshot.png").exists()
        assert (results_dir / "figures" / "fig9_explain_panel_screenshot.png").exists()


class TestPrincipledEvaluationInvariants:
    def test_tuning_and_test_seeds_disjoint(self) -> None:
        assert len(TUNING_SEEDS) == 30
        assert len(TEST_SEEDS) == 30
        assert TUNING_SEEDS == tuple(range(100, 130))
        assert TEST_SEEDS == tuple(range(42, 72))
        assert not (set(TUNING_SEEDS) & set(TEST_SEEDS))

    def test_no_implicit_default_weights_inheritance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 1. Every declared non-default spec has its own distinct weight dict (never aliases DEFAULT_WEIGHTS
        # and does not accidentally equal DEFAULT_WEIGHTS because DEFAULT_WEIGHTS uses freshness=0.10).
        assert DEFAULT_WEIGHTS == {
            "distance": 0.9,
            "freshness": 0.1,
            "capacity": 0.0,
            "urgency": 0.0,
        }
        for name, spec in METHOD_CONFIGS.items():
            if spec.weights is None:
                continue
            assert spec.weights is not DEFAULT_WEIGHTS, f"{name} aliases DEFAULT_WEIGHTS object"
            if name != "slot_lsa_strict":
                assert spec.weights != DEFAULT_WEIGHTS, (
                    f"{name} unexpectedly equals DEFAULT_WEIGHTS"
                )

        # 2. Corrupt scoring.DEFAULT_WEIGHTS with a sentinel; no baseline policy may absorb it.
        sentinel = {"distance": 0.05, "freshness": 0.05, "capacity": 0.05, "urgency": 0.85}
        monkeypatch.setattr(scoring_mod, "DEFAULT_WEIGHTS", sentinel)
        scen_o, scen_v, cfg = _tiny_dataset()
        for policy in ALL_POLICIES:
            if policy == "slot_lsa":
                continue
            res = run_baseline_policy(policy, scen_v, scen_o, cfg=cfg, random_seed=42)
            assert res.weights == METHOD_CONFIGS[policy].weights
            assert res.weights != sentinel

        # Benchmark methods other than slot_lsa_strict must also ignore sentinel DEFAULT_WEIGHTS.
        for method in ("slot_lsa_strict_shortest", "slot_lsa_strict_balanced", "rounds_hungarian", "rounds_hungarian_soft", "pure_distance_optimum"):
            out = eval_benchmark_method(method, scen_v, scen_o, cfg)
            assert "perishable_spoiled_count" in out

    def test_freshness_and_soft_tuning_rules_match_declared_defaults(self) -> None:
        assert DEFAULT_WEIGHTS == STRICT_DEFAULT_WEIGHTS == {
            "distance": 0.9,
            "freshness": 0.1,
            "capacity": 0.0,
            "urgency": 0.0,
        }
        assert STRICT_SHORTEST_WEIGHTS == {
            "distance": 1.0,
            "freshness": 0.0,
            "capacity": 0.0,
            "urgency": 0.0,
        }
        assert STRICT_BALANCED_WEIGHTS == {
            "distance": 0.4375,
            "freshness": 0.3125,
            "capacity": 0.25,
            "urgency": 0.0,
        }
        assert SOFT_TUNED_WEIGHTS["urgency"] == pytest.approx(0.45)

        # Freshness selection rule picks smallest w_freshness >= threshold
        synth_fresh = [
            {"freshness_weight": 0.0, "mean_freshness_at_pickup": 0.75},
            {"freshness_weight": 0.05, "mean_freshness_at_pickup": 0.88},
            {"freshness_weight": 0.10, "mean_freshness_at_pickup": 0.903},
            {"freshness_weight": 0.15, "mean_freshness_at_pickup": 0.917},
        ]
        assert select_freshness_candidate(synth_fresh, threshold=0.896)["freshness_weight"] == 0.10

        synthetic_candidates = [
            {"urgency_weight": 0.20, "mean_perishable_spoiled_count": 5.0, "mean_volunteer_km": 68.0},
            {"urgency_weight": 0.35, "mean_perishable_spoiled_count": 0.45, "mean_volunteer_km": 71.0},
            {"urgency_weight": 0.45, "mean_perishable_spoiled_count": 0.0, "mean_volunteer_km": 72.5},
        ]
        picked = select_tuned_urgency_candidate(synthetic_candidates)
        assert picked["urgency_weight"] == 0.35

        orders_df, vols_df = load_clean_data()
        f1 = run_freshness_tuning(orders_df, vols_df, seeds=list(TUNING_SEEDS[:5]))
        f2 = run_freshness_tuning(orders_df, vols_df, seeds=list(TUNING_SEEDS[:5]))
        assert f1 == f2

    def test_strict_optimality_and_bounds_across_all_30_test_seeds(self) -> None:
        orders_df, vols_df = load_clean_data()
        for seed in TEST_SEEDS:
            cfg = ScenarioConfig(mode="simulated", seed=seed)
            scen_o, scen_v = build_scenario(orders_df, vols_df, cfg)
            total_p = int(scen_o["perishable"].sum())

            ub = compute_perishable_upper_bound(scen_v, scen_o, scenario_cfg=cfg)
            expected_min_spoiled = total_p - ub

            strict_res = run_baseline_policy(
                "slot_lsa",
                scen_v,
                scen_o,
                cfg=cfg,
                weights=STRICT_DEFAULT_WEIGHTS,
                priority_mode="strict",
            )
            strict_kpis = compute_evaluation_kpis(strict_res, scen_o, scen_v, cfg=cfg)
            assert strict_kpis.perishable_spoiled_count == expected_min_spoiled

            shortest_res = run_baseline_policy(
                "slot_lsa",
                scen_v,
                scen_o,
                cfg=cfg,
                weights=STRICT_SHORTEST_WEIGHTS,
                priority_mode="strict",
            )
            shortest_kpis = compute_evaluation_kpis(shortest_res, scen_o, scen_v, cfg=cfg)
            assert shortest_kpis.perishable_spoiled_count == expected_min_spoiled

            pure_res = solve_pure_distance_optimum(scen_v, scen_o, scenario_cfg=cfg)
            pure_kpis = compute_evaluation_kpis(pure_res, scen_o, scen_v, cfg=cfg)
            assert pure_kpis.assigned_orders >= shortest_kpis.assigned_orders
            if pure_kpis.assigned_orders == shortest_kpis.assigned_orders:
                assert pure_kpis.total_km <= shortest_kpis.total_km + 1e-6

            pg_res = run_baseline_policy("priority_greedy", scen_v, scen_o, cfg=cfg)
            pg_kpis = compute_evaluation_kpis(pg_res, scen_o, scen_v, cfg=cfg)
            # Invariant km <= priority_greedy km at equal (served, spoiled) holds for strict_shortest.
            if (
                shortest_kpis.assigned_orders == pg_kpis.assigned_orders
                and shortest_kpis.perishable_spoiled_count == pg_kpis.perishable_spoiled_count
            ):
                assert shortest_kpis.mean_volunteer_km <= pg_kpis.mean_volunteer_km + 1e-4

            other_results = [
                pg_res,
                shortest_res,
                solve_slot_lsa_strict_balanced(scen_v, scen_o, scenario_cfg=cfg),
                run_baseline_policy(
                    "slot_lsa",
                    scen_v,
                    scen_o,
                    cfg=cfg,
                    weights=SOFT_TUNED_WEIGHTS,
                    priority_mode="balanced",
                ),
                run_baseline_policy(
                    "slot_lsa",
                    scen_v,
                    scen_o,
                    cfg=cfg,
                    weights=UNTUNED_WEIGHTS,
                    priority_mode="balanced",
                ),
                *[
                    run_baseline_policy(p, scen_v, scen_o, cfg=cfg, random_seed=seed + 1000)
                    for p in ALL_POLICIES
                    if p not in ("slot_lsa", "priority_greedy")
                ],
                pure_res,
            ]
            for r in other_results:
                k = compute_evaluation_kpis(r, scen_o, scen_v, cfg=cfg)
                p_served = total_p - k.perishable_spoiled_count
                assert ub >= p_served
                assert strict_kpis.perishable_spoiled_count <= k.perishable_spoiled_count

    def test_coverage_equity_quintile_partition_and_metrics(self) -> None:
        orders_df, vols_df = load_clean_data()
        geo = compute_non_perishable_nearest_volunteer_km(orders_df, vols_df)
        assert len(geo) == 411
        assert set(geo["quintile"].unique()) == {1, 2, 3, 4, 5}
        assert all(80 <= cnt <= 84 for cnt in geo["quintile"].value_counts().tolist())

        rep = run_coverage_equity_analysis(orders_df, vols_df, seeds=[42, 43])
        assert set(rep["methods"].keys()) == set(EQUITY_METHODS)
        for mstats in rep["methods"].values():
            for q in range(1, 6):
                assert 0.0 <= mstats[f"q{q}_pct"]["mean"] <= 100.0
            assert mstats["quintile_spread_pp"]["mean"] >= 0.0
            assert mstats["served_mean_nearest_km"]["mean"] >= 0.0
            assert mstats["unserved_mean_nearest_km"]["mean"] >= 0.0

    def test_secondary_criteria_sensitivity_monotone_tradeoffs(self) -> None:
        orders_df, vols_df = load_clean_data()
        res = run_secondary_criteria_sensitivity_experiment(
            orders_df, vols_df, seeds=[42, 43]
        )
        fresh_rows = res["freshness"]
        cap_rows = res["capacity"]
        assert fresh_rows[-1]["mean_freshness_at_pickup"]["mean"] >= fresh_rows[0]["mean_freshness_at_pickup"]["mean"]
        assert fresh_rows[-1]["mean_volunteer_km"]["mean"] >= fresh_rows[0]["mean_volunteer_km"]["mean"]
        assert cap_rows[-1]["mean_capacity_utilisation"]["mean"] >= cap_rows[0]["mean_capacity_utilisation"]["mean"]
        assert cap_rows[-1]["mean_volunteer_km"]["mean"] >= cap_rows[0]["mean_volunteer_km"]["mean"]

    def test_generate_results_refuses_dirty_tree(self, monkeypatch: pytest.MonkeyPatch) -> None:
        results_pkg = str(Path(__file__).resolve().parents[2] / "docs" / "results")
        if results_pkg not in sys.path:
            sys.path.insert(0, results_pkg)
        import generate_results  # type: ignore[import-not-found]

        monkeypatch.setattr(
            generate_results.subprocess,
            "check_output",
            lambda cmd, **_kw: "deadbeef-dirty\n" if "describe" in cmd else "deadbeef\n",
        )
        with pytest.raises(RuntimeError, match="dirty"):
            generate_results._git_provenance(allow_dirty=False)

        commit, desc = generate_results._git_provenance(allow_dirty=True)
        assert commit == "deadbeef"
        assert desc == "deadbeef-dirty"

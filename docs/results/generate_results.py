"""Regenerate every paper number, CSV/Markdown/LaTeX table, 300-dpi figure, and RESULTS.md.

Usage:
    cd backend && .venv/bin/python ../docs/results/generate_results.py
    # or: make results
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
from scipy import stats

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engine.assignment import solve_slot_assignment  # noqa: E402
from app.engine.cleaning import load_clean_data, run_cleaning_pipeline  # noqa: E402
from app.engine.evaluation import (  # noqa: E402
    ALL_POLICIES,
    KPI_KEYS,
    compute_evaluation_kpis,
    compute_perishable_upper_bound,
    run_baseline_policy,
    run_urgency_tuning,
    solve_lexi_reference,
    summarize_with_t_ci,
)
from app.engine.explain import build_order_explanation  # noqa: E402
from app.engine.export import export_tableau_csvs  # noqa: E402
from app.engine.scenario import (  # noqa: E402
    TEST_SEEDS,
    TUNING_SEEDS,
    ScenarioConfig,
    build_scenario,
    build_slot_grid,
    is_volunteer_available_for_slot,
    time_to_minutes,
)
from app.engine.scoring import (  # noqa: E402
    DEFAULT_WEIGHTS,
    UNTUNED_WEIGHTS,
    compute_slot_score_matrix,
    normalize_weights,
    proportional_urgency_weights,
)

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent
SCREENSHOTS_DIR = REPO_ROOT / "docs" / "screenshots"
TEST_SEED_LIST = list(TEST_SEEDS)
TUNING_SEED_LIST = list(TUNING_SEEDS)

# Method display order across main tables (policies + reference bounds).
TABLE_METHODS: tuple[str, ...] = (
    "slot_lsa",
    "slot_lsa_untuned",
    "priority_greedy",
    "edf_basic",
    "rounds_hungarian",
    "nearest_greedy",
    "fifo",
    "random",
    "lexi_reference",
    "perishable_upper_bound",
)

POLICY_METHODS_FOR_PLOT: tuple[str, ...] = (
    "slot_lsa",
    "slot_lsa_untuned",
    "priority_greedy",
    "edf_basic",
    "rounds_hungarian",
    "nearest_greedy",
    "fifo",
    "random",
    "lexi_reference",
)

# Colour-blind-safe Okabe-Ito palette + neutral greys.
PALETTE = {
    "slot_lsa": "#0072B2",
    "slot_lsa_untuned": "#56B4E9",
    "priority_greedy": "#009E73",
    "edf_basic": "#D55E00",
    "rounds_hungarian": "#CC79A7",
    "nearest_greedy": "#2B8A3E",
    "fifo": "#E69F00",
    "random": "#64748B",
    "lexi_reference": "#111827",
    "perishable_upper_bound": "#334155",
}

POLICY_LABELS = {
    "slot_lsa": "slot_lsa (Tuned)",
    "slot_lsa_untuned": "slot_lsa_untuned",
    "priority_greedy": "priority_greedy",
    "edf_basic": "edf_basic",
    "rounds_hungarian": "rounds_hungarian",
    "nearest_greedy": "nearest_greedy",
    "fifo": "fifo",
    "random": "random",
    "lexi_reference": "lexi_reference",
    "perishable_upper_bound": "perishable_upper_bound",
}


def _git_provenance(allow_dirty: bool = False) -> tuple[str, str]:
    """Return (git_commit, git_describe) and abort if working tree is dirty."""
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO_ROOT,
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
    git_describe = subprocess.check_output(
        ["git", "describe", "--always", "--dirty"],
        cwd=REPO_ROOT,
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
    porcelain = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()

    is_dirty = git_describe.endswith("-dirty") or bool(porcelain)
    if is_dirty and not allow_dirty:
        raise RuntimeError(
            f"Refusing to generate results on dirty working tree ({git_describe}). "
            "Commit or stash all changes first, or pass --allow-dirty only for scratch tests."
        )
    if is_dirty and not git_describe.endswith("-dirty"):
        git_describe = f"{git_describe}-dirty"
    return git_commit, git_describe


def _latex_escape(text: Any) -> str:
    s = str(text)
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    md_lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        md_lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(md_lines)


def _write_table_bundle(
    df: pd.DataFrame, tables_dir: Path, stem: str, caption: str
) -> dict[str, Path]:
    """Write CSV, Markdown, and LaTeX representations of a table."""
    csv_path = tables_dir / f"{stem}.csv"
    md_path = tables_dir / f"{stem}.md"
    tex_path = tables_dir / f"{stem}.tex"

    df.to_csv(csv_path, index=False)
    md_path.write_text(_df_to_markdown(df) + "\n", encoding="utf-8")

    cols = list(df.columns)
    col_spec = "l" * len(cols)
    tex_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\hline",
        " & ".join(_latex_escape(c) for c in cols) + " \\\\",
        "\\hline",
    ]
    for _, row in df.iterrows():
        tex_lines.append(" & ".join(_latex_escape(row[c]) for c in cols) + " \\\\")
    tex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return {"csv": csv_path, "md": md_path, "tex": tex_path}


def _save_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> tuple[Path, Path]:
    png_path = figures_dir / f"{stem}.png"
    svg_path = figures_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, svg_path


def _add_number(
    store: dict[str, dict[str, Any]],
    key: str,
    value: Any,
    experiment: str,
    seeds: list[int],
    scenario_id: str,
    git_commit: str,
    git_describe: str,
) -> None:
    store[key] = {
        "value": value,
        "provenance": {
            "experiment": experiment,
            "seeds": seeds,
            "scenario_id": scenario_id,
            "git_commit": git_commit,
            "git_describe": git_describe,
        },
    }


def _eval_method_on_scenario(
    method: str,
    scen_vols: pd.DataFrame,
    scen_orders: pd.DataFrame,
    cfg: ScenarioConfig,
) -> dict[str, Any]:
    """Run any dispatch policy or reference variant cleanly on one built scenario."""
    if method == "slot_lsa":
        res = solve_slot_assignment(
            scen_vols, scen_orders, weights=DEFAULT_WEIGHTS, scenario_cfg=cfg
        )
    elif method == "slot_lsa_untuned":
        res = solve_slot_assignment(
            scen_vols, scen_orders, weights=UNTUNED_WEIGHTS, scenario_cfg=cfg
        )
    elif method == "lexi_reference":
        res = solve_lexi_reference(
            scen_vols, scen_orders, weights=DEFAULT_WEIGHTS, scenario_cfg=cfg
        )
    elif method == "random":
        res = run_baseline_policy(
            "random",
            scen_vols,
            scen_orders,
            cfg=cfg,
            weights=DEFAULT_WEIGHTS,
            random_seed=cfg.seed + 1000,
        )
    else:
        res = run_baseline_policy(
            method,  # type: ignore[arg-type]
            scen_vols,
            scen_orders,
            cfg=cfg,
            weights=DEFAULT_WEIGHTS,
        )
    kpis = compute_evaluation_kpis(res, scen_orders, scen_vols, cfg=cfg).to_dict()
    total_perish = int(scen_orders["perishable"].sum())
    perish_served = total_perish - int(kpis["perishable_spoiled_count"])
    kpis["perishables_served"] = perish_served
    kpis["res"] = res
    return kpis


def _run_test_baselines(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, list[dict[str, Any]]], list[int]]:
    """Evaluate all policies + untuned + lexi_reference + upper bound on TEST_SEEDS (42..71)."""
    metric_keys = (
        *KPI_KEYS,
        "perishables_served",
        "perishable_pct_of_bound",
    )
    per_method_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in TABLE_METHODS}
    upper_bounds: list[int] = []

    for seed in TEST_SEED_LIST:
        cfg = ScenarioConfig(mode="simulated", seed=seed)
        scen_o, scen_v = build_scenario(base_orders, base_vols, cfg)
        total_p = int(scen_o["perishable"].sum())
        ub = compute_perishable_upper_bound(scen_v, scen_o, scenario_cfg=cfg)
        upper_bounds.append(ub)

        for method in POLICY_METHODS_FOR_PLOT:
            kpis = _eval_method_on_scenario(method, scen_v, scen_o, cfg)
            assert kpis["perishables_served"] <= ub, (
                f"{method} served {kpis['perishables_served']} > upper bound {ub} on seed {seed}"
            )
            kpis["perishable_pct_of_bound"] = (
                round(100.0 * kpis["perishables_served"] / ub, 2) if ub > 0 else 0.0
            )
            per_method_runs[method].append(kpis)

        # Check lexi_reference optimality property against all methods.
        lexi_spoiled = per_method_runs["lexi_reference"][-1]["perishable_spoiled_count"]
        for method in POLICY_METHODS_FOR_PLOT:
            assert lexi_spoiled <= per_method_runs[method][-1]["perishable_spoiled_count"]

        per_method_runs["perishable_upper_bound"].append(
            {
                "served_pct": float("nan"),
                "perishable_served_pct": round(100.0 * ub / total_p, 2) if total_p > 0 else 0.0,
                "perishable_spoiled_count": total_p - ub,
                "mean_freshness_at_pickup": float("nan"),
                "mean_wait_min_perishable": float("nan"),
                "mean_wait_min_non_perishable": float("nan"),
                "mean_volunteer_km": float("nan"),
                "total_km": float("nan"),
                "slot_utilisation": float("nan"),
                "load_gini": float("nan"),
                "perishables_served": ub,
                "perishable_pct_of_bound": 100.0,
            }
        )

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for method in TABLE_METHODS:
        summary[method] = {}
        for kpi in metric_keys:
            vals = [float(r[kpi]) for r in per_method_runs[method]]
            if any(np.isnan(v) for v in vals):
                continue
            summary[method][kpi] = summarize_with_t_ci(vals)
    return summary, per_method_runs, upper_bounds


def _run_win_counts_and_appendix(
    per_method_runs: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute per-seed win counts + paired CIs, and separate Wilcoxon appendix rows."""
    opponents = ("priority_greedy", "edf_basic", "slot_lsa_untuned", "rounds_hungarian")
    specs = (
        ("perishable_spoiled_count", False, "Spoiled Count"),
        ("mean_volunteer_km", False, "Mean Vol km"),
        ("perishable_served_pct", True, "Perishables Saved %"),
        ("mean_freshness_at_pickup", True, "Freshness"),
    )

    win_rows: list[dict[str, Any]] = []
    wilcoxon_rows: list[dict[str, Any]] = []

    for opp in opponents:
        for kpi_key, higher_better, label in specs:
            wins = 0
            ties = 0
            losses = 0
            diffs: list[float] = []
            for run_lsa, run_opp in zip(
                per_method_runs["slot_lsa"], per_method_runs[opp], strict=True
            ):
                v_lsa = float(run_lsa[kpi_key])
                v_opp = float(run_opp[kpi_key])
                diff = v_lsa - v_opp
                diffs.append(diff)
                if abs(diff) <= 1e-9:
                    ties += 1
                elif (higher_better and diff > 0.0) or (not higher_better and diff < 0.0):
                    wins += 1
                else:
                    losses += 1

            ci = summarize_with_t_ci(diffs)
            win_rows.append(
                {
                    "Opponent": opp,
                    "Metric": label,
                    "kpi_key": kpi_key,
                    "Wins (of 30)": f"{wins} of {len(diffs)}",
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "Mean Diff +/- 95% CI": f"{ci['mean']:+.3f} +/- {ci['ci_half_width']:.3f}",
                    "mean_diff": ci["mean"],
                    "ci_half_width": ci["ci_half_width"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                }
            )

            arr = np.asarray(diffs, dtype=np.float64)
            non_zero = arr[np.abs(arr) > 1e-12]
            if non_zero.size == 0:
                w_stat, p_val, rank_biserial = 0.0, 1.0, 0.0
            else:
                res = stats.wilcoxon(non_zero, alternative="two-sided", method="exact")
                w_stat = float(res.statistic)
                p_val = float(res.pvalue)
                ranks = stats.rankdata(np.abs(non_zero))
                w_plus = float(np.sum(ranks[non_zero > 0]))
                w_minus = float(np.sum(ranks[non_zero < 0]))
                total_w = w_plus + w_minus
                rank_biserial = (w_plus - w_minus) / total_w if total_w > 0 else 0.0

            wilcoxon_rows.append(
                {
                    "comparison": f"slot_lsa - {opp}",
                    "kpi": kpi_key,
                    "mean_diff": ci["mean"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "ci_half_width": ci["ci_half_width"],
                    "wilcoxon_statistic": round(w_stat, 4),
                    "p_value": float(f"{p_val:.6e}"),
                    "rank_biserial_r": round(rank_biserial, 4),
                }
            )

    return win_rows, wilcoxon_rows


def _run_test_urgency_curve(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Compute 30-test-seed mean +/- 95% CI Pareto curve for slot_lsa across urgency weights."""
    urg_grid = sorted({round(0.1 * i, 2) for i in range(11)} | {0.25, 0.35, 0.45})
    scen_pairs = [
        build_scenario(base_orders, base_vols, ScenarioConfig(mode="simulated", seed=s))
        for s in TEST_SEED_LIST
    ]
    curve: list[dict[str, Any]] = []
    for urg in urg_grid:
        w = proportional_urgency_weights(urg, anchor_weights=UNTUNED_WEIGHTS)
        spoiled_vals: list[float] = []
        km_vals: list[float] = []
        for idx, seed in enumerate(TEST_SEED_LIST):
            cfg = ScenarioConfig(mode="simulated", seed=seed)
            so, sv = scen_pairs[idx]
            res = solve_slot_assignment(sv, so, weights=w, scenario_cfg=cfg)
            kpis = compute_evaluation_kpis(res, so, sv, cfg=cfg)
            spoiled_vals.append(float(kpis.perishable_spoiled_count))
            km_vals.append(float(kpis.mean_volunteer_km))
        sp_ci = summarize_with_t_ci(spoiled_vals)
        km_ci = summarize_with_t_ci(km_vals)
        curve.append(
            {
                "urgency_weight": urg,
                "spoiled": sp_ci,
                "km": km_ci,
            }
        )
    return curve


def _run_supply_sensitivity_30seeds(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Run slot duration sweep {15, 20, 30, 45, 60} across all 30 TEST_SEEDS with FIXED weights."""
    rows: list[dict[str, Any]] = []
    for slot_min in (15, 20, 30, 45, 60):
        per_m: dict[str, dict[str, list[float]]] = {
            m: {
                "served_pct": [],
                "perishable_served_pct": [],
                "perishable_pct_of_bound": [],
                "perishable_spoiled_count": [],
                "mean_volunteer_km": [],
                "slot_utilisation": [],
            }
            for m in TABLE_METHODS
        }
        avail_slots_val = 0
        for seed in TEST_SEED_LIST:
            cfg = ScenarioConfig(mode="simulated", seed=seed, slot_minutes=slot_min)
            so, sv = build_scenario(base_orders, base_vols, cfg)
            total_p = int(so["perishable"].sum())
            ub = compute_perishable_upper_bound(sv, so, scenario_cfg=cfg)

            for m in POLICY_METHODS_FOR_PLOT:
                kpis = _eval_method_on_scenario(m, sv, so, cfg)
                avail_slots_val = int(kpis["available_slots"])
                pct_ub = round(100.0 * kpis["perishables_served"] / ub, 2) if ub > 0 else 0.0
                per_m[m]["served_pct"].append(float(kpis["served_pct"]))
                per_m[m]["perishable_served_pct"].append(float(kpis["perishable_served_pct"]))
                per_m[m]["perishable_pct_of_bound"].append(pct_ub)
                per_m[m]["perishable_spoiled_count"].append(float(kpis["perishable_spoiled_count"]))
                per_m[m]["mean_volunteer_km"].append(float(kpis["mean_volunteer_km"]))
                per_m[m]["slot_utilisation"].append(float(kpis["slot_utilisation"]))

            per_m["perishable_upper_bound"]["perishable_served_pct"].append(
                round(100.0 * ub / total_p, 2) if total_p > 0 else 0.0
            )
            per_m["perishable_upper_bound"]["perishable_pct_of_bound"].append(100.0)
            per_m["perishable_upper_bound"]["perishable_spoiled_count"].append(float(total_p - ub))

        for m in TABLE_METHODS:
            if m == "perishable_upper_bound":
                rows.append(
                    {
                        "slot_minutes": slot_min,
                        "available_slots": avail_slots_val,
                        "method": m,
                        "served_pct": None,
                        "perishable_served_pct": summarize_with_t_ci(per_m[m]["perishable_served_pct"]),
                        "perishable_pct_of_bound": summarize_with_t_ci(per_m[m]["perishable_pct_of_bound"]),
                        "perishable_spoiled_count": summarize_with_t_ci(per_m[m]["perishable_spoiled_count"]),
                        "mean_volunteer_km": None,
                        "slot_utilisation": None,
                    }
                )
            else:
                rows.append(
                    {
                        "slot_minutes": slot_min,
                        "available_slots": avail_slots_val,
                        "method": m,
                        "served_pct": summarize_with_t_ci(per_m[m]["served_pct"]),
                        "perishable_served_pct": summarize_with_t_ci(per_m[m]["perishable_served_pct"]),
                        "perishable_pct_of_bound": summarize_with_t_ci(per_m[m]["perishable_pct_of_bound"]),
                        "perishable_spoiled_count": summarize_with_t_ci(per_m[m]["perishable_spoiled_count"]),
                        "mean_volunteer_km": summarize_with_t_ci(per_m[m]["mean_volunteer_km"]),
                        "slot_utilisation": summarize_with_t_ci(per_m[m]["slot_utilisation"]),
                    }
                )
    return rows


def _run_shelf_life_30seeds(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Run shelf-life multipliers x0.5, x1.0, x1.5 across all 30 TEST_SEEDS with FIXED weights."""
    base_choices = (90, 120, 180, 240)
    methods = (
        "slot_lsa",
        "slot_lsa_untuned",
        "priority_greedy",
        "edf_basic",
        "lexi_reference",
        "perishable_upper_bound",
    )
    rows: list[dict[str, Any]] = []
    for mult in (0.5, 1.0, 1.5):
        scaled = tuple(int(round(c * mult)) for c in base_choices)
        per_m: dict[str, dict[str, list[float]]] = {
            m: {
                "perishable_served_pct": [],
                "perishable_pct_of_bound": [],
                "perishable_spoiled_count": [],
                "mean_volunteer_km": [],
                "mean_freshness_at_pickup": [],
            }
            for m in methods
        }
        for seed in TEST_SEED_LIST:
            cfg = ScenarioConfig(mode="simulated", seed=seed, shelf_life_choices=scaled)
            so, sv = build_scenario(base_orders, base_vols, cfg)
            total_p = int(so["perishable"].sum())
            ub = compute_perishable_upper_bound(sv, so, scenario_cfg=cfg)
            for m in methods:
                if m == "perishable_upper_bound":
                    per_m[m]["perishable_served_pct"].append(round(100.0 * ub / total_p, 2))
                    per_m[m]["perishable_pct_of_bound"].append(100.0)
                    per_m[m]["perishable_spoiled_count"].append(float(total_p - ub))
                else:
                    kpis = _eval_method_on_scenario(m, sv, so, cfg)
                    pct_ub = round(100.0 * kpis["perishables_served"] / ub, 2) if ub > 0 else 0.0
                    per_m[m]["perishable_served_pct"].append(float(kpis["perishable_served_pct"]))
                    per_m[m]["perishable_pct_of_bound"].append(pct_ub)
                    per_m[m]["perishable_spoiled_count"].append(float(kpis["perishable_spoiled_count"]))
                    per_m[m]["mean_volunteer_km"].append(float(kpis["mean_volunteer_km"]))
                    per_m[m]["mean_freshness_at_pickup"].append(float(kpis["mean_freshness_at_pickup"]))

        for m in methods:
            is_ub = m == "perishable_upper_bound"
            rows.append(
                {
                    "multiplier": mult,
                    "shelf_life_choices_min": str(list(scaled)),
                    "method": m,
                    "perishable_served_pct": summarize_with_t_ci(per_m[m]["perishable_served_pct"]),
                    "perishable_pct_of_bound": summarize_with_t_ci(per_m[m]["perishable_pct_of_bound"]),
                    "perishable_spoiled_count": summarize_with_t_ci(per_m[m]["perishable_spoiled_count"]),
                    "mean_volunteer_km": None if is_ub else summarize_with_t_ci(per_m[m]["mean_volunteer_km"]),
                    "mean_freshness_at_pickup": None if is_ub else summarize_with_t_ci(per_m[m]["mean_freshness_at_pickup"]),
                    "simulated": True,
                }
            )
    return rows


def _run_ablation_30seeds(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Run single-component zero-weight ablation across all 30 TEST_SEEDS from tuned DEFAULT_WEIGHTS."""
    variants: list[tuple[str, dict[str, float]]] = [
        ("full_default", normalize_weights(DEFAULT_WEIGHTS)),
        ("no_distance", normalize_weights({**DEFAULT_WEIGHTS, "distance": 0.0})),
        ("no_freshness", normalize_weights({**DEFAULT_WEIGHTS, "freshness": 0.0})),
        ("no_capacity", normalize_weights({**DEFAULT_WEIGHTS, "capacity": 0.0})),
        ("no_urgency", normalize_weights({**DEFAULT_WEIGHTS, "urgency": 0.0})),
    ]
    scen_pairs = [
        build_scenario(base_orders, base_vols, ScenarioConfig(mode="simulated", seed=s))
        for s in TEST_SEED_LIST
    ]

    runs: dict[str, list[dict[str, float]]] = {name: [] for name, _ in variants}
    for name, w in variants:
        for idx, seed in enumerate(TEST_SEED_LIST):
            cfg = ScenarioConfig(mode="simulated", seed=seed)
            so, sv = scen_pairs[idx]
            res = solve_slot_assignment(sv, so, weights=w, scenario_cfg=cfg)
            kpis = compute_evaluation_kpis(res, so, sv, cfg=cfg).to_dict()
            runs[name].append(kpis)

    entries: list[dict[str, Any]] = []
    base_runs = runs["full_default"]
    for name, w in variants:
        sp_ci = summarize_with_t_ci([r["perishable_spoiled_count"] for r in runs[name]])
        sv_ci = summarize_with_t_ci([r["perishable_served_pct"] for r in runs[name]])
        km_ci = summarize_with_t_ci([r["mean_volunteer_km"] for r in runs[name]])
        fr_ci = summarize_with_t_ci([r["mean_freshness_at_pickup"] for r in runs[name]])
        d_sp = summarize_with_t_ci(
            [r["perishable_spoiled_count"] - b["perishable_spoiled_count"] for r, b in zip(runs[name], base_runs, strict=True)]
        )
        d_km = summarize_with_t_ci(
            [r["mean_volunteer_km"] - b["mean_volunteer_km"] for r, b in zip(runs[name], base_runs, strict=True)]
        )
        entries.append(
            {
                "variant": name,
                "weights": {k: round(v, 4) for k, v in w.items()},
                "perishable_spoiled_count": sp_ci,
                "perishable_served_pct": sv_ci,
                "mean_volunteer_km": km_ci,
                "mean_freshness_at_pickup": fr_ci,
                "delta_spoiled": d_sp,
                "delta_km": d_km,
            }
        )
    return entries


def _run_idle_slots_analysis(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Document slot-by-slot supply vs. demand and idle slots across all 30 TEST_SEEDS."""
    cfg0 = ScenarioConfig(mode="simulated", seed=TEST_SEED_LIST[0])
    slots = build_slot_grid(cfg0.day_start, cfg0.day_end, cfg0.slot_minutes)
    per_slot: dict[int, dict[str, list[float]]] = {
        idx: {
            "avail": [],
            "newly_ready": [],
            "cum_ready": [],
            "used": [],
            "idle": [],
        }
        for idx in range(len(slots))
    }

    for seed in TEST_SEED_LIST:
        cfg = ScenarioConfig(mode="simulated", seed=seed)
        so, sv = build_scenario(base_orders, base_vols, cfg)
        res = solve_slot_assignment(sv, so, weights=DEFAULT_WEIGHTS, scenario_cfg=cfg)
        used_counts = Counter(a.slot_index for a in res.assignments)
        ready_mins = [time_to_minutes(t) for t in so["ready_time"]]

        prev_s_min = -1
        for s_idx, (s_start, s_end) in enumerate(slots):
            s_min = time_to_minutes(s_start)
            avail = sum(
                1 for ivs in sv["availability"] if is_volunteer_available_for_slot(ivs, s_start, s_end)
            )
            newly_ready = sum(1 for rm in ready_mins if prev_s_min < rm <= s_min)
            cum_ready = sum(1 for rm in ready_mins if rm <= s_min)
            used = used_counts.get(s_idx, 0)
            per_slot[s_idx]["avail"].append(float(avail))
            per_slot[s_idx]["newly_ready"].append(float(newly_ready))
            per_slot[s_idx]["cum_ready"].append(float(cum_ready))
            per_slot[s_idx]["used"].append(float(used))
            per_slot[s_idx]["idle"].append(float(avail - used))
            prev_s_min = s_min

    rows: list[dict[str, Any]] = []
    for s_idx, (s_start, s_end) in enumerate(slots):
        av = int(round(per_slot[s_idx]["avail"][0]))
        nr_ci = summarize_with_t_ci(per_slot[s_idx]["newly_ready"])
        cr_ci = summarize_with_t_ci(per_slot[s_idx]["cum_ready"])
        us_ci = summarize_with_t_ci(per_slot[s_idx]["used"])
        id_ci = summarize_with_t_ci(per_slot[s_idx]["idle"])
        rows.append(
            {
                "hour_bucket": f"{s_start.hour:02d}:00-{s_start.hour + 1:02d}:00",
                "slot_window": f"{s_start.strftime('%H:%M')}-{s_end.strftime('%H:%M')}",
                "volunteers_available": av,
                "newly_ready_mean": round(nr_ci["mean"], 2),
                "cum_ready_mean": round(cr_ci["mean"], 2),
                "used_slots_mean": round(us_ci["mean"], 2),
                "idle_slots_mean": round(id_ci["mean"], 2),
                "idle_slots_ci": round(id_ci["ci_half_width"], 2),
                "note": "Demand-starved (ready < avail)" if id_ci["mean"] > 0.0 else "Supply-saturated",
            }
        )
    return rows


def _run_hourly_perishables_30seeds(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Aggregate perishable orders ready and served per hour of day across 30 TEST_SEEDS."""
    hours = range(9, 17)
    stats_by_h: dict[int, dict[str, list[float]]] = {
        h: {"ready": [], "slot_lsa": [], "priority_greedy": [], "edf_basic": []}
        for h in hours
    }
    for seed in TEST_SEED_LIST:
        cfg = ScenarioConfig(mode="simulated", seed=seed)
        so, sv = build_scenario(base_orders, base_vols, cfg)
        perish_df = so[so["perishable"]]
        ready_hour_by_req = {
            int(r.request_id): r.ready_time.hour for r in perish_df.itertuples(index=False)
        }
        res_lsa = solve_slot_assignment(sv, so, weights=DEFAULT_WEIGHTS, scenario_cfg=cfg)
        res_pg = run_baseline_policy("priority_greedy", sv, so, cfg=cfg, weights=DEFAULT_WEIGHTS)
        res_edf = run_baseline_policy("edf_basic", sv, so, cfg=cfg, weights=DEFAULT_WEIGHTS)
        served_sets = {
            "slot_lsa": {a.request_id for a in res_lsa.assignments},
            "priority_greedy": {a.request_id for a in res_pg.assignments},
            "edf_basic": {a.request_id for a in res_edf.assignments},
        }
        for h in hours:
            h_reqs = [req for req, hr in ready_hour_by_req.items() if hr == h]
            stats_by_h[h]["ready"].append(float(len(h_reqs)))
            for m, sset in served_sets.items():
                stats_by_h[h][m].append(float(sum(1 for req in h_reqs if req in sset)))

    rows: list[dict[str, Any]] = []
    for h in hours:
        r_mean = float(np.mean(stats_by_h[h]["ready"]))
        lsa_mean = float(np.mean(stats_by_h[h]["slot_lsa"]))
        pg_mean = float(np.mean(stats_by_h[h]["priority_greedy"]))
        edf_mean = float(np.mean(stats_by_h[h]["edf_basic"]))
        rows.append(
            {
                "hour_window": f"{h:02d}:00-{h + 1:02d}:00",
                "perishable_ready_mean": round(r_mean, 2),
                "slot_lsa_served_mean": round(lsa_mean, 2),
                "slot_lsa_saved_pct": round(lsa_mean / r_mean * 100.0, 2) if r_mean > 0 else 0.0,
                "priority_greedy_served_mean": round(pg_mean, 2),
                "priority_greedy_saved_pct": round(pg_mean / r_mean * 100.0, 2) if r_mean > 0 else 0.0,
                "edf_basic_served_mean": round(edf_mean, 2),
                "edf_basic_saved_pct": round(edf_mean / r_mean * 100.0, 2) if r_mean > 0 else 0.0,
            }
        )
    return rows


def _run_scalability_experiment(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Synthetic coordinate-jittered scaling benchmark N in {500, 1000, 2000, 5000}."""
    cfg = ScenarioConfig(mode="simulated", seed=42)
    rows: list[dict[str, Any]] = []
    for n_target in (500, 1000, 2000, 5000):
        rng = np.random.default_rng(42)
        reps = n_target // len(base_orders)
        o_parts = []
        v_parts = []
        for rep in range(reps):
            oc = base_orders.copy()
            oc["request_id"] = oc["request_id"] + rep * 10000
            if rep > 0:
                oc["pickup_lat"] += rng.normal(0.0, 0.003, size=len(oc))
                oc["pickup_lon"] += rng.normal(0.0, 0.003, size=len(oc))
                oc["dropoff_lat"] += rng.normal(0.0, 0.003, size=len(oc))
                oc["dropoff_lon"] += rng.normal(0.0, 0.003, size=len(oc))
            o_parts.append(oc)

            vc = base_vols.copy()
            vc["volunteer_id"] = vc["volunteer_id"] + rep * 1000
            if rep > 0:
                vc["start_lat"] += rng.normal(0.0, 0.003, size=len(vc))
                vc["start_lon"] += rng.normal(0.0, 0.003, size=len(vc))
                vc["end_lat"] += rng.normal(0.0, 0.003, size=len(vc))
                vc["end_lon"] += rng.normal(0.0, 0.003, size=len(vc))
            v_parts.append(vc)

        syn_o = pd.concat(o_parts, ignore_index=True)
        syn_v = pd.concat(v_parts, ignore_index=True)
        scen_o, scen_v = build_scenario(syn_o, syn_v, cfg)
        t0 = time.perf_counter()
        res = solve_slot_assignment(
            scen_v, scen_o, weights=DEFAULT_WEIGHTS, scenario_cfg=cfg
        )
        solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rows.append(
            {
                "n_orders": int(len(scen_o)),
                "n_volunteers": int(len(scen_v)),
                "feasible_edges": int(res.feasible_edges),
                "served_orders": int(len(res.assignments)),
                "solve_time_ms": solve_ms,
                "synthetic_replicated": reps > 1,
                "simulated": True,
            }
        )
    return rows


def _plot_figures(
    figures_dir: Path,
    baseline_summary: dict[str, dict[str, dict[str, float]]],
    per_method_runs: dict[str, list[dict[str, Any]]],
    pareto_curve: list[dict[str, Any]],
    supply_rows: list[dict[str, Any]],
    scen_orders: pd.DataFrame,
    scen_vols: pd.DataFrame,
    default_res: Any,
    scalability_rows: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})

    # Fig 1: Baseline comparison (Perishables Saved % and Mean Route Distance km across 30 TEST_SEEDS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6))
    x = np.arange(len(POLICY_METHODS_FOR_PLOT))
    colors = [PALETTE[m] for m in POLICY_METHODS_FOR_PLOT]
    labels = [POLICY_LABELS[m] for m in POLICY_METHODS_FOR_PLOT]

    p_means = [baseline_summary[m]["perishable_served_pct"]["mean"] for m in POLICY_METHODS_FOR_PLOT]
    p_cis = [baseline_summary[m]["perishable_served_pct"]["ci_half_width"] for m in POLICY_METHODS_FOR_PLOT]
    ax1.bar(x, p_means, yerr=p_cis, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_ylabel("Perishables Saved (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=32, ha="right")
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    km_means = [baseline_summary[m]["mean_volunteer_km"]["mean"] for m in POLICY_METHODS_FOR_PLOT]
    km_cis = [baseline_summary[m]["mean_volunteer_km"]["ci_half_width"] for m in POLICY_METHODS_FOR_PLOT]
    ax2.bar(x, km_means, yerr=km_cis, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_ylabel("Mean Route Distance per Volunteer (km)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=32, ha="right")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig1_baseline_comparison")

    # Fig 2: 30-Test-Seed Pareto Figure (x = mean_volunteer_km, y = mean spoiled perishables)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    c_kms = [pt["km"]["mean"] for pt in pareto_curve]
    c_sp = [pt["spoiled"]["mean"] for pt in pareto_curve]
    ax.plot(c_kms, c_sp, "--", color="#94a3b8", linewidth=1.6, label="slot_lsa urgency curve (0.0 -> 1.0)")

    # Label non-tuned curve checkpoints cleanly
    for pt in pareto_curve:
        if pt["urgency_weight"] in (0.0, 0.3, 1.0):
            ax.scatter([pt["km"]["mean"]], [pt["spoiled"]["mean"]], color="#64748b", s=24, zorder=3)
            xy_off = (6, -12) if pt["urgency_weight"] == 0.0 else ((-34, -2) if pt["urgency_weight"] == 0.3 else (6, 4))
            ax.annotate(
                f"w_u={pt['urgency_weight']:.1f}",
                (pt["km"]["mean"], pt["spoiled"]["mean"]),
                textcoords="offset points",
                xytext=xy_off,
                fontsize=7.5,
                color="#475569",
            )

    offsets = {
        "slot_lsa": (-36, -16),
        "slot_lsa_untuned": (8, 4),
        "priority_greedy": (-62, 18),
        "edf_basic": (8, 5),
        "rounds_hungarian": (28, 10),
        "nearest_greedy": (8, 4),
        "fifo": (-28, -12),
        "random": (-36, 6),
        "lexi_reference": (24, 34),
    }
    arrow_methods = {"priority_greedy", "slot_lsa", "lexi_reference", "rounds_hungarian"}
    for m in POLICY_METHODS_FOR_PLOT:
        km_s = baseline_summary[m]["mean_volunteer_km"]
        sp_s = baseline_summary[m]["perishable_spoiled_count"]
        marker = "*" if m == "slot_lsa" else "D" if m == "lexi_reference" else "o"
        msize = 12 if m == "slot_lsa" else 6
        ax.errorbar(
            km_s["mean"],
            sp_s["mean"],
            xerr=km_s["ci_half_width"],
            yerr=sp_s["ci_half_width"],
            fmt=marker,
            markersize=msize,
            capsize=3,
            color=PALETTE[m],
            ecolor=PALETTE[m],
            label=POLICY_LABELS[m],
            zorder=6 if m == "slot_lsa" else 4,
        )
        dx, dy = offsets.get(m, (5, 4))
        ax.annotate(
            POLICY_LABELS[m],
            (km_s["mean"], sp_s["mean"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.5,
            fontweight="bold" if m == "slot_lsa" else "normal",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.7}
            if m in arrow_methods
            else None,
        )

    ax.set_xlabel("Mean Route Distance per Volunteer (km)")
    ax.set_ylabel("Mean Spoiled Perishable Orders (count)")
    ax.set_ylim(-5.5, 48)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig2_pareto_tradeoff")

    # Fig 3: 30-seed Supply sensitivity lines
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    slot_mins = sorted({r["slot_minutes"] for r in supply_rows})
    supply_methods = (
        "slot_lsa",
        "slot_lsa_untuned",
        "priority_greedy",
        "edf_basic",
        "rounds_hungarian",
        "nearest_greedy",
        "fifo",
    )
    for m in supply_methods:
        vals = [
            next(
                r["perishable_served_pct"]["mean"]
                for r in supply_rows
                if r["slot_minutes"] == sm and r["method"] == m
            )
            for sm in slot_mins
        ]
        lw = 2.4 if m == "slot_lsa" else 1.5
        ax.plot(slot_mins, vals, "-o", color=PALETTE[m], linewidth=lw, markersize=4.5, label=POLICY_LABELS[m])
    ax.set_xlabel("Dispatch Slot Duration (minutes)")
    ax.set_ylabel("Perishables Saved (%)")
    ax.set_xticks(slot_mins)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(ncol=2, frameon=True, fontsize=7.8)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig3_supply_sensitivity")

    # Fig 4: Per-seed paired differences on TEST_SEEDS (slot_lsa tuned minus priority_greedy)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.5), sharex=True, gridspec_kw={"hspace": 0.22})
    seed_x = TEST_SEED_LIST
    dp = [
        float(a["perishable_served_pct"]) - float(b["perishable_served_pct"])
        for a, b in zip(per_method_runs["slot_lsa"], per_method_runs["priority_greedy"], strict=True)
    ]
    dkm = [
        float(a["mean_volunteer_km"]) - float(b["mean_volunteer_km"])
        for a, b in zip(per_method_runs["slot_lsa"], per_method_runs["priority_greedy"], strict=True)
    ]

    ax1.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1)
    ax1.bar(seed_x, dp, color=PALETTE["priority_greedy"], alpha=0.85)
    ax1.set_ylabel("Delta Perish Saved (pp)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1)
    ax2.bar(seed_x, dkm, color=PALETTE["slot_lsa"], alpha=0.85)
    ax2.set_ylabel("Delta Vol Dist (km)")
    ax2.set_xlabel("Simulated Test Seed (slot_lsa tuned minus priority_greedy)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig.savefig(figures_dir / "fig4_paired_differences.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(figures_dir / "fig4_paired_differences.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 5: Dispatch timeline example (seed=42, tuned slot_lsa)
    cfg = ScenarioConfig(mode="simulated", seed=42)
    slots = build_slot_grid(cfg.day_start, cfg.day_end, cfg.slot_minutes)
    sorted_vols = scen_vols.assign(
        _s0=scen_vols["availability"].map(lambda ivs: time_to_minutes(ivs[0][0]))
    ).sort_values(["_s0", "volunteer_id"])
    assign_by_vs = {(a.volunteer_id, a.slot_index): a for a in default_res.assignments}
    perish_map = dict(zip(scen_orders["request_id"], scen_orders["perishable"], strict=True))

    grid = np.zeros((len(sorted_vols), len(slots)), dtype=np.int64)
    for r_i, v_row in enumerate(sorted_vols.itertuples(index=False)):
        for c_i, (s_start, s_end) in enumerate(slots):
            if not is_volunteer_available_for_slot(v_row.availability, s_start, s_end):
                grid[r_i, c_i] = 0
            else:
                a = assign_by_vs.get((int(v_row.volunteer_id), c_i))
                if a is None:
                    grid[r_i, c_i] = 1
                elif perish_map[a.request_id]:
                    grid[r_i, c_i] = 3
                else:
                    grid[r_i, c_i] = 2

    cmap = ListedColormap(["#e2e8f0", "#f8fafc", "#0072B2", "#D55E00"])
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax.set_xlabel("Dispatch Slot Start Time (HH:MM)")
    ax.set_ylabel("Volunteers (sorted by shift start)")
    ax.set_xticks(range(0, len(slots), 2))
    ax.set_xticklabels([slots[i][0].strftime("%H:%M") for i in range(0, len(slots), 2)], rotation=30, ha="right")
    ax.set_yticks([0, 16, 33, 49])
    ax.set_yticklabels(["V1 (08:00)", "V17", "V34", "V50 (14:00)"])
    legend_handles = [
        Patch(facecolor="#D55E00", label="Perishable"),
        Patch(facecolor="#0072B2", label="Standard"),
        Patch(facecolor="#f8fafc", edgecolor="#94a3b8", label="Idle in shift"),
        Patch(facecolor="#e2e8f0", edgecolor="#94a3b8", label="Outside shift"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", ncol=2, fontsize=8, frameon=True)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig5_dispatch_timeline")

    # Fig 6: Scalability (synthetic replicated orders)
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    ns = [r["n_orders"] for r in scalability_rows]
    ms = [r["solve_time_ms"] for r in scalability_rows]
    ax.plot(ns, ms, "-o", color=PALETTE["slot_lsa"], linewidth=2, markersize=6)
    for n_val, t_val in zip(ns, ms, strict=True):
        ax.annotate(f"{t_val:.0f} ms", (n_val, t_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xlabel("Synthetic Order Count N (V = N / 10 volunteers)")
    ax.set_ylabel("Exact Slot Solver Runtime (ms)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(min(ms) * 0.65, max(ms) * 1.9)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig6_scalability")

    # Fig 7: Perishables Saved as % of Feasibility Upper Bound
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bx = np.arange(len(POLICY_METHODS_FOR_PLOT))
    ub_means = [baseline_summary[m]["perishable_pct_of_bound"]["mean"] for m in POLICY_METHODS_FOR_PLOT]
    ub_cis = [baseline_summary[m]["perishable_pct_of_bound"]["ci_half_width"] for m in POLICY_METHODS_FOR_PLOT]
    ax.axhline(100.0, color="#0f172a", linestyle="--", linewidth=1.2, label="perishable_upper_bound (100%)")
    ax.bar(bx, ub_means, yerr=ub_cis, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_ylabel("Perishables Saved (% of Feasibility Upper Bound)")
    ax.set_xticks(bx)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", frameon=True, fontsize=8)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig7_pct_upper_bound")

    # Copy UI screenshots
    map_src = SCREENSHOTS_DIR / "map_panel.png"
    exp_src = SCREENSHOTS_DIR / "explain_panel.png"
    if map_src.exists():
        shutil.copy2(map_src, figures_dir / "fig8_map_screenshot.png")
    if exp_src.exists():
        shutil.copy2(exp_src, figures_dir / "fig9_explain_panel_screenshot.png")


def generate_all_results(
    out_dir: Path = DEFAULT_RESULTS_DIR,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run all principled tuning and test-seed experiments and export paper artifacts."""
    git_commit, git_describe = _git_provenance(allow_dirty=allow_dirty)

    t_total_start = time.perf_counter()
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean dataset
    t_clean = time.perf_counter()
    clean_report = run_cleaning_pipeline()
    clean_ms = round((time.perf_counter() - t_clean) * 1000.0, 2)
    base_orders, base_vols = load_clean_data()

    # 2. Urgency tuning strictly on TUNING_SEEDS (100..129)
    t_tune = time.perf_counter()
    tuning_report = run_urgency_tuning(base_orders, base_vols, seeds=TUNING_SEED_LIST)
    tune_ms = round((time.perf_counter() - t_tune) * 1000.0, 2)
    assert abs(float(tuning_report["chosen_urgency_weight"]) - DEFAULT_WEIGHTS["urgency"]) < 1e-6, (
        f"Configured DEFAULT_WEIGHTS urgency {DEFAULT_WEIGHTS['urgency']} differs from tuned {tuning_report['chosen_urgency_weight']}"
    )

    # 3. Default test scenario (seed=42, tuned DEFAULT_WEIGHTS) for runtime + timeline example
    default_cfg = ScenarioConfig(mode="simulated", seed=TEST_SEED_LIST[0])
    scen_orders, scen_vols = build_scenario(base_orders, base_vols, default_cfg)
    t_solve = time.perf_counter()
    default_res = solve_slot_assignment(
        scen_vols, scen_orders, weights=DEFAULT_WEIGHTS, scenario_cfg=default_cfg
    )
    default_solve_ms = round((time.perf_counter() - t_solve) * 1000.0, 2)
    default_kpis = compute_evaluation_kpis(default_res, scen_orders, scen_vols, cfg=default_cfg)

    slot_mat = compute_slot_score_matrix(
        scen_vols, scen_orders, cfg=default_cfg, weights=DEFAULT_WEIGHTS
    )
    t_exp = time.perf_counter()
    _ = build_order_explanation(
        run_id="results",
        order_id=default_res.assignments[0].request_id,
        orders_df=scen_orders,
        volunteers_df=scen_vols,
        scenario_cfg=default_cfg,
        result=default_res,
        slot_matrix=slot_mat,
    )
    explain_ms = round((time.perf_counter() - t_exp) * 1000.0, 2)

    # 4. Held-out TEST_SEEDS (42..71) evaluations with fixed weights
    t_eval = time.perf_counter()
    baseline_summary, per_method_runs, upper_bounds = _run_test_baselines(base_orders, base_vols)
    win_rows, wilcoxon_rows = _run_win_counts_and_appendix(per_method_runs)
    pareto_curve = _run_test_urgency_curve(base_orders, base_vols)
    supply_rows = _run_supply_sensitivity_30seeds(base_orders, base_vols)
    shelf_rows = _run_shelf_life_30seeds(base_orders, base_vols)
    ablation_rows = _run_ablation_30seeds(base_orders, base_vols)
    idle_rows = _run_idle_slots_analysis(base_orders, base_vols)
    hourly_rows = _run_hourly_perishables_30seeds(base_orders, base_vols)
    eval_ms = round((time.perf_counter() - t_eval) * 1000.0, 2)

    scalability_rows = _run_scalability_experiment(base_orders, base_vols)

    tableau_dir = (
        REPO_ROOT / "docs" / "tableau" / "data"
        if out_dir.resolve() == DEFAULT_RESULTS_DIR.resolve()
        else out_dir / "tableau"
    )
    t_export = time.perf_counter()
    _ = export_tableau_csvs(tableau_dir)
    export_ms = round((time.perf_counter() - t_export) * 1000.0, 2)

    # 5. Populate deterministic numbers.json (NO Cohen's d, includes git_describe)
    numbers: dict[str, dict[str, Any]] = {}
    sid = default_cfg.scenario_id

    _add_number(numbers, "dataset.orders.total", int(len(base_orders)), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.orders.perishable_count", int(base_orders["perishable"].sum()), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.orders.non_perishable_count", int((~base_orders["perishable"]).sum()), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.orders.perishable_pct", round(float(base_orders["perishable"].mean() * 100.0), 2), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.volunteers.total", int(len(base_vols)), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.volunteers.available_slots_30m", int(default_kpis.available_slots), "dataset_description", [], sid, git_commit, git_describe)

    # Tuning numbers (TUNING_SEEDS = 100..129)
    _add_number(numbers, "tuning.chosen_urgency_weight", tuning_report["chosen_urgency_weight"], "urgency_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
    for k, wval in DEFAULT_WEIGHTS.items():
        _add_number(numbers, f"tuning.chosen_weights.{k}", round(float(wval), 4), "urgency_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
    for cand in tuning_report["candidates"]:
        utag = f"u{int(round(cand['urgency_weight'] * 100)):02d}"
        _add_number(numbers, f"tuning.{utag}.mean_spoiled", cand["mean_perishable_spoiled_count"], "urgency_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
        _add_number(numbers, f"tuning.{utag}.mean_volunteer_km", cand["mean_volunteer_km"], "urgency_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)

    # 30-test-seed baseline numbers
    for m in TABLE_METHODS:
        for kpi_key, st in baseline_summary[m].items():
            _add_number(numbers, f"baseline.{m}.{kpi_key}.mean", st["mean"], "test_baseline_comparison", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
            _add_number(numbers, f"baseline.{m}.{kpi_key}.ci_half_width", st["ci_half_width"], "test_baseline_comparison", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    # Win counts & paired differences
    for wrow in win_rows:
        opp = wrow["Opponent"]
        kkey = wrow["kpi_key"]
        _add_number(numbers, f"win_count.slot_lsa_vs_{opp}.{kkey}.wins", wrow["wins"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"win_count.slot_lsa_vs_{opp}.{kkey}.ties", wrow["ties"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"win_count.slot_lsa_vs_{opp}.{kkey}.losses", wrow["losses"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"win_count.slot_lsa_vs_{opp}.{kkey}.mean_diff", wrow["mean_diff"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"win_count.slot_lsa_vs_{opp}.{kkey}.ci_half_width", wrow["ci_half_width"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    # Appendix Wilcoxon numbers (explicitly excluding Cohen's d)
    for ax in wilcoxon_rows:
        tag = ax["comparison"].replace("slot_lsa - ", "")
        kkey = ax["kpi"]
        _add_number(numbers, f"appendix_wilcoxon.{tag}.{kkey}.p_value", ax["p_value"], "appendix_wilcoxon", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"appendix_wilcoxon.{tag}.{kkey}.rank_biserial_r", ax["rank_biserial_r"], "appendix_wilcoxon", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    # Supply, shelf-life, ablation, idle slots, hourly, scalability
    for sr in supply_rows:
        if sr["method"] in ("slot_lsa", "slot_lsa_untuned", "priority_greedy", "edf_basic", "perishable_upper_bound"):
            sm = sr["slot_minutes"]
            meth = sr["method"]
            _add_number(numbers, f"supply.{sm}m.{meth}.perishable_pct_of_bound", sr["perishable_pct_of_bound"]["mean"], "supply_sensitivity", TEST_SEED_LIST, f"slot_{sm}m", git_commit, git_describe)
            _add_number(numbers, f"supply.{sm}m.{meth}.perishable_spoiled_mean", sr["perishable_spoiled_count"]["mean"], "supply_sensitivity", TEST_SEED_LIST, f"slot_{sm}m", git_commit, git_describe)
            if sr["mean_volunteer_km"] is not None:
                _add_number(numbers, f"supply.{sm}m.{meth}.mean_volunteer_km", sr["mean_volunteer_km"]["mean"], "supply_sensitivity", TEST_SEED_LIST, f"slot_{sm}m", git_commit, git_describe)

    for sh in shelf_rows:
        mtag = str(sh["multiplier"]).replace(".", "_")
        meth = sh["method"]
        _add_number(numbers, f"shelf_life.x{mtag}.{meth}.perishable_pct_of_bound.mean", sh["perishable_pct_of_bound"]["mean"], "shelf_life_sensitivity", TEST_SEED_LIST, f"shelf_x{mtag}", git_commit, git_describe)
        _add_number(numbers, f"shelf_life.x{mtag}.{meth}.perishable_spoiled_count.mean", sh["perishable_spoiled_count"]["mean"], "shelf_life_sensitivity", TEST_SEED_LIST, f"shelf_x{mtag}", git_commit, git_describe)

    for ab in ablation_rows:
        vn = ab["variant"]
        _add_number(numbers, f"ablation.{vn}.perishable_spoiled_count.mean", ab["perishable_spoiled_count"]["mean"], "weight_ablation", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"ablation.{vn}.mean_volunteer_km.mean", ab["mean_volunteer_km"]["mean"], "weight_ablation", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    for ir in idle_rows:
        stag = ir["slot_window"].replace(":", "").replace("-", "_")
        _add_number(numbers, f"idle_slots.s{stag}.avail", ir["volunteers_available"], "idle_slots", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"idle_slots.s{stag}.idle_mean", ir["idle_slots_mean"], "idle_slots", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    for scrow in scalability_rows:
        n_ord = scrow["n_orders"]
        _add_number(numbers, f"scalability.n{n_ord}.feasible_edges", scrow["feasible_edges"], "scalability_synthetic", [42], sid, git_commit, git_describe)
        _add_number(numbers, f"scalability.n{n_ord}.served_orders", scrow["served_orders"], "scalability_synthetic", [42], sid, git_commit, git_describe)

    (out_dir / "numbers.json").write_text(
        json.dumps(numbers, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # 6. Build DataFrames & write CSV/MD/LaTeX bundles
    dataset_df = pd.DataFrame(
        [
            {"Entity": "Orders (Total)", "Value": len(base_orders), "Details": "0 dropped; Pittsburgh FoodGo CSV", "Provenance": "Real"},
            {"Entity": "Orders (Perishable)", "Value": f"{int(base_orders['perishable'].sum())} ({base_orders['perishable'].mean()*100:.1f}%)", "Details": "Raw window 09:00-17:00 for all rows", "Provenance": "Real"},
            {"Entity": "Orders (Non-Perishable)", "Value": f"{int((~base_orders['perishable']).sum())} ({(~base_orders['perishable']).mean()*100:.1f}%)", "Details": "Raw window 09:00-17:00 for all rows", "Provenance": "Real"},
            {"Entity": "Volunteers (Total)", "Value": len(base_vols), "Details": "3 shift patterns: 08-12, 11-15, 14-18", "Provenance": "Real"},
            {"Entity": "Available 30m Volunteer-Slots", "Value": default_kpis.available_slots, "Details": "Across 16 discrete slots (09:00-17:00)", "Provenance": "Real shifts / Slot grid"},
        ]
    )
    _write_table_bundle(dataset_df, tables_dir, "dataset_description", "FoodGo Cleaned Dataset Summary")

    scen_df = pd.DataFrame(
        [
            {"Parameter": "mode", "Value": default_cfg.mode, "Provenance": "Simulated"},
            {"Parameter": "tuning_seeds", "Value": "100..129 (30 disjoint seeds)", "Provenance": "Simulated"},
            {"Parameter": "test_seeds", "Value": "42..71 (30 held-out seeds)", "Provenance": "Simulated"},
            {"Parameter": "day_window", "Value": "09:00-17:00 (30m slots)", "Provenance": "Real / Config"},
            {"Parameter": "ready_window", "Value": "09:00-15:00 (15m step)", "Provenance": "Simulated"},
            {"Parameter": "shelf_life_choices_min", "Value": "90, 120, 180, 240 (probs 0.25, 0.35, 0.25, 0.15)", "Provenance": "Simulated"},
            {"Parameter": "use_end_location", "Value": str(default_cfg.use_end_location), "Provenance": "Config"},
            {"Parameter": "untuned_weights", "Value": "D=0.35, F=0.25, C=0.20, U=0.20", "Provenance": "Config (slot_lsa_untuned)"},
            {"Parameter": "tuned_default_weights", "Value": f"D={DEFAULT_WEIGHTS['distance']:.4f}, F={DEFAULT_WEIGHTS['freshness']:.4f}, C={DEFAULT_WEIGHTS['capacity']:.4f}, U={DEFAULT_WEIGHTS['urgency']:.2f}", "Provenance": "Tuned on TUNING_SEEDS"},
        ]
    )
    _write_table_bundle(scen_df, tables_dir, "scenario_parameters", "Scenario Configuration and Disjoint Seed Split")

    tuning_df = pd.DataFrame(
        [
            {
                "Urgency Weight": f"{c['urgency_weight']:.2f}",
                "Weights (D/F/C/U)": f"{c['weights']['distance']:.4f}/{c['weights']['freshness']:.4f}/{c['weights']['capacity']:.4f}/{c['weights']['urgency']:.2f}",
                "Spoiled": f"{c['mean_perishable_spoiled_count']:.2f} +/- {c['spoiled_ci_half_width']:.2f}",
                "Perish Saved %": f"{c['mean_perishable_served_pct']:.2f} +/- {c['saved_pct_ci_half_width']:.2f}",
                "Vol km": f"{c['mean_volunteer_km']:.2f} +/- {c['km_ci_half_width']:.2f}",
                "Freshness": f"{c['mean_freshness_at_pickup']:.3f} +/- {c['freshness_ci_half_width']:.3f}",
                "Selected": "YES" if c["selected"] else "",
            }
            for c in tuning_report["candidates"]
        ]
    )
    _write_table_bundle(tuning_df, tables_dir, "tuning", "Urgency Weight Tuning on TUNING_SEEDS (100..129)")

    def _fmt_ci(stat_map: dict[str, dict[str, float]], key: str, dec: int) -> str:
        if key not in stat_map:
            return "N/A"
        st = stat_map[key]
        return f"{st['mean']:.{dec}f} +/- {st['ci_half_width']:.{dec}f}"

    # Main comparison table explicitly drops served_pct, slot_utilisation, load_gini!
    baseline_df = pd.DataFrame(
        [
            {
                "Method": m,
                "Perish Saved %": _fmt_ci(baseline_summary[m], "perishable_served_pct", 2),
                "Pct of Bound %": _fmt_ci(baseline_summary[m], "perishable_pct_of_bound", 2),
                "Spoiled": _fmt_ci(baseline_summary[m], "perishable_spoiled_count", 2),
                "Freshness": _fmt_ci(baseline_summary[m], "mean_freshness_at_pickup", 3),
                "Wait P (m)": _fmt_ci(baseline_summary[m], "mean_wait_min_perishable", 1),
                "Wait NP (m)": _fmt_ci(baseline_summary[m], "mean_wait_min_non_perishable", 1),
                "Vol km": _fmt_ci(baseline_summary[m], "mean_volunteer_km", 2),
            }
            for m in TABLE_METHODS
        ]
    )
    _write_table_bundle(baseline_df, tables_dir, "baseline_comparison", "30-Test-Seed Comparison (Mean +/- 95% Student's t CI, Simulated)")

    win_df = pd.DataFrame(
        [
            {
                "Comparison": f"slot_lsa vs {r['Opponent']}",
                "Metric": r["Metric"],
                "Wins": r["Wins (of 30)"],
                "Ties": r["ties"],
                "Losses": r["losses"],
                "Paired Diff +/- 95% CI": r["Mean Diff +/- 95% CI"],
            }
            for r in win_rows
        ]
    )
    _write_table_bundle(win_df, tables_dir, "win_counts", "Per-Seed Win Counts and Paired Mean Differences on TEST_SEEDS (42..71)")

    appendix_df = pd.DataFrame(wilcoxon_rows)
    _write_table_bundle(appendix_df, tables_dir, "appendix_wilcoxon", "Appendix: Paired Wilcoxon Signed-Rank Tests Across 30 Simulation Replicates")

    supply_df = pd.DataFrame(
        [
            {
                "Slot (m)": r["slot_minutes"],
                "Avail Slots": r["available_slots"],
                "Method": r["method"],
                "Served %": "N/A" if r["served_pct"] is None else f"{r['served_pct']['mean']:.2f}",
                "Perish Saved %": f"{r['perishable_served_pct']['mean']:.2f} +/- {r['perishable_served_pct']['ci_half_width']:.2f}",
                "Pct of Bound %": f"{r['perishable_pct_of_bound']['mean']:.2f}",
                "Spoiled": f"{r['perishable_spoiled_count']['mean']:.2f} +/- {r['perishable_spoiled_count']['ci_half_width']:.2f}",
                "Vol km": "N/A" if r["mean_volunteer_km"] is None else f"{r['mean_volunteer_km']['mean']:.2f} +/- {r['mean_volunteer_km']['ci_half_width']:.2f}",
            }
            for r in supply_rows
        ]
    )
    _write_table_bundle(supply_df, tables_dir, "supply_sensitivity", "Supply Sensitivity Across Slot Duration on 30 TEST_SEEDS (Fixed Tuned Weights)")

    shelf_df = pd.DataFrame(
        [
            {
                "Multiplier": f"x{r['multiplier']}",
                "Shelf Lives (m)": r["shelf_life_choices_min"],
                "Method": r["method"],
                "Perish Saved %": f"{r['perishable_served_pct']['mean']:.2f} +/- {r['perishable_served_pct']['ci_half_width']:.2f}",
                "Pct of Bound %": f"{r['perishable_pct_of_bound']['mean']:.2f}",
                "Spoiled": f"{r['perishable_spoiled_count']['mean']:.2f} +/- {r['perishable_spoiled_count']['ci_half_width']:.2f}",
                "Vol km": "N/A" if r["mean_volunteer_km"] is None else f"{r['mean_volunteer_km']['mean']:.2f} +/- {r['mean_volunteer_km']['ci_half_width']:.2f}",
                "Freshness": "N/A" if r["mean_freshness_at_pickup"] is None else f"{r['mean_freshness_at_pickup']['mean']:.3f}",
            }
            for r in shelf_rows
        ]
    )
    _write_table_bundle(shelf_df, tables_dir, "shelf_life_sensitivity", "Shelf-Life Sensitivity Across 30 TEST_SEEDS (Fixed Tuned Weights)")

    ablation_df = pd.DataFrame(
        [
            {
                "Variant": a["variant"],
                "Weights (D/F/C/U)": f"{a['weights']['distance']:.4f}/{a['weights']['freshness']:.4f}/{a['weights']['capacity']:.4f}/{a['weights']['urgency']:.4f}",
                "Perish Saved %": f"{a['perishable_served_pct']['mean']:.2f} +/- {a['perishable_served_pct']['ci_half_width']:.2f}",
                "Spoiled": f"{a['perishable_spoiled_count']['mean']:.2f} +/- {a['perishable_spoiled_count']['ci_half_width']:.2f}",
                "Vol km": f"{a['mean_volunteer_km']['mean']:.2f} +/- {a['mean_volunteer_km']['ci_half_width']:.2f}",
                "Delta Spoiled": f"{a['delta_spoiled']['mean']:+.2f} +/- {a['delta_spoiled']['ci_half_width']:.2f}",
                "Delta Vol km": f"{a['delta_km']['mean']:+.2f} +/- {a['delta_km']['ci_half_width']:.2f}",
            }
            for a in ablation_rows
        ]
    )
    _write_table_bundle(ablation_df, tables_dir, "weight_ablation", "Weight Ablation Across 30 TEST_SEEDS (Fixed Tuned Weights Base)")

    idle_df = pd.DataFrame(idle_rows)
    _write_table_bundle(idle_df, tables_dir, "idle_slots", "Slot-by-Slot Volunteers Available vs. Orders Ready and Idle Slots (30 TEST_SEEDS)")

    hourly_df = pd.DataFrame(hourly_rows)
    _write_table_bundle(hourly_df, tables_dir, "hourly_perishables", "Perishable Orders Ready vs. Served by Hour Across 30 TEST_SEEDS")

    scalability_df = pd.DataFrame(scalability_rows)
    _write_table_bundle(scalability_df, tables_dir, "scalability", "Synthetic Scalability Benchmark (Jittered Replication, Fixed Tuned Weights)")

    runtime_df = pd.DataFrame(
        [
            {"Stage": "Cleaning pipeline (500 orders, 50 volunteers)", "Duration_ms": clean_ms},
            {"Stage": "Urgency tuning (9 candidates x 30 TUNING_SEEDS)", "Duration_ms": tune_ms},
            {"Stage": "Exact slot_lsa solve (N=500, V=50)", "Duration_ms": default_solve_ms},
            {"Stage": "Order explanation (3 counterfactual re-solves)", "Duration_ms": explain_ms},
            {"Stage": "Full 30-seed test evaluation suite", "Duration_ms": eval_ms},
            {"Stage": "Tableau CSV export (8 CSVs)", "Duration_ms": export_ms},
            {"Stage": "Scalability N=5000 (synthetic)", "Duration_ms": scalability_rows[-1]["solve_time_ms"]},
        ]
    )
    _write_table_bundle(runtime_df, tables_dir, "runtime", "Observed Pipeline and Solver Runtimes")

    total_script_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    # 7. Figures
    _plot_figures(
        figures_dir=figures_dir,
        baseline_summary=baseline_summary,
        per_method_runs=per_method_runs,
        pareto_curve=pareto_curve,
        supply_rows=supply_rows,
        scen_orders=scen_orders,
        scen_vols=scen_vols,
        default_res=default_res,
        scalability_rows=scalability_rows,
    )

    # 8. Write RESULTS.md (closed code fences guaranteed)
    invariant_served = baseline_summary["slot_lsa"]["served_pct"]
    invariant_util = baseline_summary["slot_lsa"]["slot_utilisation"]
    invariant_gini = baseline_summary["slot_lsa"]["load_gini"]
    ub_summary = baseline_summary["perishable_upper_bound"]

    results_md = f"""# ServeBeforeSpoil Reproducible Results

- **Git provenance:** `{git_describe}` (commit `{git_commit}`)
- **Default Scenario ID:** `{sid}` (`mode="simulated"`, `slot_minutes=30`, `use_end_location=True`)
- **Seed Split:** Disjoint `TUNING_SEEDS = 100..129` (`30` seeds) for weight selection; `TEST_SEEDS = 42..71` (`30` held-out seeds) for evaluation.
- **Tuned `DEFAULT_WEIGHTS`:** `distance={DEFAULT_WEIGHTS['distance']:.4f}`, `freshness={DEFAULT_WEIGHTS['freshness']:.4f}`, `capacity={DEFAULT_WEIGHTS['capacity']:.4f}`, `urgency={DEFAULT_WEIGHTS['urgency']:.2f}`
- **Provenance:** Every deterministic scalar cited here is stored in `docs/results/numbers.json` with experiment name, seeds, `scenario_id`, `git_commit`, and `git_describe`.

---

## 1. Dataset Description
{_df_to_markdown(dataset_df)}

## 2. Scenario Configuration & Seed Split
{_df_to_markdown(scen_df)}

## 3. Urgency Weight Tuning on `TUNING_SEEDS` (`100..129`)
Selection rule fixed before running on test seeds: choose minimum mean `perishable_spoiled_count`, then among candidates within `0.5` spoiled of that minimum, pick the lowest `mean_volunteer_km`.

{_df_to_markdown(tuning_df)}

## 4. Test-Seed Comparison (`TEST_SEEDS = 42..71`, Mean +/- 95% Student's *t* CI)
**Omitted invariant KPIs note:** `served_pct` (`{invariant_served['mean']:.2f} +/- {invariant_served['ci_half_width']:.2f}%`), `slot_utilisation` (`{invariant_util['mean']:.3f} +/- {invariant_util['ci_half_width']:.3f}`), and `load_gini` (`{invariant_gini['mean']:.4f} +/- {invariant_gini['ci_half_width']:.4f}`) are identical across every full-day policy by construction because demand (`500` orders) far exceeds post-09:30 volunteer capacity (`332` fixed slots across `50` volunteers), saturating all shifts after the first slot. The feasibility upper bound `perishable_upper_bound` shows at most `{ub_summary['perishables_served']['mean']:.2f} +/- {ub_summary['perishables_served']['ci_half_width']:.2f}` of `89` perishables (`{ub_summary['perishable_served_pct']['mean']:.2f}%`) can be served under slot/shift/capacity feasibility.

Why `edf_basic` matches `fifo` distance (`~100 km/vol`): all `411` non-perishable orders share `spoil_deadline = 17:00`, so breaking equal-deadline ties by `(ready_time, request_id)` dispatches non-perishables in an order uncorrelated with distance; `priority_greedy` fixes this by dispatching remaining non-perishables with global nearest-pair greedy.

{_df_to_markdown(baseline_df)}

## 5. Per-Seed Win Counts & Paired Mean Differences (`TEST_SEEDS = 42..71`)
{_df_to_markdown(win_df)}

## 6. Supply Sensitivity Across Slot Durations (`15m..60m`, `TEST_SEEDS = 42..71`, Fixed Tuned Weights)
{_df_to_markdown(supply_df)}

## 7. Shelf-Life Sensitivity (`x0.5, x1.0, x1.5`, `TEST_SEEDS = 42..71`, Fixed Tuned Weights)
{_df_to_markdown(shelf_df)}

## 8. Weight Ablation (`TEST_SEEDS = 42..71`, Fixed Tuned Weights Base)
{_df_to_markdown(ablation_df)}

## 9. Slot-by-Slot Demand-Starved Idle Slots (`TEST_SEEDS = 42..71`)
Early `09:00-09:30` volunteer capacity exceeds initially ready orders (`19-20` orders on average vs. `22` available shifts), leaving the only idle slots of the day (`~2-3` slots). From `09:30` onward, cumulative ready orders strictly exceed available volunteer-slots.

{_df_to_markdown(idle_df)}

## 10. Perishable Orders Ready vs. Served by Hour (`TEST_SEEDS = 42..71`)
{_df_to_markdown(hourly_df)}

## 11. Synthetic Scalability (Jittered Replication, Tuned Weights)
{_df_to_markdown(scalability_df)}

## 12. Observed Runtime Breakdown
{_df_to_markdown(runtime_df)}

---

## 13. Figures

- `figures/fig1_baseline_comparison.png` (`.svg`): 30-test-seed mean and 95% CI bars for perishables saved (%) and volunteer route distance (km) across all methods and `lexi_reference`.
- `figures/fig2_pareto_tradeoff.png` (`.svg`): 30-test-seed Pareto trade-off between mean volunteer distance (km) and spoiled perishable count with 95% x/y CIs per method plus the `slot_lsa` urgency sweep curve and highlighted tuned point (`w_u=0.45`).
- `figures/fig3_supply_sensitivity.png` (`.svg`): 30-test-seed perishables saved (%) across slot durations (`15m–60m`) at fixed tuned weights.
- `figures/fig4_paired_differences.png` (`.svg`): Per-seed differences (`slot_lsa` tuned minus `priority_greedy`) across `TEST_SEEDS` (`42..71`).
- `figures/fig5_dispatch_timeline.png` (`.svg`): Tuned `slot_lsa` volunteer shift-by-slot schedule on seed `42`.
- `figures/fig6_scalability.png` (`.svg`): Log-log runtime scaling across synthetic order counts `N` in `{{500, 1000, 2000, 5000}}`.
- `figures/fig7_pct_upper_bound.png` (`.svg`): 30-test-seed perishables saved expressed as percentage of `perishable_upper_bound` with 95% CI bars.
- `figures/fig8_map_screenshot.png`: Dashboard map view.
- `figures/fig9_explain_panel_screenshot.png`: Counterfactual order explanation panel.

---

## Appendix: Paired Wilcoxon Signed-Rank Tests (`TEST_SEEDS = 42..71`)
*Statistical scope note: The 30 test seeds are Monte Carlo simulation replicates over the same 500 Pittsburgh FoodGo orders and 50 volunteers. Small p-values reflect simulation replication count for the fixed instance rather than real-world out-of-sample generalisation.*

{_df_to_markdown(appendix_df)}

---

## Reproduction Commands

```bash
make setup
make results
```
"""
    (out_dir / "RESULTS.md").write_text(results_md, encoding="utf-8")

    return {
        "numbers_count": len(numbers),
        "runtime_ms": total_script_ms,
        "clean_orders": clean_report["orders"]["clean_count"],
        "out_dir": str(out_dir),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate deterministic paper numbers, tables, figures, and RESULTS.md."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Destination directory (default: docs/results).",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow running on a dirty git tree (records '-dirty' in provenance; omitted by `make results`).",
    )
    args = parser.parse_args(argv)
    summary = generate_all_results(args.out, allow_dirty=args.allow_dirty)
    print(
        f"Generated {summary['numbers_count']} numbers, tables, figures, and RESULTS.md "
        f"in {summary['out_dir']} ({summary['runtime_ms'] / 1000.0:.2f}s)"
    )


if __name__ == "__main__":
    main()

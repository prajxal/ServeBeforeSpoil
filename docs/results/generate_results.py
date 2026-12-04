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

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engine.assignment import solve_slot_assignment  # noqa: E402
from app.engine.cleaning import load_clean_data, run_cleaning_pipeline  # noqa: E402
from app.engine.evaluation import (  # noqa: E402
    BENCHMARK_METHODS,
    EQUITY_METHODS,
    METHOD_CONFIGS,
    SOLVABLE_BENCHMARK_METHODS,
    compute_evaluation_kpis,
    eval_benchmark_method,
    method_configs_table_rows,
    run_ablation_experiment,
    run_baseline_experiment,
    run_baseline_policy,
    run_coverage_equity_analysis,
    run_freshness_tuning,
    run_idle_slots_analysis,
    run_secondary_criteria_sensitivity_experiment,
    run_shelf_life_sensitivity_experiment,
    run_supply_sensitivity_experiment,
    run_urgency_sweep_experiment,
    run_urgency_tuning,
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
    SOFT_TUNED_WEIGHTS,
    STRICT_BALANCED_WEIGHTS,
    STRICT_DEFAULT_WEIGHTS,
    STRICT_SHORTEST_WEIGHTS,
    compute_slot_score_matrix,
)

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent
SCREENSHOTS_DIR = REPO_ROOT / "docs" / "screenshots"
TEST_SEED_LIST = list(TEST_SEEDS)
TUNING_SEED_LIST = list(TUNING_SEEDS)

TABLE_METHODS: tuple[str, ...] = BENCHMARK_METHODS
POLICY_METHODS_FOR_PLOT: tuple[str, ...] = SOLVABLE_BENCHMARK_METHODS

PALETTE = {
    "slot_lsa_strict": "#0072B2",
    "slot_lsa_strict_shortest": "#06B6D4",
    "slot_lsa_strict_balanced": "#1D4ED8",
    "slot_lsa_soft": "#56B4E9",
    "slot_lsa_untuned": "#94A3B8",
    "priority_greedy": "#009E73",
    "edf_basic": "#D55E00",
    "rounds_hungarian": "#CC79A7",
    "rounds_hungarian_soft": "#8B5CF6",
    "nearest_greedy": "#2B8A3E",
    "fifo": "#E69F00",
    "random": "#64748B",
    "pure_distance_optimum": "#0F172A",
    "perishable_upper_bound": "#334155",
}

POLICY_LABELS = {
    "slot_lsa_strict": "slot_lsa_strict",
    "slot_lsa_strict_shortest": "slot_lsa_strict_short",
    "slot_lsa_strict_balanced": "slot_lsa_strict_bal",
    "slot_lsa_soft": "slot_lsa_soft (Urg 0.45)",
    "slot_lsa_untuned": "slot_lsa_untuned",
    "priority_greedy": "priority_greedy",
    "edf_basic": "edf_basic",
    "rounds_hungarian": "rounds_hungarian",
    "rounds_hungarian_soft": "rounds_hungarian_soft",
    "nearest_greedy": "nearest_greedy",
    "fifo": "fifo",
    "random": "random",
    "pure_distance_optimum": "pure_dist_opt",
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


def _run_paired_seed_diffs_and_hourly(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> tuple[list[dict[str, float]], list[dict[str, Any]]]:
    """Compute per-seed strict vs priority_greedy diffs (fig4) and hourly perishables."""
    hours = range(9, 17)
    stats_by_h: dict[int, dict[str, list[float]]] = {
        h: {"ready": [], "slot_lsa_strict": [], "priority_greedy": [], "edf_basic": []}
        for h in hours
    }
    paired_diffs: list[dict[str, float]] = []

    for seed in TEST_SEED_LIST:
        cfg = ScenarioConfig(mode="simulated", seed=seed)
        so, sv = build_scenario(base_orders, base_vols, cfg)
        res_strict = solve_slot_assignment(
            sv,
            so,
            weights=dict(METHOD_CONFIGS["slot_lsa_strict"].weights or STRICT_DEFAULT_WEIGHTS),
            scenario_cfg=cfg,
            priority_mode="strict",
        )
        res_pg = run_baseline_policy(
            "priority_greedy",
            sv,
            so,
            cfg=cfg,
            weights=dict(METHOD_CONFIGS["priority_greedy"].weights or STRICT_SHORTEST_WEIGHTS),
        )
        res_edf = run_baseline_policy(
            "edf_basic",
            sv,
            so,
            cfg=cfg,
            weights=dict(METHOD_CONFIGS["edf_basic"].weights or STRICT_SHORTEST_WEIGHTS),
        )

        k_strict = compute_evaluation_kpis(res_strict, so, sv, cfg=cfg)
        k_pg = compute_evaluation_kpis(res_pg, so, sv, cfg=cfg)
        paired_diffs.append(
            {
                "seed": float(seed),
                "delta_perishable_pct": k_strict.perishable_served_pct - k_pg.perishable_served_pct,
                "delta_mean_km": k_strict.mean_volunteer_km - k_pg.mean_volunteer_km,
            }
        )

        perish_df = so[so["perishable"]]
        ready_hour_by_req = {
            int(r.request_id): r.ready_time.hour for r in perish_df.itertuples(index=False)
        }
        served_sets = {
            "slot_lsa_strict": {a.request_id for a in res_strict.assignments},
            "priority_greedy": {a.request_id for a in res_pg.assignments},
            "edf_basic": {a.request_id for a in res_edf.assignments},
        }
        for h in hours:
            h_reqs = [req for req, hr in ready_hour_by_req.items() if hr == h]
            stats_by_h[h]["ready"].append(float(len(h_reqs)))
            for m, sset in served_sets.items():
                stats_by_h[h][m].append(float(sum(1 for req in h_reqs if req in sset)))

    hourly_rows: list[dict[str, Any]] = []
    for h in hours:
        r_mean = float(np.mean(stats_by_h[h]["ready"]))
        lsa_mean = float(np.mean(stats_by_h[h]["slot_lsa_strict"]))
        pg_mean = float(np.mean(stats_by_h[h]["priority_greedy"]))
        edf_mean = float(np.mean(stats_by_h[h]["edf_basic"]))
        hourly_rows.append(
            {
                "hour_window": f"{h:02d}:00-{h + 1:02d}:00",
                "perishable_ready_mean": round(r_mean, 2),
                "slot_lsa_strict_served_mean": round(lsa_mean, 2),
                "slot_lsa_strict_saved_pct": round(lsa_mean / r_mean * 100.0, 2)
                if r_mean > 0
                else 0.0,
                "priority_greedy_served_mean": round(pg_mean, 2),
                "priority_greedy_saved_pct": round(pg_mean / r_mean * 100.0, 2)
                if r_mean > 0
                else 0.0,
                "edf_basic_served_mean": round(edf_mean, 2),
                "edf_basic_saved_pct": round(edf_mean / r_mean * 100.0, 2) if r_mean > 0 else 0.0,
            }
        )
    return paired_diffs, hourly_rows


def _run_scalability_experiment(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Synthetic coordinate-jittered scaling benchmark N in {500, 1000, 2000, 5000} in strict mode."""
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
            scen_v,
            scen_o,
            weights=STRICT_DEFAULT_WEIGHTS,
            scenario_cfg=cfg,
            priority_mode="strict",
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
    paired_diffs: list[dict[str, float]],
    sweep_report: dict[str, Any],
    supply_rows: list[dict[str, Any]],
    secondary_report: dict[str, Any],
    coverage_report: dict[str, Any],
    scen_orders: pd.DataFrame,
    scen_vols: pd.DataFrame,
    default_res: Any,
    scalability_rows: list[dict[str, Any]],
) -> None:
    plt.rcParams.update(
        {"font.size": 9.5, "axes.labelsize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5}
    )

    # Fig 1: Baseline comparison across all 13 solvable methods (30 TEST_SEEDS, 95% CI)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0))
    x = np.arange(len(POLICY_METHODS_FOR_PLOT))
    colors = [PALETTE[m] for m in POLICY_METHODS_FOR_PLOT]
    labels = [POLICY_LABELS[m] for m in POLICY_METHODS_FOR_PLOT]

    p_means = [
        baseline_summary[m]["perishable_served_pct"]["mean"] for m in POLICY_METHODS_FOR_PLOT
    ]
    p_cis = [
        baseline_summary[m]["perishable_served_pct"]["ci_half_width"]
        for m in POLICY_METHODS_FOR_PLOT
    ]
    ax1.bar(x, p_means, yerr=p_cis, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_ylabel("Perishables Saved (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=36, ha="right")
    ax1.set_ylim(0, 110)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    km_means = [
        baseline_summary[m]["mean_volunteer_km"]["mean"] for m in POLICY_METHODS_FOR_PLOT
    ]
    km_cis = [
        baseline_summary[m]["mean_volunteer_km"]["ci_half_width"]
        for m in POLICY_METHODS_FOR_PLOT
    ]
    ax2.bar(x, km_means, yerr=km_cis, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_ylabel("Mean Route Distance per Volunteer (km)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=36, ha="right")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig1_baseline_comparison")

    # Fig 2: 30-Test-Seed Pareto Figure (spoiled vs volunteer km + balanced urgency sweep + floor)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    c_kms = [pt["mean_volunteer_km"] for pt in sweep_report["points"]]
    c_sp = [pt["perishable_spoiled_count"] for pt in sweep_report["points"]]
    ax.plot(
        c_kms,
        c_sp,
        "--",
        color="#94a3b8",
        linewidth=1.5,
        label="Balanced-mode urgency sweep (0.0 -> 1.0)",
    )

    for pt in sweep_report["points"]:
        if pt["urgency_weight"] in (0.0, 0.3, 1.0):
            ax.scatter(
                [pt["mean_volunteer_km"]],
                [pt["perishable_spoiled_count"]],
                color="#64748b",
                s=22,
                zorder=3,
            )
            xy_off = (
                (6, -11)
                if pt["urgency_weight"] == 0.0
                else ((10, 2) if pt["urgency_weight"] == 0.3 else (-10, 6))
            )
            ax.annotate(
                f"w_u={pt['urgency_weight']:.1f}",
                (pt["mean_volunteer_km"], pt["perishable_spoiled_count"]),
                textcoords="offset points",
                xytext=xy_off,
                fontsize=7.5,
                color="#475569",
            )

    offsets = {
        "slot_lsa_strict": (-34, 24),
        "slot_lsa_strict_shortest": (-14, -22),
        "slot_lsa_strict_balanced": (28, 30),
        "slot_lsa_soft": (22, 10),
        "slot_lsa_untuned": (8, 4),
        "priority_greedy": (-6, 36),
        "edf_basic": (8, 5),
        "rounds_hungarian": (14, 14),
        "rounds_hungarian_soft": (26, -16),
        "nearest_greedy": (12, -8),
        "fifo": (-28, -12),
        "random": (-36, 6),
        "pure_distance_optimum": (8, -18),
    }
    arrow_methods = {
        "slot_lsa_strict",
        "slot_lsa_strict_shortest",
        "slot_lsa_strict_balanced",
        "slot_lsa_soft",
        "priority_greedy",
        "pure_distance_optimum",
        "rounds_hungarian",
        "rounds_hungarian_soft",
    }
    markers = {
        "slot_lsa_strict": ("*", 13, 8),
        "slot_lsa_strict_shortest": ("D", 7, 7),
        "slot_lsa_strict_balanced": ("^", 8, 6),
        "slot_lsa_soft": ("o", 7, 5),
        "pure_distance_optimum": ("s", 7, 5),
    }
    for m in POLICY_METHODS_FOR_PLOT:
        km_s = baseline_summary[m]["mean_volunteer_km"]
        sp_s = baseline_summary[m]["perishable_spoiled_count"]
        marker, msize, zord = markers.get(m, ("o", 6, 4))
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
            zorder=zord,
        )
        dx, dy = offsets.get(m, (5, 4))
        ax.annotate(
            POLICY_LABELS[m],
            (km_s["mean"], sp_s["mean"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.5,
            fontweight="bold" if m == "slot_lsa_strict" else "normal",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.7}
            if m in arrow_methods
            else None,
        )

    ax.set_xlabel("Mean Route Distance per Volunteer (km)")
    ax.set_ylabel("Mean Spoiled Perishable Orders (count)")
    ax.set_ylim(-6.0, 52)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig2_pareto_tradeoff")

    # Fig 3: 30-seed Supply sensitivity lines
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    slot_mins = sorted({r["slot_minutes"] for r in supply_rows})
    supply_methods = (
        "slot_lsa_strict",
        "slot_lsa_strict_shortest",
        "slot_lsa_soft",
        "slot_lsa_untuned",
        "priority_greedy",
        "edf_basic",
        "rounds_hungarian",
        "rounds_hungarian_soft",
        "nearest_greedy",
        "fifo",
    )
    for m in supply_methods:
        vals = [
            next(
                r["methods"][m]["perishable_served_pct"]["mean"]
                for r in supply_rows
                if r["slot_minutes"] == sm
            )
            for sm in slot_mins
        ]
        lw = 2.5 if m == "slot_lsa_strict" else 1.5
        ax.plot(
            slot_mins,
            vals,
            "-o",
            color=PALETTE[m],
            linewidth=lw,
            markersize=4.5,
            label=POLICY_LABELS[m],
        )
    ax.set_xlabel("Dispatch Slot Duration (minutes)")
    ax.set_ylabel("Perishables Saved (%)")
    ax.set_xticks(slot_mins)
    ax.set_ylim(0, 108)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(ncol=2, frameon=True, fontsize=7.6)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig3_supply_sensitivity")

    # Fig 4: Per-seed paired differences on TEST_SEEDS (slot_lsa_strict minus priority_greedy)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.4, 4.5), sharex=True, gridspec_kw={"hspace": 0.22}
    )
    seed_x = [int(d["seed"]) for d in paired_diffs]
    dp = [d["delta_perishable_pct"] for d in paired_diffs]
    dkm = [d["delta_mean_km"] for d in paired_diffs]

    ax1.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1)
    ax1.bar(seed_x, dp, color=PALETTE["priority_greedy"], alpha=0.85)
    ax1.set_ylabel("Delta Perish Saved (pp)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1)
    ax2.bar(seed_x, dkm, color=PALETTE["slot_lsa_strict"], alpha=0.85)
    ax2.set_ylabel("Delta Vol Dist (km)")
    ax2.set_xlabel("Simulated Test Seed (slot_lsa_strict minus priority_greedy)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig.savefig(
        figures_dir / "fig4_paired_differences.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        figures_dir / "fig4_paired_differences.svg", bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)

    # Fig 5: Dispatch timeline example (seed=42, strict default slot_lsa)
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
    ax.set_xticklabels(
        [slots[i][0].strftime("%H:%M") for i in range(0, len(slots), 2)],
        rotation=30,
        ha="right",
    )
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

    # Fig 6: Scalability (synthetic replicated orders, strict mode)
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    ns = [r["n_orders"] for r in scalability_rows]
    ms = [r["solve_time_ms"] for r in scalability_rows]
    ax.plot(ns, ms, "-o", color=PALETTE["slot_lsa_strict"], linewidth=2, markersize=6)
    for n_val, t_val in zip(ns, ms, strict=True):
        ax.annotate(
            f"{t_val:.0f} ms",
            (n_val, t_val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
        )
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
    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    bx = np.arange(len(POLICY_METHODS_FOR_PLOT))
    ub_means = [
        baseline_summary[m]["perishable_pct_of_bound"]["mean"] for m in POLICY_METHODS_FOR_PLOT
    ]
    ub_cis = [
        baseline_summary[m]["perishable_pct_of_bound"]["ci_half_width"]
        for m in POLICY_METHODS_FOR_PLOT
    ]
    ax.axhline(
        100.0,
        color="#0f172a",
        linestyle="--",
        linewidth=1.2,
        label="perishable_upper_bound (100%)",
    )
    ax.bar(bx, ub_means, yerr=ub_cis, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_ylabel("Perishables Saved (% of Feasibility Upper Bound)")
    ax.set_xticks(bx)
    ax.set_xticklabels(labels, rotation=36, ha="right")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", frameon=True, fontsize=8)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig7_pct_upper_bound")

    # Fig 10 (Part E): Secondary criteria price (km) vs benefit in strict mode (2 small panels)
    fig, (ax_f, ax_c) = plt.subplots(1, 2, figsize=(7.6, 3.4))

    f_rows = secondary_report["freshness"]
    fx = [r["delta_mean_km"]["mean"] for r in f_rows]
    fx_ci = [r["delta_mean_km"]["ci_half_width"] for r in f_rows]
    fy = [r["mean_freshness_at_pickup"]["mean"] for r in f_rows]
    fy_ci = [r["mean_freshness_at_pickup"]["ci_half_width"] for r in f_rows]
    ax_f.errorbar(fx, fy, xerr=fx_ci, yerr=fy_ci, fmt="-o", color="#009E73", capsize=3, lw=2)
    for r, xv, yv in zip(f_rows, fx, fy, strict=True):
        ax_f.annotate(
            f"w={r['weight']:.1f}",
            (xv, yv),
            textcoords="offset points",
            xytext=(4, -10 if r["weight"] == 0.4 else 5),
            fontsize=7.5,
        )
    ax_f.set_title("Freshness Weight (0.0 -> 0.4)")
    ax_f.set_xlabel("Price: +Delta Mean Volunteer km")
    ax_f.set_ylabel("Benefit: Mean Freshness at Pickup")
    ax_f.grid(True, linestyle=":", alpha=0.5)

    c_rows = secondary_report["capacity"]
    cx = [r["delta_mean_km"]["mean"] for r in c_rows]
    cx_ci = [r["delta_mean_km"]["ci_half_width"] for r in c_rows]
    cy = [r["mean_capacity_utilisation"]["mean"] for r in c_rows]
    cy_ci = [r["mean_capacity_utilisation"]["ci_half_width"] for r in c_rows]
    ax_c.errorbar(cx, cy, xerr=cx_ci, yerr=cy_ci, fmt="-s", color="#CC79A7", capsize=3, lw=2)
    for r, xv, yv in zip(c_rows, cx, cy, strict=True):
        ax_c.annotate(
            f"w={r['weight']:.1f}",
            (xv, yv),
            textcoords="offset points",
            xytext=(4, -10 if r["weight"] == 0.4 else 5),
            fontsize=7.5,
        )
    ax_c.set_title("Capacity Weight (0.0 -> 0.4)")
    ax_c.set_xlabel("Price: +Delta Mean Volunteer km")
    ax_c.set_ylabel("Benefit: Mean Capacity Utilisation")
    ax_c.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig10_secondary_sensitivity")

    # Fig 11 (Task 9 Part D): Coverage & spatial equity over non-perishable orders (Q1..Q5)
    fig, (ax_q, ax_d) = plt.subplots(1, 2, figsize=(9.2, 4.0))
    cov_methods = tuple(coverage_report["methods"].keys())
    qx = np.arange(5)
    bar_w = 0.19
    q_labels = [b["label"] for b in coverage_report["quintile_bins"]]
    for idx, meth in enumerate(cov_methods):
        m_stats = coverage_report["methods"][meth]
        means = [m_stats[f"q{q}_pct"]["mean"] for q in range(1, 6)]
        cis = [m_stats[f"q{q}_pct"]["ci_half_width"] for q in range(1, 6)]
        offset = (idx - (len(cov_methods) - 1) / 2.0) * bar_w
        ax_q.bar(
            qx + offset,
            means,
            width=bar_w,
            yerr=cis,
            capsize=2.5,
            color=PALETTE[meth],
            edgecolor="#1e293b",
            linewidth=0.5,
            label=POLICY_LABELS[meth],
        )
    ax_q.set_ylabel("Non-Perishable Orders Served (%)")
    ax_q.set_xlabel("Nearest-Volunteer Start Distance Quintile (N=411)")
    ax_q.set_xticks(qx)
    ax_q.set_xticklabels(q_labels, rotation=18, ha="right")
    ax_q.set_ylim(0, 108)
    ax_q.grid(axis="y", linestyle=":", alpha=0.5)
    ax_q.legend(fontsize=7.2, loc="lower left", frameon=True)

    dx = np.arange(len(cov_methods))
    w_d = 0.34
    served_kms = [coverage_report["methods"][m]["served_mean_nearest_km"]["mean"] for m in cov_methods]
    served_ci = [coverage_report["methods"][m]["served_mean_nearest_km"]["ci_half_width"] for m in cov_methods]
    unserved_kms = [coverage_report["methods"][m]["unserved_mean_nearest_km"]["mean"] for m in cov_methods]
    unserved_ci = [coverage_report["methods"][m]["unserved_mean_nearest_km"]["ci_half_width"] for m in cov_methods]
    ax_d.bar(
        dx - w_d / 2,
        served_kms,
        width=w_d,
        yerr=served_ci,
        capsize=3,
        color="#3b82f6",
        edgecolor="#1e293b",
        linewidth=0.5,
        label="Served Non-Perishables",
    )
    ax_d.bar(
        dx + w_d / 2,
        unserved_kms,
        width=w_d,
        yerr=unserved_ci,
        capsize=3,
        color="#dc2626",
        edgecolor="#1e293b",
        linewidth=0.5,
        label="Unserved Non-Perishables",
    )
    ax_d.set_ylabel("Mean Nearest-Volunteer Start Distance (km)")
    ax_d.set_xticks(dx)
    ax_d.set_xticklabels([POLICY_LABELS[m] for m in cov_methods], rotation=18, ha="right")
    ax_d.set_ylim(0, max(unserved_kms) * 1.28)
    ax_d.grid(axis="y", linestyle=":", alpha=0.5)
    ax_d.legend(fontsize=7.5, loc="upper left", frameon=True)

    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig11_coverage_equity")

    # Copy updated UI screenshots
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
    """Run all Task 8 strict/balanced evaluations from single-source functions and export artifacts."""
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

    # 2. Tuning on TUNING_SEEDS (100..129): strict freshness default (Part B) + retained soft urgency
    t_tune = time.perf_counter()
    freshness_tuning_report = run_freshness_tuning(
        base_orders, base_vols, seeds=TUNING_SEED_LIST
    )
    tuning_report = run_urgency_tuning(base_orders, base_vols, seeds=TUNING_SEED_LIST)
    tune_ms = round((time.perf_counter() - t_tune) * 1000.0, 2)
    assert (
        abs(float(freshness_tuning_report["chosen_freshness_weight"]) - STRICT_DEFAULT_WEIGHTS["freshness"])
        < 1e-6
    )
    assert abs(float(tuning_report["chosen_urgency_weight"]) - SOFT_TUNED_WEIGHTS["urgency"]) < 1e-6

    # 3. Default test scenario (seed=42, strict zero-tuning DEFAULT_WEIGHTS)
    default_cfg = ScenarioConfig(mode="simulated", seed=TEST_SEED_LIST[0])
    scen_orders, scen_vols = build_scenario(base_orders, base_vols, default_cfg)
    t_solve = time.perf_counter()
    default_res = solve_slot_assignment(
        scen_vols,
        scen_orders,
        weights=STRICT_DEFAULT_WEIGHTS,
        scenario_cfg=default_cfg,
        priority_mode="strict",
    )
    default_solve_ms = round((time.perf_counter() - t_solve) * 1000.0, 2)
    default_kpis = compute_evaluation_kpis(default_res, scen_orders, scen_vols, cfg=default_cfg)

    slot_mat = compute_slot_score_matrix(
        scen_vols, scen_orders, cfg=default_cfg, weights=STRICT_DEFAULT_WEIGHTS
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

    # 4. Canonical TEST_SEEDS (42..71) experiments from app.engine.evaluation
    t_eval = time.perf_counter()
    baseline_report = run_baseline_experiment(base_orders, base_vols, seeds=TEST_SEED_LIST)
    sweep_report = run_urgency_sweep_experiment(base_orders, base_vols, seeds=TEST_SEED_LIST)
    supply_report = run_supply_sensitivity_experiment(
        base_orders, base_vols, seeds=TEST_SEED_LIST
    )
    shelf_report = run_shelf_life_sensitivity_experiment(
        base_orders, base_vols, seeds=TEST_SEED_LIST
    )
    ablation_report = run_ablation_experiment(base_orders, base_vols, seeds=TEST_SEED_LIST)
    secondary_report = run_secondary_criteria_sensitivity_experiment(
        base_orders, base_vols, seeds=TEST_SEED_LIST
    )
    coverage_report = run_coverage_equity_analysis(
        base_orders, base_vols, seeds=TEST_SEED_LIST
    )
    idle_rows = run_idle_slots_analysis(base_orders, base_vols, seeds=TEST_SEED_LIST)
    paired_diffs, hourly_rows = _run_paired_seed_diffs_and_hourly(base_orders, base_vols)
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

    baseline_summary = baseline_report["methods"]
    comparisons = baseline_report["comparisons"]
    win_rows = comparisons["win_counts"]
    wilcoxon_rows = comparisons["wilcoxon"]
    price_of_priority = comparisons["price_of_priority"]
    heuristic_gap = comparisons["heuristic_gap"]
    supply_rows = supply_report["results"]
    shelf_rows = shelf_report["results"]
    ablation_rows = ablation_report["variants"]

    # 5. Deterministic numbers.json (NO wall-clock timings, includes git_describe)
    numbers: dict[str, dict[str, Any]] = {}
    sid = default_cfg.scenario_id

    _add_number(numbers, "dataset.orders.total", int(len(base_orders)), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.orders.perishable_count", int(base_orders["perishable"].sum()), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.orders.non_perishable_count", int((~base_orders["perishable"]).sum()), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.orders.perishable_pct", round(float(base_orders["perishable"].mean() * 100.0), 2), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.volunteers.total", int(len(base_vols)), "dataset_description", [], "raw_clean", git_commit, git_describe)
    _add_number(numbers, "dataset.volunteers.available_slots_30m", int(default_kpis.available_slots), "dataset_description", [], sid, git_commit, git_describe)

    for k, wval in DEFAULT_WEIGHTS.items():
        _add_number(numbers, f"strict_default.weights.{k}", round(float(wval), 4), "strict_default_config", [], sid, git_commit, git_describe)

    # Strict freshness default tuning numbers (TUNING_SEEDS = 100..129)
    _add_number(numbers, "freshness_tuning.chosen_freshness_weight", freshness_tuning_report["chosen_freshness_weight"], "freshness_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
    _add_number(numbers, "freshness_tuning.priority_greedy_mean_freshness", freshness_tuning_report["priority_greedy_mean_freshness"], "freshness_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
    _add_number(numbers, "freshness_tuning.threshold_factor", freshness_tuning_report["threshold_factor"], "freshness_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
    _add_number(numbers, "freshness_tuning.freshness_threshold", freshness_tuning_report["freshness_threshold"], "freshness_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
    for fc in freshness_tuning_report["candidates"]:
        ftag = f"f{int(round(fc['freshness_weight'] * 100)):02d}"
        _add_number(numbers, f"freshness_tuning.{ftag}.mean_freshness", fc["mean_freshness_at_pickup"], "freshness_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
        _add_number(numbers, f"freshness_tuning.{ftag}.mean_volunteer_km", fc["mean_volunteer_km"], "freshness_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
        _add_number(numbers, f"freshness_tuning.{ftag}.mean_spoiled", fc["mean_perishable_spoiled_count"], "freshness_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)

    # Retained soft-mode tuning numbers (TUNING_SEEDS = 100..129)
    _add_number(numbers, "tuning.chosen_urgency_weight", tuning_report["chosen_urgency_weight"], "urgency_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
    for k, wval in SOFT_TUNED_WEIGHTS.items():
        _add_number(numbers, f"tuning.chosen_weights.{k}", round(float(wval), 4), "urgency_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
    for cand in tuning_report["candidates"]:
        utag = f"u{int(round(cand['urgency_weight'] * 100)):02d}"
        _add_number(numbers, f"tuning.{utag}.mean_spoiled", cand["mean_perishable_spoiled_count"], "urgency_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)
        _add_number(numbers, f"tuning.{utag}.mean_volunteer_km", cand["mean_volunteer_km"], "urgency_tuning", TUNING_SEED_LIST, "tuning_seed_30", git_commit, git_describe)

    # 30-test-seed baseline numbers
    for m in TABLE_METHODS:
        for kpi_key, st in baseline_summary[m].items():
            if kpi_key == "solve_time_ms":
                continue
            _add_number(numbers, f"baseline.{m}.{kpi_key}.mean", st["mean"], "test_baseline_comparison", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
            _add_number(numbers, f"baseline.{m}.{kpi_key}.ci_half_width", st["ci_half_width"], "test_baseline_comparison", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    # Win counts, price of priority, and heuristic gap
    for wrow in win_rows:
        opp = wrow["opponent"]
        kkey = wrow["kpi_key"]
        _add_number(numbers, f"win_count.slot_lsa_strict_vs_{opp}.{kkey}.wins", wrow["wins"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"win_count.slot_lsa_strict_vs_{opp}.{kkey}.ties", wrow["ties"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"win_count.slot_lsa_strict_vs_{opp}.{kkey}.losses", wrow["losses"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"win_count.slot_lsa_strict_vs_{opp}.{kkey}.mean_diff", wrow["mean_diff"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"win_count.slot_lsa_strict_vs_{opp}.{kkey}.ci_half_width", wrow["ci_half_width"], "win_counts", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    _add_number(numbers, "price_of_priority.mean_volunteer_km.mean", price_of_priority["mean_volunteer_km"]["mean"], "price_of_priority", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
    _add_number(numbers, "price_of_priority.mean_volunteer_km.ci_half_width", price_of_priority["mean_volunteer_km"]["ci_half_width"], "price_of_priority", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
    _add_number(numbers, "price_of_priority.pct_above_floor.mean", price_of_priority["pct_above_floor"]["mean"], "price_of_priority", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
    _add_number(numbers, "price_of_priority.total_km.mean", price_of_priority["total_km"]["mean"], "price_of_priority", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    _add_number(numbers, "heuristic_gap.mean_volunteer_km.mean", heuristic_gap["mean_volunteer_km"]["mean"], "heuristic_gap", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
    _add_number(numbers, "heuristic_gap.mean_volunteer_km.ci_half_width", heuristic_gap["mean_volunteer_km"]["ci_half_width"], "heuristic_gap", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
    _add_number(numbers, "heuristic_gap.pct_reduction_vs_priority_greedy.mean", heuristic_gap["pct_reduction_vs_priority_greedy"]["mean"], "heuristic_gap", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
    _add_number(numbers, "heuristic_gap.total_km.mean", heuristic_gap["total_km"]["mean"], "heuristic_gap", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    for ax in wilcoxon_rows:
        tag = ax["comparison"].replace("slot_lsa_strict - ", "")
        kkey = ax["kpi"]
        _add_number(numbers, f"appendix_wilcoxon.{tag}.{kkey}.p_value", ax["p_value"], "appendix_wilcoxon", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"appendix_wilcoxon.{tag}.{kkey}.rank_biserial_r", ax["rank_biserial_r"], "appendix_wilcoxon", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    # Supply, shelf-life, ablation, secondary sensitivity, idle, scalability
    for sr in supply_rows:
        sm = sr["slot_minutes"]
        for meth, mstats in sr["methods"].items():
            _add_number(numbers, f"supply.{sm}m.{meth}.perishable_pct_of_bound", mstats["perishable_pct_of_bound"]["mean"], "supply_sensitivity", TEST_SEED_LIST, f"slot_{sm}m", git_commit, git_describe)
            _add_number(numbers, f"supply.{sm}m.{meth}.perishable_spoiled_mean", mstats["perishable_spoiled_count"]["mean"], "supply_sensitivity", TEST_SEED_LIST, f"slot_{sm}m", git_commit, git_describe)
            if "mean_volunteer_km" in mstats:
                _add_number(numbers, f"supply.{sm}m.{meth}.mean_volunteer_km", mstats["mean_volunteer_km"]["mean"], "supply_sensitivity", TEST_SEED_LIST, f"slot_{sm}m", git_commit, git_describe)

    for sh in shelf_rows:
        mtag = str(sh["multiplier"]).replace(".", "_")
        for meth, mstats in sh["methods"].items():
            _add_number(numbers, f"shelf_life.x{mtag}.{meth}.perishable_pct_of_bound.mean", mstats["perishable_pct_of_bound"]["mean"], "shelf_life_sensitivity", TEST_SEED_LIST, f"shelf_x{mtag}", git_commit, git_describe)
            _add_number(numbers, f"shelf_life.x{mtag}.{meth}.perishable_spoiled_count.mean", mstats["perishable_spoiled_count"]["mean"], "shelf_life_sensitivity", TEST_SEED_LIST, f"shelf_x{mtag}", git_commit, git_describe)
            if "mean_volunteer_km" in mstats:
                _add_number(numbers, f"shelf_life.x{mtag}.{meth}.mean_volunteer_km.mean", mstats["mean_volunteer_km"]["mean"], "shelf_life_sensitivity", TEST_SEED_LIST, f"shelf_x{mtag}", git_commit, git_describe)

    for ab in ablation_rows:
        vn = ab["variant"]
        _add_number(numbers, f"ablation.{vn}.perishable_spoiled_count.mean", ab["kpis"]["perishable_spoiled_count"]["mean"], "weight_ablation", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
        _add_number(numbers, f"ablation.{vn}.mean_volunteer_km.mean", ab["kpis"]["mean_volunteer_km"]["mean"], "weight_ablation", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    for crit in ("freshness", "capacity"):
        for r in secondary_report[crit]:
            wtag = f"w{int(round(r['weight'] * 10)):02d}"
            _add_number(numbers, f"secondary.{crit}.{wtag}.mean_volunteer_km", r["mean_volunteer_km"]["mean"], "secondary_sensitivity", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
            _add_number(numbers, f"secondary.{crit}.{wtag}.delta_mean_km", r["delta_mean_km"]["mean"], "secondary_sensitivity", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
            _add_number(numbers, f"secondary.{crit}.{wtag}.perishable_spoiled_count", r["perishable_spoiled_count"]["mean"], "secondary_sensitivity", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
            _add_number(numbers, f"secondary.{crit}.{wtag}.mean_freshness_at_pickup", r["mean_freshness_at_pickup"]["mean"], "secondary_sensitivity", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
            _add_number(numbers, f"secondary.{crit}.{wtag}.mean_capacity_utilisation", r["mean_capacity_utilisation"]["mean"], "secondary_sensitivity", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    for cmeth, cstats in coverage_report["methods"].items():
        for ck, st in cstats.items():
            _add_number(numbers, f"coverage_equity.{cmeth}.{ck}.mean", st["mean"], "coverage_equity", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
            _add_number(numbers, f"coverage_equity.{cmeth}.{ck}.ci_half_width", st["ci_half_width"], "coverage_equity", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)

    for ir in idle_rows:
        stag = ir["slot_label"].replace(":", "").replace("-", "_")
        _add_number(numbers, f"idle_slots.s{stag}.avail", ir["available_volunteers"], "idle_slots", TEST_SEED_LIST, "test_seed_30", git_commit, git_describe)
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
            {"Parameter": "test_seeds", "Value": "42..71 (30 held-out seeds)", "Provenance": "Simulated"},
            {"Parameter": "tuning_seeds", "Value": "100..129 (30 disjoint seeds)", "Provenance": "Simulated"},
            {"Parameter": "day_window", "Value": "09:00-17:00 (30m slots)", "Provenance": "Real / Config"},
            {"Parameter": "ready_window", "Value": "09:00-15:00 (15m step)", "Provenance": "Simulated"},
            {"Parameter": "shelf_life_choices_min", "Value": "90, 120, 180, 240 (probs 0.25, 0.35, 0.25, 0.15)", "Provenance": "Simulated"},
            {"Parameter": "use_end_location", "Value": str(default_cfg.use_end_location), "Provenance": "Config"},
            {"Parameter": "strict_default_weights", "Value": "D=0.90, F=0.10, C=0.0, U=0.0 (penalty=N+1)", "Provenance": "Selected on TUNING_SEEDS (>=0.95 greedy freshness)"},
            {"Parameter": "strict_shortest_weights", "Value": "D=1.0, F=0.0, C=0.0, U=0.0 (penalty=N+1)", "Provenance": "Declared (zero tuning)"},
            {"Parameter": "strict_balanced_weights", "Value": "D=0.4375, F=0.3125, C=0.25, U=0.0 (penalty=N+1)", "Provenance": "Declared (zero tuning)"},
            {"Parameter": "soft_tuned_weights", "Value": f"D={SOFT_TUNED_WEIGHTS['distance']:.4f}, F={SOFT_TUNED_WEIGHTS['freshness']:.4f}, C={SOFT_TUNED_WEIGHTS['capacity']:.4f}, U={SOFT_TUNED_WEIGHTS['urgency']:.2f} (penalty=0)", "Provenance": "Retained Step 7 tuning"},
            {"Parameter": "untuned_weights", "Value": "D=0.35, F=0.25, C=0.20, U=0.20 (penalty=0)", "Provenance": "Config (slot_lsa_untuned)"},
        ]
    )
    _write_table_bundle(scen_df, tables_dir, "scenario_parameters", "Scenario Configuration, Modes, and Seed Split")

    method_configs_df = pd.DataFrame(method_configs_table_rows())
    _write_table_bundle(
        method_configs_df,
        tables_dir,
        "method_configs",
        "Explicit Method Configurations, Modes, Weights, and Priority Handling",
    )

    freshness_tuning_df = pd.DataFrame(
        [
            {
                "Freshness Weight": f"{c['freshness_weight']:.2f}",
                "Distance Weight": f"{c['distance_weight']:.2f}",
                "Freshness": f"{c['mean_freshness_at_pickup']:.3f} +/- {c['freshness_ci_half_width']:.3f}",
                "Vol km": f"{c['mean_volunteer_km']:.2f} +/- {c['km_ci_half_width']:.2f}",
                "Spoiled": f"{c['mean_perishable_spoiled_count']:.2f}",
                "Meets >=0.95*Greedy": "YES" if c["meets_threshold"] else "NO",
                "Selected": "YES" if c["selected"] else "",
            }
            for c in freshness_tuning_report["candidates"]
        ]
    )
    _write_table_bundle(
        freshness_tuning_df,
        tables_dir,
        "tuning_freshness",
        "Strict-Mode Freshness Weight Selection on TUNING_SEEDS (100..129)",
    )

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
    _write_table_bundle(tuning_df, tables_dir, "tuning", "Retained Balanced-Mode Urgency Tuning on TUNING_SEEDS (100..129)")

    def _fmt_ci(stat_map: dict[str, dict[str, float]], key: str, dec: int) -> str:
        if key not in stat_map:
            return "N/A"
        st = stat_map[key]
        return f"{st['mean']:.{dec}f} +/- {st['ci_half_width']:.{dec}f}"

    baseline_df = pd.DataFrame(
        [
            {
                "Method": m,
                "Perish Saved %": _fmt_ci(baseline_summary[m], "perishable_served_pct", 2),
                "Pct of Bound %": _fmt_ci(baseline_summary[m], "perishable_pct_of_bound", 2),
                "Spoiled": _fmt_ci(baseline_summary[m], "perishable_spoiled_count", 2),
                "Freshness": _fmt_ci(baseline_summary[m], "mean_freshness_at_pickup", 3),
                "Cap Util": _fmt_ci(baseline_summary[m], "mean_capacity_utilisation", 3),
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
                "Comparison": f"slot_lsa_strict vs {r['opponent']}",
                "Metric": r["metric"],
                "Wins": f"{r['wins']} of {r['num_seeds']}",
                "Ties": r["ties"],
                "Losses": r["losses"],
                "Paired Diff +/- 95% CI": f"{r['mean_diff']:+.3f} +/- {r['ci_half_width']:.3f}",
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
                "Method": m,
                "Served %": _fmt_ci(r["methods"][m], "served_pct", 2),
                "Perish Saved %": _fmt_ci(r["methods"][m], "perishable_served_pct", 2),
                "Pct of Bound %": f"{r['methods'][m]['perishable_pct_of_bound']['mean']:.2f}",
                "Spoiled": _fmt_ci(r["methods"][m], "perishable_spoiled_count", 2),
                "Vol km": _fmt_ci(r["methods"][m], "mean_volunteer_km", 2),
            }
            for r in supply_rows
            for m in TABLE_METHODS
        ]
    )
    _write_table_bundle(supply_df, tables_dir, "supply_sensitivity", "Supply Sensitivity Across Slot Duration on 30 TEST_SEEDS (Fixed Mode & Weights)")

    shelf_df = pd.DataFrame(
        [
            {
                "Multiplier": f"x{r['multiplier']}",
                "Shelf Lives (m)": str(r["shelf_life_choices_min"]),
                "Method": m,
                "Perish Saved %": _fmt_ci(r["methods"][m], "perishable_served_pct", 2),
                "Pct of Bound %": f"{r['methods'][m]['perishable_pct_of_bound']['mean']:.2f}",
                "Spoiled": _fmt_ci(r["methods"][m], "perishable_spoiled_count", 2),
                "Vol km": _fmt_ci(r["methods"][m], "mean_volunteer_km", 2),
                "Freshness": _fmt_ci(r["methods"][m], "mean_freshness_at_pickup", 3),
            }
            for r in shelf_rows
            for m in TABLE_METHODS
        ]
    )
    _write_table_bundle(shelf_df, tables_dir, "shelf_life_sensitivity", "Shelf-Life Sensitivity Across 30 TEST_SEEDS (Fixed Mode & Weights)")

    ablation_df = pd.DataFrame(
        [
            {
                "Variant": a["variant"],
                "Weights (D/F/C/U)": f"{a['weights']['distance']:.4f}/{a['weights']['freshness']:.4f}/{a['weights']['capacity']:.4f}/{a['weights']['urgency']:.4f}",
                "Perish Saved %": _fmt_ci(a["kpis"], "perishable_served_pct", 2),
                "Spoiled": _fmt_ci(a["kpis"], "perishable_spoiled_count", 2),
                "Vol km": _fmt_ci(a["kpis"], "mean_volunteer_km", 2),
                "Delta Spoiled": f"{a['delta_vs_default']['perishable_spoiled_count']['mean']:+.2f} +/- {a['delta_vs_default']['perishable_spoiled_count']['ci_half_width']:.2f}",
                "Delta Vol km": f"{a['delta_vs_default']['mean_volunteer_km']['mean']:+.2f} +/- {a['delta_vs_default']['mean_volunteer_km']['ci_half_width']:.2f}",
            }
            for a in ablation_rows
        ]
    )
    _write_table_bundle(ablation_df, tables_dir, "weight_ablation", "Balanced-Mode Weight Ablation Across 30 TEST_SEEDS")

    secondary_df = pd.DataFrame(
        [
            {
                "Criterion": crit,
                "Criterion Weight": f"{r['weight']:.1f}",
                "Distance Weight": f"{r['distance_weight']:.1f}",
                "Vol km": _fmt_ci(r, "mean_volunteer_km", 2),
                "Total km": _fmt_ci(r, "total_km", 1),
                "Spoiled": _fmt_ci(r, "perishable_spoiled_count", 2),
                "Freshness": _fmt_ci(r, "mean_freshness_at_pickup", 3),
                "Cap Util": _fmt_ci(r, "mean_capacity_utilisation", 3),
                "+Delta Vol km": f"{r['delta_mean_km']['mean']:+.2f}",
                "+Delta Benefit": f"{r['delta_benefit']['mean']:+.3f}",
            }
            for crit in ("freshness", "capacity")
            for r in secondary_report[crit]
        ]
    )
    _write_table_bundle(secondary_df, tables_dir, "secondary_sensitivity", "Strict-Mode Secondary Criterion Sensitivity on 30 TEST_SEEDS")

    coverage_df = pd.DataFrame(
        [
            {
                "Method": m,
                "Q1 Nearest %": _fmt_ci(coverage_report["methods"][m], "q1_pct", 1),
                "Q2 %": _fmt_ci(coverage_report["methods"][m], "q2_pct", 1),
                "Q3 %": _fmt_ci(coverage_report["methods"][m], "q3_pct", 1),
                "Q4 %": _fmt_ci(coverage_report["methods"][m], "q4_pct", 1),
                "Q5 Farthest %": _fmt_ci(coverage_report["methods"][m], "q5_pct", 1),
                "Served Mean km": _fmt_ci(coverage_report["methods"][m], "served_mean_nearest_km", 2),
                "Unserved Mean km": _fmt_ci(coverage_report["methods"][m], "unserved_mean_nearest_km", 2),
                "Spread (pp)": _fmt_ci(coverage_report["methods"][m], "quintile_spread_pp", 1),
            }
            for m in EQUITY_METHODS
        ]
    )
    _write_table_bundle(
        coverage_df,
        tables_dir,
        "coverage_equity",
        "Non-Perishable Spatial Coverage by Nearest-Volunteer Quintile on 30 TEST_SEEDS",
    )

    idle_df = pd.DataFrame(
        [
            {
                "slot_window": r["slot_label"],
                "volunteers_available": r["available_volunteers"],
                "newly_ready_mean": r["newly_ready_mean"],
                "cum_ready_mean": r["cum_ready_mean"],
                "used_slots_mean": r["used_slots_mean"],
                "idle_slots_mean": r["idle_slots_mean"],
                "note": "Demand-starved (ready < avail)"
                if r["idle_slots_mean"] > 0.0
                else "Supply-saturated",
            }
            for r in idle_rows
        ]
    )
    _write_table_bundle(idle_df, tables_dir, "idle_slots", "Slot-by-Slot Volunteers Available vs. Orders Ready and Idle Slots (30 TEST_SEEDS)")

    hourly_df = pd.DataFrame(hourly_rows)
    _write_table_bundle(hourly_df, tables_dir, "hourly_perishables", "Perishable Orders Ready vs. Served by Hour Across 30 TEST_SEEDS")

    scalability_df = pd.DataFrame(scalability_rows)
    _write_table_bundle(scalability_df, tables_dir, "scalability", "Synthetic Scalability Benchmark (Jittered Replication, Strict Default Mode)")

    runtime_df = pd.DataFrame(
        [
            {"Stage": "Cleaning pipeline (500 orders, 50 volunteers)", "Duration_ms": clean_ms},
            {"Stage": "Retained soft-mode tuning (9 x 30 TUNING_SEEDS)", "Duration_ms": tune_ms},
            {"Stage": "Exact slot_lsa_strict solve (N=500, V=50)", "Duration_ms": default_solve_ms},
            {"Stage": "Order explanation (3 counterfactual re-solves)", "Duration_ms": explain_ms},
            {"Stage": "Full 30-seed test evaluation suite", "Duration_ms": eval_ms},
            {"Stage": "Tableau CSV export (8 CSVs)", "Duration_ms": export_ms},
            {"Stage": "Scalability N=5000 (synthetic strict)", "Duration_ms": scalability_rows[-1]["solve_time_ms"]},
        ]
    )
    _write_table_bundle(runtime_df, tables_dir, "runtime", "Observed Pipeline and Solver Runtimes")

    total_script_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    # 7. Figures
    _plot_figures(
        figures_dir=figures_dir,
        baseline_summary=baseline_summary,
        paired_diffs=paired_diffs,
        sweep_report=sweep_report,
        supply_rows=supply_rows,
        secondary_report=secondary_report,
        coverage_report=coverage_report,
        scen_orders=scen_orders,
        scen_vols=scen_vols,
        default_res=default_res,
        scalability_rows=scalability_rows,
    )

    # 8. Write RESULTS.md
    invariant_served = baseline_summary["slot_lsa_strict"]["served_pct"]
    invariant_util = baseline_summary["slot_lsa_strict"]["slot_utilisation"]
    invariant_gini = baseline_summary["slot_lsa_strict"]["load_gini"]
    ub_summary = baseline_summary["perishable_upper_bound"]
    pop_km = price_of_priority["mean_volunteer_km"]
    pop_pct = price_of_priority["pct_above_floor"]
    gap_km = heuristic_gap["mean_volunteer_km"]
    gap_pct = heuristic_gap["pct_reduction_vs_priority_greedy"]

    results_md = f"""# ServeBeforeSpoil Reproducible Results

- **Git provenance:** `{git_describe}` (commit `{git_commit}`)
- **Default Scenario ID:** `{sid}` (`mode="simulated"`, `slot_minutes=30`, `use_end_location=True`)
- **Default Solver Mode:** `priority_mode="strict"` (`perishable_skip_penalty = N_orders + 1`) with freshness-aware default secondary weights `distance=0.90, freshness=0.10, capacity=0.0, urgency=0.0` (selected on `TUNING_SEEDS = 100..129`). Zero-tuning distance-only reference is `slot_lsa_strict_shortest` (`distance=1.0, freshness=0.0, capacity=0.0, urgency=0.0`).
- **Seed Split:** `TEST_SEEDS = 42..71` (`30` held-out seeds) for all evaluation tables; disjoint `TUNING_SEEDS = 100..129` (`30` seeds) used only for hyperparameter selection (`slot_lsa_strict` freshness weight and retained `slot_lsa_soft` urgency weight).
- **Provenance:** Every deterministic scalar cited here is stored in `docs/results/numbers.json` with experiment name, seeds, `scenario_id`, `git_commit`, and `git_describe`.

---

## 1. Dataset Description
{_df_to_markdown(dataset_df)}

## 2. Scenario Configuration, Modes & Seed Split
{_df_to_markdown(scen_df)}

## 2b. Explicit Method Configurations (`tables/method_configs.*`)
{_df_to_markdown(method_configs_df)}

## 3. Tuning-Seed Parameter Selection (`TUNING_SEEDS = 100..129`)

### 3a. Strict-Mode Freshness Weight Selection (`slot_lsa_strict`)
Selection rule fixed prior to test evaluation: smallest `w_freshness` in `{{0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30}}` whose tuning-seed mean perishable freshness is at least `0.95 x mean_freshness(priority_greedy)` (`{freshness_tuning_report['freshness_threshold']:.3f}` vs. `priority_greedy` `{freshness_tuning_report['priority_greedy_mean_freshness']:.3f}`). *Disclosure: the `0.95` threshold factor itself was chosen after inspecting the Task 8 test-seed secondary sensitivity table (`freshness=0.10`), making it a design choice rather than an independently validated threshold.*

{_df_to_markdown(freshness_tuning_df)}

### 3b. Retained Balanced-Mode Urgency Tuning (`slot_lsa_soft`)
The Step 7 soft-mode hyperparameter selection is retained strictly for transparency alongside strict mode.

{_df_to_markdown(tuning_df)}

## 4. Test-Seed Comparison (`TEST_SEEDS = 42..71`, Mean +/- 95% Student's *t* CI)
**Omitted invariant KPIs note:** `served_pct` (`{invariant_served['mean']:.2f} +/- {invariant_served['ci_half_width']:.2f}%`), `slot_utilisation` (`{invariant_util['mean']:.3f} +/- {invariant_util['ci_half_width']:.3f}`), and `load_gini` (`{invariant_gini['mean']:.4f} +/- {invariant_gini['ci_half_width']:.4f}`) are identical across full-day policies due to post-09:30 supply saturation. `perishable_upper_bound` shows at most `{ub_summary['perishables_served']['mean']:.2f} +/- {ub_summary['perishables_served']['ci_half_width']:.2f}` of `89` perishables (`{ub_summary['perishable_served_pct']['mean']:.2f}%`) are feasibly savable.

- **Price of priority** (`km(slot_lsa_strict_shortest) - km(pure_distance_optimum)`): **`{pop_km['mean']:+.2f} +/- {pop_km['ci_half_width']:.2f} km/vol`** (`{pop_pct['mean']:+.2f}%` above distance floor).
- **Heuristic gap** (`km(priority_greedy) - km(slot_lsa_strict_shortest)`): **`{gap_km['mean']:+.2f} +/- {gap_km['ci_half_width']:.2f} km/vol`** (**`{gap_pct['mean']:.2f}%`** reduction vs. `priority_greedy`).

{_df_to_markdown(baseline_df)}

## 5. Per-Seed Win Counts & Paired Mean Differences (`TEST_SEEDS = 42..71`)
{_df_to_markdown(win_df)}

## 6. Strict-Mode Secondary Criteria Sensitivity (`TEST_SEEDS = 42..71`)
What each secondary criterion buys in strict mode (weight on criterion with remainder on `distance`):

{_df_to_markdown(secondary_df)}

## 6b. Coverage & Spatial Equity Analysis (`TEST_SEEDS = 42..71`, `N=411` Non-Perishable Orders)
Share of non-perishable orders served by quintile of distance to nearest volunteer start (`Q1` = nearest through `Q5` = farthest):

{_df_to_markdown(coverage_df)}

## 7. Supply Sensitivity Across Slot Durations (`15m..60m`, `TEST_SEEDS = 42..71`, Fixed Mode & Weights)
{_df_to_markdown(supply_df)}

## 8. Shelf-Life Sensitivity (`x0.5, x1.0, x1.5`, `TEST_SEEDS = 42..71`, Fixed Mode & Weights)
{_df_to_markdown(shelf_df)}

## 9. Retained Balanced-Mode Weight Ablation (`TEST_SEEDS = 42..71`)
{_df_to_markdown(ablation_df)}

## 10. Slot-by-Slot Demand-Starved Idle Slots (`TEST_SEEDS = 42..71`)
{_df_to_markdown(idle_df)}

## 11. Perishable Orders Ready vs. Served by Hour (`TEST_SEEDS = 42..71`)
{_df_to_markdown(hourly_df)}

## 12. Synthetic Scalability (Jittered Replication, Strict Default Mode)
{_df_to_markdown(scalability_df)}

## 13. Observed Runtime Breakdown
{_df_to_markdown(runtime_df)}

---

## 14. Figures

- `figures/fig1_baseline_comparison.png` (`.svg`): 30-test-seed mean and 95% CI bars across all 13 solvable methods and reference bounds.
- `figures/fig2_pareto_tradeoff.png` (`.svg`): 30-test-seed Pareto trade-off between volunteer distance and spoiled perishables.
- `figures/fig3_supply_sensitivity.png` (`.svg`): 30-test-seed perishables saved (%) across slot durations (`15m–60m`).
- `figures/fig4_paired_differences.png` (`.svg`): Per-seed differences (`slot_lsa_strict` minus `priority_greedy`).
- `figures/fig5_dispatch_timeline.png` (`.svg`): Strict default `slot_lsa_strict` schedule on seed `42`.
- `figures/fig6_scalability.png` (`.svg`): Log-log runtime scaling across synthetic order counts `N` in `{{500, 1000, 2000, 5000}}`.
- `figures/fig7_pct_upper_bound.png` (`.svg`): Perishables saved as percentage of `perishable_upper_bound`.
- `figures/fig8_map_screenshot.png`: Dashboard map view.
- `figures/fig9_explain_panel_screenshot.png`: Counterfactual order explanation panel.
- `figures/fig10_secondary_sensitivity.png` (`.svg`): Price (km) vs. benefit for Freshness and Capacity weights (`0.0–0.4`) in strict mode.
- `figures/fig11_coverage_equity.png` (`.svg`): Non-perishable coverage by nearest-volunteer distance quintile (`Q1..Q5`) and served vs. unserved mean distance.

---

## Appendix: Paired Wilcoxon Signed-Rank Tests (`TEST_SEEDS = 42..71`)
*Statistical scope note: The 30 test seeds are Monte Carlo simulation replicates over the same 500 Pittsburgh FoodGo orders and 50 volunteers.*

{_df_to_markdown(appendix_df)}

---

## Reproduction Commands

```bash
make setup
make data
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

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
    run_ablation_experiment,
    run_baseline_experiment,
    run_baseline_policy,
    run_supply_sensitivity_experiment,
    run_urgency_sweep_experiment,
    summarize_with_t_ci,
)
from app.engine.explain import build_order_explanation  # noqa: E402
from app.engine.export import export_tableau_csvs  # noqa: E402
from app.engine.scenario import (  # noqa: E402
    ScenarioConfig,
    build_scenario,
    build_slot_grid,
    is_volunteer_available_for_slot,
    time_to_minutes,
)
from app.engine.scoring import compute_slot_score_matrix  # noqa: E402

SEEDS_30 = [42 + i for i in range(30)]
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent
SCREENSHOTS_DIR = REPO_ROOT / "docs" / "screenshots"

# Colour-blind-safe Okabe-Ito palette.
PALETTE = {
    "slot_lsa": "#0072B2",
    "edf": "#D55E00",
    "rounds_hungarian": "#CC79A7",
    "nearest_greedy": "#009E73",
    "fifo": "#E69F00",
    "random": "#64748B",
}

POLICY_LABELS = {
    "slot_lsa": "slot_lsa (Exact)",
    "edf": "edf",
    "rounds_hungarian": "rounds_hungarian",
    "nearest_greedy": "nearest_greedy",
    "fifo": "fifo",
    "random": "random",
}


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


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

    # LaTeX tabular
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
) -> None:
    store[key] = {
        "value": value,
        "provenance": {
            "experiment": experiment,
            "seeds": seeds,
            "scenario_id": scenario_id,
            "git_commit": git_commit,
        },
    }


def _run_shelf_life_sensitivity(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Extra Exp (a): Scale perishable shelf_life_choices by x0.5, x1.0, x1.5 across 30 seeds."""
    base_choices = (90, 120, 180, 240)
    rows: list[dict[str, Any]] = []
    for mult in (0.5, 1.0, 1.5):
        scaled = tuple(int(round(c * mult)) for c in base_choices)
        for policy in ("slot_lsa", "edf"):
            perish_saved_vals: list[float] = []
            spoiled_vals: list[float] = []
            vol_km_vals: list[float] = []
            fresh_vals: list[float] = []
            for seed in SEEDS_30:
                cfg = ScenarioConfig(mode="simulated", seed=seed, shelf_life_choices=scaled)
                scen_o, scen_v = build_scenario(base_orders, base_vols, cfg)
                res = run_baseline_policy(policy, scen_v, scen_o, cfg=cfg)
                kpis = compute_evaluation_kpis(res, scen_o, scen_v, cfg=cfg)
                perish_saved_vals.append(kpis.perishable_served_pct)
                spoiled_vals.append(float(kpis.perishable_spoiled_count))
                vol_km_vals.append(kpis.mean_volunteer_km)
                fresh_vals.append(kpis.mean_freshness_at_pickup)

            rows.append(
                {
                    "multiplier": mult,
                    "shelf_life_choices_min": str(list(scaled)),
                    "method": policy,
                    "perishable_served_pct": summarize_with_t_ci(perish_saved_vals),
                    "perishable_spoiled_count": summarize_with_t_ci(spoiled_vals),
                    "mean_volunteer_km": summarize_with_t_ci(vol_km_vals),
                    "mean_freshness_at_pickup": summarize_with_t_ci(fresh_vals),
                    "simulated": True,
                }
            )
    return rows


def _run_paired_comparison(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> tuple[list[dict[str, Any]], list[dict[str, float]]]:
    """Extra Exp (b): Paired slot_lsa vs edf per seed with Wilcoxon signed-rank p-value and effect size."""
    per_seed_diffs: list[dict[str, float]] = []
    kpis_to_test = (
        "perishable_served_pct",
        "perishable_spoiled_count",
        "mean_volunteer_km",
        "mean_freshness_at_pickup",
        "mean_wait_min_perishable",
    )
    series: dict[str, list[float]] = {k: [] for k in kpis_to_test}

    for seed in SEEDS_30:
        cfg = ScenarioConfig(mode="simulated", seed=seed)
        scen_o, scen_v = build_scenario(base_orders, base_vols, cfg)
        res_lsa = run_baseline_policy("slot_lsa", scen_v, scen_o, cfg=cfg)
        res_edf = run_baseline_policy("edf", scen_v, scen_o, cfg=cfg)
        k_lsa = compute_evaluation_kpis(res_lsa, scen_o, scen_v, cfg=cfg).to_dict()
        k_edf = compute_evaluation_kpis(res_edf, scen_o, scen_v, cfg=cfg).to_dict()

        seed_row: dict[str, float] = {"seed": float(seed)}
        for k in kpis_to_test:
            diff = float(k_lsa[k]) - float(k_edf[k])
            series[k].append(diff)
            seed_row[k] = round(diff, 4)
        per_seed_diffs.append(seed_row)

    summary_rows: list[dict[str, Any]] = []
    for k in kpis_to_test:
        arr = np.asarray(series[k], dtype=np.float64)
        ci = summarize_with_t_ci(series[k])
        non_zero = arr[np.abs(arr) > 1e-12]
        if non_zero.size == 0:
            w_stat, p_val, rank_biserial, cohen_dz = 0.0, 1.0, 0.0, 0.0
        else:
            res = stats.wilcoxon(non_zero, alternative="two-sided", method="exact")
            w_stat = float(res.statistic)
            p_val = float(res.pvalue)
            ranks = stats.rankdata(np.abs(non_zero))
            w_plus = float(np.sum(ranks[non_zero > 0]))
            w_minus = float(np.sum(ranks[non_zero < 0]))
            total_w = w_plus + w_minus
            rank_biserial = (w_plus - w_minus) / total_w if total_w > 0 else 0.0
            std_diff = float(np.std(arr, ddof=1))
            cohen_dz = float(np.mean(arr) / std_diff) if std_diff > 1e-12 else 0.0

        summary_rows.append(
            {
                "kpi": k,
                "mean_diff_lsa_minus_edf": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "ci_half_width": ci["ci_half_width"],
                "wilcoxon_statistic": round(w_stat, 4),
                "p_value": float(f"{p_val:.6e}"),
                "rank_biserial_r": round(rank_biserial, 4),
                "cohen_dz": round(cohen_dz, 4),
            }
        )
    return summary_rows, per_seed_diffs


def _run_scalability_experiment(
    base_orders: pd.DataFrame, base_vols: pd.DataFrame
) -> list[dict[str, Any]]:
    """Extra Exp (c): Solve time vs synthetic order count {500, 1000, 2000, 5000}."""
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
        res = solve_slot_assignment(scen_v, scen_o, scenario_cfg=cfg)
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


def _run_hourly_perishables(
    scen_orders: pd.DataFrame,
    res_lsa: Any,
    res_edf: Any,
) -> list[dict[str, Any]]:
    """Extra Exp (d): Perishable orders ready and served by hour of day (09:00-17:00)."""
    perish_orders = scen_orders[scen_orders["perishable"]]
    ready_hour_by_req = {
        int(r.request_id): r.ready_time.hour for r in perish_orders.itertuples(index=False)
    }
    lsa_served_reqs = {a.request_id for a in res_lsa.assignments if a.request_id in ready_hour_by_req}
    edf_served_reqs = {a.request_id for a in res_edf.assignments if a.request_id in ready_hour_by_req}

    rows: list[dict[str, Any]] = []
    for hour in range(9, 17):
        hour_reqs = [req for req, h in ready_hour_by_req.items() if h == hour]
        total_h = len(hour_reqs)
        lsa_h = sum(1 for req in hour_reqs if req in lsa_served_reqs)
        edf_h = sum(1 for req in hour_reqs if req in edf_served_reqs)
        rows.append(
            {
                "hour_window": f"{hour:02d}:00-{hour + 1:02d}:00",
                "perishable_ready_count": total_h,
                "slot_lsa_served": lsa_h,
                "slot_lsa_saved_pct": round(lsa_h / total_h * 100.0, 2) if total_h else 0.0,
                "edf_served": edf_h,
                "edf_saved_pct": round(edf_h / total_h * 100.0, 2) if total_h else 0.0,
            }
        )
    return rows


def _plot_figures(
    figures_dir: Path,
    baselines: dict[str, Any],
    sweep: dict[str, Any],
    supply: dict[str, Any],
    per_seed_diffs: list[dict[str, float]],
    scen_orders: pd.DataFrame,
    scen_vols: pd.DataFrame,
    default_res: Any,
    scalability_rows: list[dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})

    # Fig 1: Baseline comparison with 95% CIs (2 subplots, no internal titles)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    methods = ["slot_lsa", "edf", "rounds_hungarian", "nearest_greedy", "fifo", "random"]
    x = np.arange(len(methods))
    colors = [PALETTE[m] for m in methods]
    labels = [POLICY_LABELS[m] for m in methods]

    p_means = [baselines["methods"][m]["perishable_served_pct"]["mean"] for m in methods]
    p_cis = [baselines["methods"][m]["perishable_served_pct"]["ci_half_width"] for m in methods]
    ax1.bar(x, p_means, yerr=p_cis, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_ylabel("Perishables Saved (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    km_means = [baselines["methods"][m]["mean_volunteer_km"]["mean"] for m in methods]
    km_cis = [baselines["methods"][m]["mean_volunteer_km"]["ci_half_width"] for m in methods]
    ax2.bar(x, km_means, yerr=km_cis, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_ylabel("Mean Route Distance per Volunteer (km)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig1_baseline_comparison")

    # Fig 2: Urgency trade-off curve
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    pts = sweep["points"]
    kms = [p["mean_volunteer_km"] for p in pts]
    spoiled = [p["perishable_spoiled_count"] for p in pts]
    ax.plot(kms, spoiled, "-o", color=PALETTE["slot_lsa"], linewidth=2, markersize=5)
    for p in pts:
        if p["urgency_weight"] in (0.0, 0.2, 0.3, 0.5, 1.0):
            ax.annotate(
                f"w={p['urgency_weight']:.1f}",
                (p["mean_volunteer_km"], p["perishable_spoiled_count"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
            )
    default_pt = next(p for p in pts if p["urgency_weight"] == 0.2)
    ax.scatter(
        [default_pt["mean_volunteer_km"]],
        [default_pt["perishable_spoiled_count"]],
        color=PALETTE["edf"],
        s=70,
        zorder=5,
        label="Default (w_urg=0.2)",
    )
    ax.set_xlabel("Mean Route Distance per Volunteer (km)")
    ax.set_ylabel("Spoiled Perishable Orders (count)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig2_urgency_tradeoff")

    # Fig 3: Supply sensitivity lines
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    slot_mins = [r["slot_minutes"] for r in supply["results"]]
    for m in methods:
        vals = [r["methods"][m]["perishable_served_pct"] for r in supply["results"]]
        lw = 2.4 if m == "slot_lsa" else 1.5
        ax.plot(slot_mins, vals, "-o", color=PALETTE[m], linewidth=lw, markersize=4.5, label=POLICY_LABELS[m])
    ax.set_xlabel("Dispatch Slot Duration (minutes)")
    ax.set_ylabel("Perishables Saved (%)")
    ax.set_xticks(slot_mins)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(ncol=2, frameon=True, fontsize=8)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig3_supply_sensitivity")

    # Fig 4: Per-seed paired differences (slot_lsa - edf)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 4.4), sharex=True, gridspec_kw={"hspace": 0.18})
    seed_x = [int(r["seed"]) for r in per_seed_diffs]
    dp = [r["perishable_served_pct"] for r in per_seed_diffs]
    dkm = [r["mean_volunteer_km"] for r in per_seed_diffs]

    ax1.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1)
    ax1.bar(seed_x, dp, color=PALETTE["edf"], alpha=0.85)
    ax1.set_ylabel("Delta Perishables (pp)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1)
    ax2.bar(seed_x, dkm, color=PALETTE["slot_lsa"], alpha=0.85)
    ax2.set_ylabel("Delta Vol Distance (km)")
    ax2.set_xlabel("Simulated Scenario Seed")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    _save_figure(fig, figures_dir, "fig4_paired_differences")

    # Fig 5: Static dispatch timeline example (seed=42, slot_lsa)
    cfg = ScenarioConfig()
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
                grid[r_i, c_i] = 0  # out of shift
            else:
                a = assign_by_vs.get((int(v_row.volunteer_id), c_i))
                if a is None:
                    grid[r_i, c_i] = 1  # idle
                elif perish_map[a.request_id]:
                    grid[r_i, c_i] = 3  # perishable
                else:
                    grid[r_i, c_i] = 2  # standard

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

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
    from matplotlib.ticker import NullFormatter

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

    # Copy UI screenshots for map and explanation panel
    map_src = SCREENSHOTS_DIR / "map_panel.png"
    exp_src = SCREENSHOTS_DIR / "explain_panel.png"
    if map_src.exists():
        shutil.copy2(map_src, figures_dir / "fig7_map_screenshot.png")
    if exp_src.exists():
        shutil.copy2(exp_src, figures_dir / "fig8_explain_panel_screenshot.png")


def generate_all_results(out_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    """Run all deterministic experiments, export tables/figures, and write numbers.json + RESULTS.md."""
    t_total_start = time.perf_counter()
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    git_commit = _git_commit_sha()

    # 1. Cleaning timing & load dataset
    t_clean = time.perf_counter()
    clean_report = run_cleaning_pipeline()
    clean_ms = round((time.perf_counter() - t_clean) * 1000.0, 2)
    base_orders, base_vols = load_clean_data()

    # 2. Default scenario & runtime measurements
    default_cfg = ScenarioConfig()
    scen_orders, scen_vols = build_scenario(base_orders, base_vols, default_cfg)
    t_solve = time.perf_counter()
    default_res = solve_slot_assignment(scen_vols, scen_orders, scenario_cfg=default_cfg)
    default_solve_ms = round((time.perf_counter() - t_solve) * 1000.0, 2)
    default_kpis = compute_evaluation_kpis(default_res, scen_orders, scen_vols, cfg=default_cfg)

    default_edf = run_baseline_policy("edf", scen_vols, scen_orders, cfg=default_cfg)

    slot_mat = compute_slot_score_matrix(scen_vols, scen_orders, cfg=default_cfg)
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

    # 3. Core evaluation experiments
    t_eval = time.perf_counter()
    baselines = run_baseline_experiment(base_orders, base_vols, SEEDS_30)
    sweep = run_urgency_sweep_experiment(base_orders, base_vols, seed=42)
    supply = run_supply_sensitivity_experiment(base_orders, base_vols, seed=42)
    ablation = run_ablation_experiment(base_orders, base_vols, seed=42)
    eval_ms = round((time.perf_counter() - t_eval) * 1000.0, 2)

    # 4. Extra experiments (a)-(e)
    shelf_life_rows = _run_shelf_life_sensitivity(base_orders, base_vols)
    paired_summary, per_seed_diffs = _run_paired_comparison(base_orders, base_vols)
    scalability_rows = _run_scalability_experiment(base_orders, base_vols)
    hourly_rows = _run_hourly_perishables(scen_orders, default_res, default_edf)

    t_export = time.perf_counter()
    _ = export_tableau_csvs(REPO_ROOT / "docs" / "tableau" / "data")
    export_ms = round((time.perf_counter() - t_export) * 1000.0, 2)

    # 5. Build flat deterministic numbers.json
    numbers: dict[str, dict[str, Any]] = {}
    sid = default_cfg.scenario_id

    # Dataset numbers
    _add_number(numbers, "dataset.orders.total", int(len(base_orders)), "dataset_description", [], "raw_clean", git_commit)
    _add_number(numbers, "dataset.orders.perishable_count", int(base_orders["perishable"].sum()), "dataset_description", [], "raw_clean", git_commit)
    _add_number(numbers, "dataset.orders.non_perishable_count", int((~base_orders["perishable"]).sum()), "dataset_description", [], "raw_clean", git_commit)
    _add_number(numbers, "dataset.orders.perishable_pct", round(float(base_orders["perishable"].mean() * 100.0), 2), "dataset_description", [], "raw_clean", git_commit)
    _add_number(numbers, "dataset.orders.quantity_mean", round(float(base_orders["quantity"].mean()), 2), "dataset_description", [], "raw_clean", git_commit)
    _add_number(numbers, "dataset.orders.quantity_total", int(base_orders["quantity"].sum()), "dataset_description", [], "raw_clean", git_commit)
    _add_number(numbers, "dataset.volunteers.total", int(len(base_vols)), "dataset_description", [], "raw_clean", git_commit)
    _add_number(numbers, "dataset.volunteers.capacity_mean", round(float(base_vols["capacity"].mean()), 2), "dataset_description", [], "raw_clean", git_commit)
    _add_number(numbers, "dataset.volunteers.capacity_total", int(base_vols["capacity"].sum()), "dataset_description", [], "raw_clean", git_commit)
    _add_number(numbers, "dataset.volunteers.available_slots_30m", int(default_kpis.available_slots), "dataset_description", [], sid, git_commit)

    # Default scenario single-run deterministic metrics
    _add_number(numbers, "default_run.total_slots", int(default_res.total_slots), "default_single_run", [42], sid, git_commit)
    _add_number(numbers, "default_run.feasible_edges", int(default_res.feasible_edges), "default_single_run", [42], sid, git_commit)
    _add_number(numbers, "default_run.assigned_orders", int(default_kpis.assigned_orders), "default_single_run", [42], sid, git_commit)
    _add_number(numbers, "default_run.unassigned_orders", int(default_kpis.unassigned_orders), "default_single_run", [42], sid, git_commit)
    for kpi_key in KPI_KEYS:
        _add_number(numbers, f"default_run.{kpi_key}", default_kpis.to_dict()[kpi_key], "default_single_run", [42], sid, git_commit)

    # 30-seed baseline numbers
    for m in ALL_POLICIES:
        for kpi_key in KPI_KEYS:
            st = baselines["methods"][m][kpi_key]
            _add_number(numbers, f"baseline.{m}.{kpi_key}.mean", st["mean"], "baseline_comparison", SEEDS_30, "multi_seed_30", git_commit)
            _add_number(numbers, f"baseline.{m}.{kpi_key}.ci_half_width", st["ci_half_width"], "baseline_comparison", SEEDS_30, "multi_seed_30", git_commit)

    # Paired Wilcoxon numbers
    for row in paired_summary:
        kpi_key = row["kpi"]
        _add_number(numbers, f"paired_lsa_vs_edf.{kpi_key}.mean_diff", row["mean_diff_lsa_minus_edf"], "paired_comparison", SEEDS_30, "multi_seed_30", git_commit)
        _add_number(numbers, f"paired_lsa_vs_edf.{kpi_key}.p_value", row["p_value"], "paired_comparison", SEEDS_30, "multi_seed_30", git_commit)
        _add_number(numbers, f"paired_lsa_vs_edf.{kpi_key}.rank_biserial_r", row["rank_biserial_r"], "paired_comparison", SEEDS_30, "multi_seed_30", git_commit)
        _add_number(numbers, f"paired_lsa_vs_edf.{kpi_key}.cohen_dz", row["cohen_dz"], "paired_comparison", SEEDS_30, "multi_seed_30", git_commit)

    # Sweep, supply, ablation, shelf-life, hourly, scalability deterministic counts
    for pt in sweep["points"]:
        tag = f"w{int(round(pt['urgency_weight'] * 10))}"
        _add_number(numbers, f"sweep.{tag}.spoiled", pt["perishable_spoiled_count"], "urgency_sweep", [42], sid, git_commit)
        _add_number(numbers, f"sweep.{tag}.mean_volunteer_km", pt["mean_volunteer_km"], "urgency_sweep", [42], sid, git_commit)

    for srow in supply["results"]:
        sm = srow["slot_minutes"]
        for m in ("slot_lsa", "edf"):
            _add_number(numbers, f"supply.{sm}m.{m}.perishable_served_pct", srow["methods"][m]["perishable_served_pct"], "supply_sensitivity", [42], f"slot_{sm}m", git_commit)
            _add_number(numbers, f"supply.{sm}m.{m}.served_pct", srow["methods"][m]["served_pct"], "supply_sensitivity", [42], f"slot_{sm}m", git_commit)

    for v in ablation["variants"]:
        vn = v["variant"]
        _add_number(numbers, f"ablation.{vn}.perishable_spoiled_count", v["kpis"]["perishable_spoiled_count"], "weight_ablation", [42], sid, git_commit)
        _add_number(numbers, f"ablation.{vn}.mean_volunteer_km", v["kpis"]["mean_volunteer_km"], "weight_ablation", [42], sid, git_commit)

    for srow in shelf_life_rows:
        mtag = str(srow["multiplier"]).replace(".", "_")
        meth = srow["method"]
        _add_number(numbers, f"shelf_life.x{mtag}.{meth}.perishable_served_pct.mean", srow["perishable_served_pct"]["mean"], "shelf_life_sensitivity", SEEDS_30, f"shelf_x{mtag}", git_commit)
        _add_number(numbers, f"shelf_life.x{mtag}.{meth}.perishable_spoiled_count.mean", srow["perishable_spoiled_count"]["mean"], "shelf_life_sensitivity", SEEDS_30, f"shelf_x{mtag}", git_commit)

    for hrow in hourly_rows:
        hr = hrow["hour_window"][:2]
        _add_number(numbers, f"hourly.h{hr}.ready_perishables", hrow["perishable_ready_count"], "hourly_perishables", [42], sid, git_commit)
        _add_number(numbers, f"hourly.h{hr}.slot_lsa_served", hrow["slot_lsa_served"], "hourly_perishables", [42], sid, git_commit)

    for scrow in scalability_rows:
        n_ord = scrow["n_orders"]
        _add_number(numbers, f"scalability.n{n_ord}.feasible_edges", scrow["feasible_edges"], "scalability_synthetic", [42], sid, git_commit)
        _add_number(numbers, f"scalability.n{n_ord}.served_orders", scrow["served_orders"], "scalability_synthetic", [42], sid, git_commit)

    numbers_path = out_dir / "numbers.json"
    numbers_path.write_text(json.dumps(numbers, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 6. Build DataFrames and write CSV + MD + TeX tables
    dataset_df = pd.DataFrame(
        [
            {"Entity": "Orders (Total)", "Value": len(base_orders), "Details": "0 dropped during cleaning; Pittsburgh FoodGo CSV", "Provenance": "Real"},
            {"Entity": "Orders (Perishable)", "Value": f"{int(base_orders['perishable'].sum())} ({base_orders['perishable'].mean()*100:.1f}%)", "Details": "Raw window 09:00-17:00 for all rows", "Provenance": "Real"},
            {"Entity": "Orders (Non-Perishable)", "Value": f"{int((~base_orders['perishable']).sum())} ({(~base_orders['perishable']).mean()*100:.1f}%)", "Details": "Raw window 09:00-17:00 for all rows", "Provenance": "Real"},
            {"Entity": "Order Quantity", "Value": f"mean {base_orders['quantity'].mean():.2f} (min {int(base_orders['quantity'].min())}, max {int(base_orders['quantity'].max())})", "Details": f"Total {int(base_orders['quantity'].sum())} units", "Provenance": "Real"},
            {"Entity": "Volunteers (Total)", "Value": len(base_vols), "Details": "3 shift patterns: 08-12, 11-15, 14-18", "Provenance": "Real"},
            {"Entity": "Volunteer Capacity", "Value": f"mean {base_vols['capacity'].mean():.2f} (min {int(base_vols['capacity'].min())}, max {int(base_vols['capacity'].max())})", "Details": f"Total single-trip capacity {int(base_vols['capacity'].sum())}", "Provenance": "Real"},
            {"Entity": "Available 30m Volunteer-Slots", "Value": default_kpis.available_slots, "Details": "Across 16 slots (09:00-17:00)", "Provenance": "Real shifts / Scenario grid"},
        ]
    )
    _write_table_bundle(dataset_df, tables_dir, "dataset_description", "FoodGo Cleaned Dataset Summary")

    scen_df = pd.DataFrame(
        [
            {"Parameter": "mode", "Value": default_cfg.mode, "Provenance": "Simulated"},
            {"Parameter": "default_seed", "Value": default_cfg.seed, "Provenance": "Simulated"},
            {"Parameter": "evaluation_seeds", "Value": "42..71 (30 seeds)", "Provenance": "Simulated"},
            {"Parameter": "day_window", "Value": "09:00-17:00", "Provenance": "Real / Config"},
            {"Parameter": "slot_minutes", "Value": f"{default_cfg.slot_minutes} (16 slots)", "Provenance": "Config"},
            {"Parameter": "ready_window", "Value": "09:00-15:00 (15m step)", "Provenance": "Simulated"},
            {"Parameter": "shelf_life_choices_min", "Value": "90, 120, 180, 240", "Provenance": "Simulated"},
            {"Parameter": "shelf_life_probs", "Value": "0.25, 0.35, 0.25, 0.15", "Provenance": "Simulated"},
            {"Parameter": "use_end_location", "Value": str(default_cfg.use_end_location), "Provenance": "Config"},
            {"Parameter": "weights", "Value": "distance=0.35, freshness=0.25, capacity=0.20, urgency=0.20", "Provenance": "Config"},
        ]
    )
    _write_table_bundle(scen_df, tables_dir, "scenario_parameters", "Default Scenario Parameters (Simulated Windows)")

    baseline_rows = []
    for m in ALL_POLICIES:
        row: dict[str, Any] = {"Method": m}
        for kpi_key, col_label, dec in (
            ("served_pct", "Served %", 2),
            ("perishable_served_pct", "Perish Saved %", 2),
            ("perishable_spoiled_count", "Spoiled", 2),
            ("mean_freshness_at_pickup", "Freshness", 3),
            ("mean_wait_min_perishable", "Wait P (m)", 1),
            ("mean_wait_min_non_perishable", "Wait NP (m)", 1),
            ("mean_volunteer_km", "Vol km", 2),
            ("slot_utilisation", "Slot Util", 3),
            ("load_gini", "Load Gini", 4),
        ):
            st = baselines["methods"][m][kpi_key]
            row[col_label] = f"{st['mean']:.{dec}f} +/- {st['ci_half_width']:.{dec}f}"
        baseline_rows.append(row)
    baseline_df = pd.DataFrame(baseline_rows)
    _write_table_bundle(baseline_df, tables_dir, "baseline_comparison", "30-Seed Baseline Comparison (Mean +/- 95% Student's t CI, Simulated)")

    ablation_df = pd.DataFrame(
        [
            {
                "Variant": v["variant"],
                "Weights (D/F/C/U)": f"{v['weights']['distance']:.2f}/{v['weights']['freshness']:.2f}/{v['weights']['capacity']:.2f}/{v['weights']['urgency']:.2f}",
                "Served %": f"{v['kpis']['served_pct']:.2f}",
                "Perish Saved %": f"{v['kpis']['perishable_served_pct']:.2f}",
                "Spoiled": v["kpis"]["perishable_spoiled_count"],
                "Freshness": f"{v['kpis']['mean_freshness_at_pickup']:.4f}",
                "Vol km": f"{v['kpis']['mean_volunteer_km']:.2f}",
                "Delta Spoiled": f"{v['delta_vs_default']['perishable_spoiled_count']:+.0f}",
                "Delta Vol km": f"{v['delta_vs_default']['mean_volunteer_km']:+.2f}",
            }
            for v in ablation["variants"]
        ]
    )
    _write_table_bundle(ablation_df, tables_dir, "weight_ablation", "Weight Ablation on Simulated Seed 42")

    supply_df = pd.DataFrame(
        [
            {
                "Slot (m)": r["slot_minutes"],
                "Avail Slots": r["available_slots"],
                "Method": m,
                "Served %": f"{r['methods'][m]['served_pct']:.2f}",
                "Perish Saved %": f"{r['methods'][m]['perishable_served_pct']:.2f}",
                "Spoiled": r["methods"][m]["perishable_spoiled_count"],
                "Vol km": f"{r['methods'][m]['mean_volunteer_km']:.2f}",
                "Slot Util": f"{r['methods'][m]['slot_utilisation']:.4f}",
            }
            for r in supply["results"]
            for m in ALL_POLICIES
        ]
    )
    _write_table_bundle(supply_df, tables_dir, "supply_sensitivity", "Supply Sensitivity Across Slot Duration (Seed 42, Simulated)")

    shelf_df = pd.DataFrame(
        [
            {
                "Multiplier": f"x{r['multiplier']}",
                "Shelf Lives (m)": r["shelf_life_choices_min"],
                "Method": r["method"],
                "Perish Saved %": f"{r['perishable_served_pct']['mean']:.2f} +/- {r['perishable_served_pct']['ci_half_width']:.2f}",
                "Spoiled": f"{r['perishable_spoiled_count']['mean']:.2f} +/- {r['perishable_spoiled_count']['ci_half_width']:.2f}",
                "Vol km": f"{r['mean_volunteer_km']['mean']:.2f} +/- {r['mean_volunteer_km']['ci_half_width']:.2f}",
                "Freshness": f"{r['mean_freshness_at_pickup']['mean']:.3f} +/- {r['mean_freshness_at_pickup']['ci_half_width']:.3f}",
            }
            for r in shelf_life_rows
        ]
    )
    _write_table_bundle(shelf_df, tables_dir, "shelf_life_sensitivity", "Shelf-Life Sensitivity Across 30 Simulated Seeds")

    paired_df = pd.DataFrame(paired_summary)
    _write_table_bundle(paired_df, tables_dir, "paired_comparison", "Paired Wilcoxon Signed-Rank Test: slot_lsa minus edf (30 Seeds)")

    scalability_df = pd.DataFrame(scalability_rows)
    _write_table_bundle(scalability_df, tables_dir, "scalability", "Synthetic Scalability Benchmark (Jittered Replication)")

    hourly_df = pd.DataFrame(hourly_rows)
    _write_table_bundle(hourly_df, tables_dir, "hourly_perishables", "Perishable Orders Ready vs. Served by Hour (Seed 42, Simulated)")

    # Load balance table (30-seed Gini + seed 42 load summary)
    load_rows = []
    for m in ALL_POLICIES:
        res_m = run_baseline_policy(m, scen_vols, scen_orders, cfg=default_cfg, random_seed=42)
        cnts = Counter(a.volunteer_id for a in res_m.assignments)
        loads = [cnts.get(int(vid), 0) for vid in scen_vols["volunteer_id"].tolist()]
        g_st = baselines["methods"][m]["load_gini"]
        load_rows.append(
            {
                "Method": m,
                "30-Seed Gini (mean +/- CI)": f"{g_st['mean']:.4f} +/- {g_st['ci_half_width']:.4f}",
                "Seed 42 Min Orders": min(loads),
                "Seed 42 Median Orders": float(np.median(loads)),
                "Seed 42 Max Orders": max(loads),
            }
        )
    load_df = pd.DataFrame(load_rows)
    _write_table_bundle(load_df, tables_dir, "load_balance", "Volunteer Load Balance and Gini Coefficient")

    total_script_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
    runtime_df = pd.DataFrame(
        [
            {"Stage": "Cleaning pipeline (500 orders, 50 volunteers)", "Duration_ms": clean_ms},
            {"Stage": "Exact slot_lsa solve (default N=500, V=50)", "Duration_ms": default_solve_ms},
            {"Stage": "Order explanation (3 counterfactual re-solves)", "Duration_ms": explain_ms},
            {"Stage": "Core evaluation suite (30-seed + sweep + supply + ablation)", "Duration_ms": eval_ms},
            {"Stage": "Tableau CSV export (8 CSVs)", "Duration_ms": export_ms},
            {"Stage": "Scalability N=5000 (synthetic)", "Duration_ms": scalability_rows[-1]["solve_time_ms"]},
        ]
    )
    _write_table_bundle(runtime_df, tables_dir, "runtime", "Observed Pipeline and Solver Runtimes")

    # 7. Render all figures
    _plot_figures(
        figures_dir=figures_dir,
        baselines=baselines,
        sweep=sweep,
        supply=supply,
        per_seed_diffs=per_seed_diffs,
        scen_orders=scen_orders,
        scen_vols=scen_vols,
        default_res=default_res,
        scalability_rows=scalability_rows,
    )

    # 8. Auto-generate RESULTS.md
    results_md = f"""# ServeBeforeSpoil Reproducible Results

- **Git commit:** `{git_commit}`
- **Default Scenario ID:** `{sid}` (`mode="simulated"`, `seed=42`, `slot_minutes=30`, `use_end_location=True`)
- **Multi-seed Evaluation:** `30` simulated scenario seeds (`42..71`)
- **Provenance:** Every deterministic scalar cited here is stored in `docs/results/numbers.json` with experiment name, seeds, `scenario_id`, and `git_commit`.

---

## 1. Dataset Description
{_df_to_markdown(dataset_df)}

## 2. Simulated Scenario Parameters
{_df_to_markdown(scen_df)}

## 3. Baseline Comparison (30 Simulated Seeds, Mean +/- 95% Student's t CI)
{_df_to_markdown(baseline_df)}

## 4. Paired Comparison: `slot_lsa` vs. `edf` (30 Seeds, Wilcoxon Signed-Rank)
{_df_to_markdown(paired_df)}

## 5. Weight Ablation (Seed 42, Simulated)
{_df_to_markdown(ablation_df)}

## 6. Supply Sensitivity (Slot Duration 15m–60m, Seed 42, Simulated)
{_df_to_markdown(supply_df)}

## 7. Shelf-Life Sensitivity (x0.5, x1.0, x1.5 across 30 Simulated Seeds)
{_df_to_markdown(shelf_df)}

## 8. Perishable Orders Ready vs. Served by Hour (Seed 42, Simulated)
{_df_to_markdown(hourly_df)}

## 9. Volunteer Load Balance (Gini Coefficient)
{_df_to_markdown(load_df)}

## 10. Synthetic Scalability (Jittered Replication, Seed 42)
{_df_to_markdown(scalability_df)}

## 11. Observed Runtime Breakdown
{_df_to_markdown(runtime_df)}

---

## 12. Figures

- `figures/fig1_baseline_comparison.png` (`.svg`): Mean and 95% CI bars for perishables saved (%) and volunteer route km across all six policies over 30 simulated seeds.
- `figures/fig2_urgency_tradeoff.png` (`.svg`): Spoiled perishable count versus mean volunteer km as urgency weight increases from 0.0 to 1.0 on seed 42.
- `figures/fig3_supply_sensitivity.png` (`.svg`): Perishables saved (%) across slot durations of 15, 20, 30, 45, and 60 minutes for all six policies.
- `figures/fig4_paired_differences.png` (`.svg`): Per-seed differences (`slot_lsa - edf`) across seeds 42–71 for perishables saved (pp) and mean volunteer km.
- `figures/fig5_dispatch_timeline.png` (`.svg`): Volunteer shift-by-slot schedule for `slot_lsa` on seed 42 showing perishable, standard, idle, and outside-shift cells.
- `figures/fig6_scalability.png` (`.svg`): Log-log runtime scaling of `solve_slot_assignment` across synthetic order counts `N` in `{{500, 1000, 2000, 5000}}`.
- `figures/fig7_map_screenshot.png`: Dashboard map view showing 50 volunteer starts, served perishable/standard orders, unassigned markers, and selected route line.
- `figures/fig8_explain_panel_screenshot.png`: Counterfactual order explanation panel showing summary, weighted component stacked bars, and opportunity cost table.

---

## Reproduction Commands

```bash
make setup
make results
```
"""
    results_md_path = out_dir / "RESULTS.md"
    results_md_path.write_text(results_md, encoding="utf-8")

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
    args = parser.parse_args(argv)
    summary = generate_all_results(args.out)
    print(
        f"Generated {summary['numbers_count']} numbers, tables, figures, and RESULTS.md "
        f"in {summary['out_dir']} ({summary['runtime_ms'] / 1000.0:.2f}s)"
    )


if __name__ == "__main__":
    main()

"""Export static PNG and SVG figures from the ServeBeforeSpoil backend API for papers and slides."""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections import Counter
from pathlib import Path

import httpx
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "figures"


class ApiClientAdapter:
    """Uniform client wrapper supporting either live HTTP (httpx) or in-process TestClient."""

    def __init__(self, base_url: str, in_process: bool) -> None:
        self._in_process = in_process
        if in_process:
            if str(BACKEND_DIR) not in sys.path:
                sys.path.insert(0, str(BACKEND_DIR))
            from fastapi.testclient import TestClient

            from app.main import app

            self._client = TestClient(app)
        else:
            self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=30.0)

    def get_json(self, path: str) -> dict:
        resp = self._client.get(path)
        resp.raise_for_status()
        return resp.json()

    def post_json(self, path: str, payload: dict | None = None) -> dict:
        resp = self._client.post(path, json=payload)
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        if hasattr(self._client, "close"):
            self._client.close()


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, svg_path]


def export_score_histogram(
    assignments: list[dict], metrics: dict, out_dir: Path
) -> list[Path]:
    scores = [a["total_score"] for a in assignments]
    bins = [i * 0.1 for i in range(11)]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.hist(scores, bins=bins, color="#2563eb", edgecolor="#1e3a8a", alpha=0.9)
    mean_score = sum(scores) / len(scores) if scores else 0.0
    ax.axvline(mean_score, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Mean = {mean_score:.3f}")
    ax.set_title(
        "Assignment Total Score Distribution\n"
        f"(Assigned: {metrics['pct_orders_assigned']:.1f}%, Avg Distance Score: {metrics['avg_distance_score']:.3f})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Composite Match Score [0, 1]", fontsize=10)
    ax.set_ylabel("Number of Assignments", fontsize=10)
    ax.set_xticks(bins)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True)
    fig.tight_layout()
    return _save_both(fig, out_dir, "fig1_score_histogram")


def export_perishability_chart(
    orders: list[dict], metrics: dict, out_dir: Path
) -> list[Path]:
    perishable = sum(1 for o in orders if o["perishable"])
    non_perishable = len(orders) - perishable
    labels = ["Perishable", "Non-Perishable"]
    counts = [perishable, non_perishable]
    colors = ["#d97706", "#2563eb"]

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    bars = ax.bar(labels, counts, color=colors, width=0.5, edgecolor="#1e293b", linewidth=0.7)
    total = max(1, len(orders))
    for bar, count in zip(bars, counts, strict=True):
        pct = count / total * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 8,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_title(
        "Order Counts by Perishability\n"
        f"(Perishable Covered Within Pickup Window: {metrics['pct_perishable_within_pickup_window']:.1f}%)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Order Category", fontsize=10)
    ax.set_ylabel("Order Count", fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    return _save_both(fig, out_dir, "fig2_orders_perishability")


def export_volunteer_stacked_chart(
    volunteers: list[dict], assignments: list[dict], metrics: dict, out_dir: Path
) -> list[Path]:
    assigned_counts = Counter(a["volunteer_id"] for a in assignments)
    sorted_vols = sorted(volunteers, key=lambda v: v["volunteer_id"])

    labels = [f"V{v['volunteer_id']}" for v in sorted_vols]
    assigned = [assigned_counts.get(v["volunteer_id"], 0) for v in sorted_vols]
    capacities = [v["capacity"] for v in sorted_vols]

    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = list(range(len(labels)))
    ax.bar(x, assigned, label="Assigned Orders (10 Rounds)", color="#2563eb")
    ax.bar(x, capacities, bottom=assigned, label="Single-Trip Capacity", color="#94a3b8")

    ax.set_title(
        "Assigned Orders vs. Capacity per Volunteer\n"
        f"(Volunteer Utilization: {metrics['volunteer_utilization_rate']:.1f}%, "
        f"Avg Load/Cap: {metrics['avg_capacity_utilization_pct']:.1f}%)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Volunteer ID", fontsize=10)
    ax.set_ylabel("Orders / Vehicle Capacity", fontsize=10)
    max_height = max((a + c for a, c in zip(assigned, capacities, strict=True)), default=10)
    ax.set_ylim(0, max_height * 1.22)
    ax.set_xticks(x[::2])
    ax.set_xticklabels(labels[::2], rotation=45, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=2, frameon=True)
    fig.tight_layout()
    return _save_both(fig, out_dir, "fig3_volunteer_assigned_vs_capacity")


def export_explainability_panel(
    explain: dict, order: dict, out_dir: Path
) -> list[Path]:
    chosen = explain["chosen"]
    runner_ups = explain["runner_ups"]

    fig = plt.figure(figsize=(11.5, 6.2))
    fig.subplots_adjust(top=0.82)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.15], width_ratios=[1.05, 1.25], hspace=0.42, wspace=0.28)

    fig.suptitle(
        f"Match Explanation: Order #{explain['request_id']}  |  "
        f"Assigned to Volunteer V{chosen['volunteer_id']} (Slot {explain['slot_start'][:5]}, Wave {explain['wave']})\n"
        f"Quantity: {order['quantity']}  •  "
        f"{'Perishable' if order['perishable'] else 'Non-Perishable'}  •  "
        f"Route Distance: {chosen['distance_km']:.2f} km  •  "
        f"Composite Total Score: {chosen['total_score']:.3f}",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    # Top-left: Chosen volunteer component horizontal bar chart
    ax_bar = fig.add_subplot(gs[:, 0])
    comp_names = ["Order Urgency", "Capacity Match", "Freshness", "Proximity (Distance)"]
    comp_vals = [
        chosen["urgency_score"],
        chosen["capacity_score"],
        chosen["freshness_score"],
        chosen["distance_score"],
    ]
    comp_colors = ["#d97706", "#7c3aed", "#059669", "#2563eb"]
    bars = ax_bar.barh(comp_names, comp_vals, color=comp_colors, height=0.52)
    ax_bar.set_xlim(0, 1.12)
    ax_bar.set_title(f"Chosen Volunteer (V{chosen['volunteer_id']}) Component Scores", fontsize=10.5, fontweight="bold")
    ax_bar.set_xlabel("Normalized Component Score [0, 1]", fontsize=9.5)
    ax_bar.grid(axis="x", linestyle=":", alpha=0.6)
    for bar, val in zip(bars, comp_vals, strict=True):
        ax_bar.text(val + 0.02, bar.get_y() + bar.get_height() / 2.0, f"{val:.3f}", va="center", fontsize=9.5, fontweight="bold")

    # Top-right: Side-by-side comparison table
    ax_tbl = fig.add_subplot(gs[0, 1])
    ax_tbl.axis("off")
    ax_tbl.set_title("Side-by-Side Candidate Comparison", fontsize=10.5, fontweight="bold", pad=6)

    col_labels = ["Metric", f"Chosen (V{chosen['volunteer_id']})"] + [
        f"#{ru['rank']} (V{ru['volunteer_id']})" for ru in runner_ups
    ]
    rows = [
        ["Total Score", f"{chosen['total_score']:.3f}"] + [f"{ru['total_score']:.3f}" for ru in runner_ups],
        ["Proximity", f"{chosen['distance_score']:.3f}"] + [f"{ru['distance_score']:.3f}" for ru in runner_ups],
        ["Freshness", f"{chosen['freshness_score']:.3f}"] + [f"{ru['freshness_score']:.3f}" for ru in runner_ups],
        ["Capacity", f"{chosen['capacity_score']:.3f}"] + [f"{ru['capacity_score']:.3f}" for ru in runner_ups],
        ["Urgency", f"{chosen['urgency_score']:.3f}"] + [f"{ru['urgency_score']:.3f}" for ru in runner_ups],
    ]
    table = ax_tbl.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.35)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#f1f5f9")
            cell.set_text_props(weight="bold")
        elif r == 1:
            cell.set_facecolor("#eff6ff")
            cell.set_text_props(weight="bold")

    # Bottom-right: Natural-language runner-up explanations
    ax_txt = fig.add_subplot(gs[1, 1])
    ax_txt.axis("off")
    ax_txt.set_title("Why Not the Runner-Ups?", fontsize=10.5, fontweight="bold", loc="left", pad=6)

    wrapped_blocks = [
        textwrap.fill(f"• {ru['reason']}", width=66) for ru in runner_ups
    ]
    ax_txt.text(
        0.0,
        0.88,
        "\n\n".join(wrapped_blocks),
        va="top",
        ha="left",
        fontsize=9.2,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    return _save_both(fig, out_dir, "fig4_explainability_panel")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export static PNG/SVG figures from ServeBeforeSpoil API."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Running FastAPI server base URL (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Query FastAPI in-process via TestClient instead of a running HTTP server.",
    )
    parser.add_argument(
        "--order-id",
        type=int,
        default=None,
        help="Order RequestID for the explainability panel figure (defaults to first perishable Round 1 order).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for exported PNG/SVG figures.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = ApiClientAdapter(base_url=args.base_url, in_process=args.in_process)

    try:
        orders = client.get_json("/orders?page=1&page_size=500")["items"]
        volunteers = client.get_json("/volunteers?page=1&page_size=500")["items"]
        assignments_res = client.post_json("/assignments")
        assignments = assignments_res["assignments"]
        metrics = client.get_json("/metrics")

        order_by_id = {o["request_id"]: o for o in orders}
        target_order_id = args.order_id
        if target_order_id is None:
            perishable_w1 = next(
                (
                    a["request_id"]
                    for a in assignments
                    if a["wave"] == 1 and order_by_id[a["request_id"]]["perishable"]
                ),
                assignments[0]["request_id"],
            )
            target_order_id = perishable_w1

        explain = client.get_json(f"/assignments/{target_order_id}/explain")
    finally:
        client.close()

    written: list[Path] = []
    written.extend(export_score_histogram(assignments, metrics, args.out_dir))
    written.extend(export_perishability_chart(orders, metrics, args.out_dir))
    written.extend(export_volunteer_stacked_chart(volunteers, assignments, metrics, args.out_dir))
    written.extend(export_explainability_panel(explain, order_by_id[target_order_id], args.out_dir))

    print(f"Exported {len(written)} figure files to {args.out_dir} (explain order #{target_order_id}):")
    for path in written:
        print(f"  - {path.name}")


if __name__ == "__main__":
    main()

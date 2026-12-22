"""Generate portfolio visualizations for Phase 11 from aggregate JSON reports only (no row data)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_progression_series(project_root: Path) -> list[tuple[str, float, str, str]]:
    """Load the 10 development 5-fold pooled AUROC values from saved aggregate JSON records.

    Returns list of (label, pooled_auc, bar_color, text_color).
    """
    baseline = _load_json(project_root / "outputs/reports/baseline_results.json")
    phase7b = _load_json(project_root / "outputs/reports/phase7b_summary.json")
    phase09 = _load_json(project_root / "outputs/reports/phase09_summary.json")

    p3 = baseline["models"]
    p7 = phase7b["full_5fold"]["models"]
    e3_auc = float(phase09["candidates"]["e3_rank_cb_lgbm_lr_w70"]["metrics"]["pooled_oof_auc"])

    return [
        ("Phase 3\nLogReg (Raw)", float(p3["logreg"]["pooled_oof_auc"]), "#94a3b8", "#0f172a"),
        ("Phase 3\nXGB (Raw)", float(p3["xgb"]["pooled_oof_auc"]), "#94a3b8", "#0f172a"),
        ("Phase 3\nLGBM (Raw)", float(p3["lgbm"]["pooled_oof_auc"]), "#64748b", "#ffffff"),
        ("Phase 3\nCatBoost (Raw)", float(p3["catboost"]["pooled_oof_auc"]), "#475569", "#ffffff"),
        ("Phase 5B\nLGBM + F05", float(p7["lgbm_f05"]["pooled_auc_8dp"]), "#38bdf8", "#0f172a"),
        ("Phase 7B\nXGB + F05", float(p7["xgb_f05"]["pooled_auc_8dp"]), "#60a5fa", "#0f172a"),
        ("Phase 7B\nLogReg+F05", float(p7["enhanced_logreg_f05"]["pooled_auc_8dp"]), "#818cf8", "#ffffff"),
        ("Phase 7B\nMLP+F05", float(p7["mlp_cpu_f05"]["pooled_auc_8dp"]), "#a78bfa", "#0f172a"),
        ("Phase 7B\nCatBoost+F05*", float(p7["catboost_f05"]["pooled_auc_8dp"]), "#0f766e", "#ffffff"),
        ("Phase 9\nE3 Rank (dev est.)", e3_auc, "#d97706", "#0f172a"),
    ]


def plot_model_progression(project_root: Path, out_path: Path) -> None:
    """Plot development 5-fold pooled AUROC progression vs one-time holdout score."""
    series = load_progression_series(project_root)
    labels = [s[0] for s in series]
    scores = [s[1] for s in series]
    colors = [s[2] for s in series]
    txt_colors = [s[3] for s in series]

    p10 = _load_json(project_root / "outputs/reports/phase10_holdout_results_retry_001.json")
    cb_holdout = float(p10["metrics"]["comparator_catboost_f05"]["auroc"])

    fig, ax = plt.subplots(figsize=(11.5, 5.7), dpi=160)
    x = np.arange(len(labels))
    bars = ax.bar(x, scores, color=colors, width=0.68, edgecolor="#1e293b", linewidth=0.5)
    ax.axhline(
        cb_holdout,
        color="#be123c",
        linestyle="--",
        linewidth=1.5,
        zorder=4,
        label=f"Phase 10B Holdout: catboost_f05 = {cb_holdout:.6f} (63,000 rows, 1x)",
    )

    ax.set_ylim(0.9520, 0.95625)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0, rotation=18, ha="right")
    ax.set_ylabel("Pooled ROC-AUC", fontsize=10, fontweight="bold")
    ax.set_title(
        "Heart Disease 2026 — Development 5-Fold CV Progression vs. One-Time Holdout\n"
        "(All bars: 567,000 dev rows; Phase 11 full-data 630k refit is unscored)",
        fontsize=11.5,
        fontweight="bold",
        pad=32,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Place labels cleanly inside bar tops so none collide with the dashed holdout line
    for b, val, tcol in zip(bars, scores, txt_colors):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            val - 0.00018,
            f"{val:.4f}",
            ha="center",
            va="top",
            fontsize=7.3,
            color=tcol,
            fontweight="bold",
        )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.5,
    )
    fig.text(
        0.01,
        0.005,
        "* Selected for Phase 11 final unscored refit (simplicity & probability output; DEC-028). "
        "Phase 9 E3 is a nested-weight dev estimate (rank AUROC-only). Synthetic dataset; not clinical validity.",
        fontsize=7.3,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.99])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_holdout_comparison(project_root: Path, out_path: Path) -> None:
    """Plot Phase 10B one-time holdout AUROC and paired bootstrap 95% CI."""
    p10 = _load_json(project_root / "outputs/reports/phase10_holdout_results_retry_001.json")
    cb = p10["metrics"]["comparator_catboost_f05"]
    e3 = p10["metrics"]["candidate_e3_rank_cb_lgbm_lr_w70"]
    paired = p10["metrics"]["paired_comparison_e3_vs_catboost"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: point AUROCs
    names = ["catboost_f05\n(Untuned Single,\nProbabilities)", "e3_rank_cb_lgbm_lr_w70\n(Frozen 3-Model,\nRank AUROC-Only)"]
    vals = [float(cb["auroc"]), float(e3["auroc"])]
    bars = ax1.bar(names, vals, color=["#0f766e", "#d97706"], width=0.52, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_ylim(0.95545, 0.95575)
    ax1.set_ylabel("Holdout ROC-AUC (n = 63,000)", fontsize=9.5, fontweight="bold")
    ax1.set_title("One-Time Holdout AUROC\n(DEC-027)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.000012, f"{v:.6f}", ha="center", fontsize=8.5, fontweight="bold")

    # Right panel: paired delta bootstrap 95% CI
    delta = float(paired["delta_auc"])
    lo = float(paired["ci95_low"])
    hi = float(paired["ci95_high"])
    ax2.axvline(0.0, color="#be123c", linestyle="--", linewidth=1.3, label="Zero difference")
    ax2.errorbar(
        [delta],
        [0],
        xerr=[[delta - lo], [hi - delta]],
        fmt="o",
        color="#1e293b",
        ecolor="#0f766e",
        elinewidth=2.6,
        capsize=7,
        markersize=7,
        label="E3 − CatBoost (95% paired CI)",
    )
    ax2.set_xlim(-0.00005, 0.00003)
    ax2.set_ylim(-0.6, 0.6)
    ax2.set_yticks([])
    ax2.set_xlabel("ΔAUROC (E3 − catboost_f05)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Paired Bootstrap 95% CI\n(B = 500, seed = 42 — spans zero)", fontsize=10.5, fontweight="bold")
    ax2.text(
        delta,
        0.16,
        f"Δ = {delta:+.6f}\nCI95 [{lo:+.6f}, {hi:+.6f}]",
        ha="center",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax2.grid(axis="x", linestyle=":", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.legend(loc="lower center", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    fig.suptitle(
        "Phase 10B Final Holdout Evaluation — No Significant Gain from E3 (No Superiority Claim)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_submission_distribution(project_root: Path, out_path: Path) -> None:
    """Plot final submission probability distribution strictly from aggregate histogram counts."""
    audit = _load_json(project_root / "outputs/reports/phase11_submission_audit.json")
    manifest = _load_json(project_root / "outputs/reports/phase11_manifest.json")
    stats = audit["aggregate_stats"]
    edges = np.asarray(stats["hist_10bin_edges"], dtype=np.float64)
    counts = np.asarray(stats["hist_10bin_counts"], dtype=np.float64)
    widths = np.diff(edges)
    centers = edges[:-1] + widths / 2.0
    train_prev = float(manifest["dataset_summary"]["train_positive_prevalence"])
    pred_mean = float(stats["mean"])

    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=160)
    ax.bar(centers, counts, width=widths * 0.9, color="#0f766e", alpha=0.88, edgecolor="#134e4a", linewidth=0.7)
    ax.axvline(train_prev, color="#be123c", linestyle="--", linewidth=1.6, label=f"Train positive prevalence = {train_prev:.4f}")
    ax.axvline(pred_mean, color="#d97706", linestyle=":", linewidth=1.8, label=f"Mean test probability = {pred_mean:.4f}")

    ax.set_xlabel("Predicted Probability — P(Heart Disease = Presence)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Test Row Count (Total = 270,000)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Phase 11 Final Submission Probability Distribution (Aggregate 10-Bin Counts Only)\n"
        "Original Untuned CatBoost F05 — 5-Fold Full-Data Refit (Unscored, Local Only)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks(np.linspace(0.0, 1.0, 11))
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    summary_txt = (
        f"n = {audit['n_rows']:,} | unique = {stats['n_unique_scores']:,}\n"
        f"min = {stats['min']:.5f} | median = {stats['q50']:.5f}\n"
        f"max = {stats['max']:.5f} | std = {stats['std']:.5f}"
    )
    ax.text(
        0.50,
        0.84,
        summary_txt,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def generate_all(project_root: Path) -> list[Path]:
    reports_dir = project_root / "outputs" / "reports"
    p1 = reports_dir / "phase11_model_progression.png"
    p2 = reports_dir / "phase11_holdout_comparison.png"
    p3 = reports_dir / "phase11_submission_distribution.png"
    plot_model_progression(project_root, p1)
    plot_holdout_comparison(project_root, p2)
    plot_submission_distribution(project_root, p3)
    return [p1, p2, p3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Phase 11 portfolio visualizations (aggregate data only).")
    parser.add_argument(
        "--only",
        choices=("all", "progression", "holdout", "submission"),
        default="all",
        help="Regenerate only the specified chart or all charts.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    reports_dir = root / "outputs" / "reports"
    if args.only == "all":
        outs = generate_all(root)
    elif args.only == "progression":
        p = reports_dir / "phase11_model_progression.png"
        plot_model_progression(root, p)
        outs = [p]
    elif args.only == "holdout":
        p = reports_dir / "phase11_holdout_comparison.png"
        plot_holdout_comparison(root, p)
        outs = [p]
    else:
        p = reports_dir / "phase11_submission_distribution.png"
        plot_submission_distribution(root, p)
        outs = [p]
    for p in outs:
        print(f"Saved: {p}")

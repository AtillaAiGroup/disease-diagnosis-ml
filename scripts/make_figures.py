#!/usr/bin/env python3
"""Regenerate docs/assets/{results,architecture}.svg from a real pipeline run.

Style: clinical journal figure — white, slate + muted rose, thin rules,
no decoration.  Every number is measured by ``run_pipeline(n=800, seed=42)``
(the README defaults) on SYNTHETIC data in this process.  This is a
teaching demo, not a medical device; the figures say so.

Usage (matplotlib is a figures-only dependency, not a runtime one):
    pip install -e ".[figures]"
    python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from disease_diagnosis_ml import run_pipeline

OUT = ROOT / "docs" / "assets"
INK, SLATE, ROSE, PALE, GRID, MUTED = (
    "#1f2937", "#475569", "#b23a48", "#f6e8ea", "#e5e7eb", "#6b7280")
FEATURE_LABEL = {
    "age_years": "Age", "sex_female": "Sex (female)", "bmi": "BMI",
    "systolic_bp": "Systolic BP", "fasting_glucose": "Fasting glucose",
    "total_cholesterol": "Total cholesterol", "smoker": "Smoker",
    "family_history": "Family history",
}


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "text.color": INK, "axes.edgecolor": "#cbd5e1",
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "svg.fonttype": "none", "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def results(r) -> None:
    m, d = r["test_metrics"], r["data"]
    fig = plt.figure(figsize=(12, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.1],
                          left=0.05, right=0.98, top=0.78, bottom=0.15,
                          wspace=0.30)
    fig.text(0.045, 0.935, "Synthetic disease-risk pipeline — held-out test set",
             fontsize=15, fontweight="bold", color=INK)
    fig.text(0.045, 0.878,
             f"SYNTHETIC data (seed {r['seed']}) · {d['n_train']} train / "
             f"{d['n_test']} test · prevalence {d['prevalence_test']:.2f} · "
             f"ROC AUC {m['roc_auc']:.3f} · Brier {m['brier_score']:.3f} · "
             f"ECE {m['ece']:.3f} — not clinical evidence",
             fontsize=9.5, color=ROSE)

    # --- calibration: observed vs predicted, bubble = bin size ---
    ax = fig.add_subplot(gs[0])
    bins = [b for b in r["calibration_bins"] if b["count"]]
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls="--",
            label="perfect calibration")
    ax.scatter([b["mean_predicted"] for b in bins],
               [b["observed_rate"] for b in bins],
               s=[28 + 7 * b["count"] for b in bins], c=ROSE, alpha=0.78,
               edgecolors="white", linewidths=0.8, zorder=4)
    for b in bins:
        ax.annotate(str(b["count"]),
                    (b["mean_predicted"], b["observed_rate"]),
                    ha="center", va="center", fontsize=7.5, color="white",
                    fontweight="bold", zorder=5)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("mean predicted probability", fontsize=9.5)
    ax.set_ylabel("observed rate", fontsize=9.5)
    ax.set_title("Calibration (bubble label = bin n)", fontsize=11,
                 loc="left", fontweight="bold")
    ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5)
    leg = ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for t in leg.get_texts():
        t.set_color(MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # --- threshold trade-off from the pipeline's own threshold table ---
    ax = fig.add_subplot(gs[1])
    tt = r["threshold_table"]
    thr = [t["threshold"] for t in tt]
    ax.plot(thr, [t["sensitivity"] for t in tt], color=ROSE, lw=2.4,
            marker="o", ms=4.5, label="sensitivity")
    ax.plot(thr, [t["specificity"] for t in tt], color=SLATE, lw=2.4,
            marker="s", ms=4.5, label="specificity")
    ax.axvline(r["threshold"], color=MUTED, lw=1.2, ls=":")
    ax.annotate(f"reported threshold {r['threshold']:.1f}\n"
                f"sens {m['sensitivity']:.2f} · spec {m['specificity']:.2f}",
                (r["threshold"], m["sensitivity"]), xytext=(0.53, 0.72),
                fontsize=8.8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.0),
                bbox=dict(boxstyle="round,pad=0.35", fc=PALE, ec="none"))
    ax.set_xlabel("decision threshold", fontsize=9.5)
    ax.set_ylabel("rate on test set", fontsize=9.5)
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Threshold trade-off", fontsize=11, loc="left",
                 fontweight="bold")
    ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5)
    leg = ax.legend(frameon=False, fontsize=9, loc="lower left")
    for t in leg.get_texts():
        t.set_color(INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # --- standardised coefficients (per-SD log-odds) ---
    ax = fig.add_subplot(gs[2])
    coefs = sorted(r["coefficients"],
                   key=lambda c: c["coefficient_standardised"])
    bars = ax.barh([FEATURE_LABEL.get(c["feature"], c["feature"]) for c in coefs],
                   [c["coefficient_standardised"] for c in coefs],
                   color=[ROSE if c["coefficient_standardised"] >= 0 else SLATE
                          for c in coefs], height=0.58)
    ax.axvline(0, color=INK, lw=1.0)
    for bar, c in zip(bars, coefs):
        v = c["coefficient_standardised"]
        ax.text(v + 0.03 if v >= 0 else 0.03,
                bar.get_y() + bar.get_height() / 2, f"{v:+.2f}",
                va="center", ha="left", fontsize=9)
    ax.set_xlim(-0.22, 1.28)
    ax.set_xlabel("standardised coefficient (log-odds per 1 SD)", fontsize=9.5)
    ax.set_title("What the model learned", fontsize=11, loc="left",
                 fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    fig.savefig(OUT / "results.svg")
    plt.close(fig)


def architecture(r) -> None:
    d, m = r["data"], r["test_metrics"]
    fig, ax = plt.subplots(figsize=(12, 3.9))
    ax.set_axis_off(); ax.set_xlim(0, 12); ax.set_ylim(0, 3.9)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    ax.text(0.15, 3.62, "Pipeline with leakage and fairness guardrails",
            fontsize=15, fontweight="bold")
    ax.text(0.15, 3.28, "Synthetic data only — a teaching demo, not a "
            "medical device. Standardisation uses training statistics only.",
            fontsize=9.5, color=ROSE)
    steps = [
        ("Synthetic cohort", f"n={d['n_total']} · seed {r['seed']}\n"
         f"prevalence {d['prevalence_total']:.2f}"),
        ("Stratified split", f"{d['n_train']} train\n{d['n_test']} test"),
        ("Standardise", "z-score from\ntrain only (no leak)"),
        ("Logistic regression", "from scratch · GD\nL2, intercept free"),
        ("Evaluate", f"AUC {m['roc_auc']:.3f} · Brier {m['brier_score']:.3f}\n"
         f"TP {m['tp']} FP {m['fp']} TN {m['tn']} FN {m['fn']}"),
        ("Audit + report", "calibration · thresholds\nsubgroups · model card"),
    ]
    w, gap, y, h = 1.72, 0.24, 0.85, 1.8
    for i, (title, sub) in enumerate(steps):
        x = 0.15 + i * (w + gap)
        guard = i in (2, 5)
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=PALE if guard else "white", ec=ROSE if guard else SLATE,
            lw=1.6 if guard else 1.2))
        ax.text(x + w / 2, y + h - 0.45, title, ha="center", va="center",
                fontsize=10, fontweight="bold",
                color=ROSE if guard else INK)
        ax.text(x + w / 2, y + 0.55, sub, ha="center", va="center",
                fontsize=8.7, color=SLATE)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch(
                (x + w + 0.02, y + h / 2), (x + w + gap - 0.02, y + h / 2),
                arrowstyle="-|>", mutation_scale=14, color=SLATE, lw=1.6))
    ax.text(0.15, 0.45, "Rose = guardrail step.  Modules: data.py → "
            "pipeline.py (split/standardise) → model.py → metrics.py → "
            "report.py / model_card.py / web.py",
            fontsize=9, color=MUTED)
    fig.savefig(OUT / "architecture.svg")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    r = run_pipeline(n=800, seed=42)
    results(r)
    architecture(r)
    m = r["test_metrics"]
    print(f"auc={m['roc_auc']:.4f} brier={m['brier_score']:.4f} "
          f"ece={m['ece']:.4f} sens={m['sensitivity']:.3f} "
          f"spec={m['specificity']:.3f}")
    print(f"wrote {OUT}/results.svg and {OUT}/architecture.svg")


if __name__ == "__main__":
    main()

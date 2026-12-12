"""Markdown report rendering for a pipeline result dict.

The SYNTHETIC label and the not-a-medical-device disclaimer are rendered at
the top *and* bottom of every report, so an excerpt copied elsewhere still
carries its context.

⚠️ Synthetic demo data only.  Not a medical device; not for diagnosis.
"""

from __future__ import annotations

from typing import Optional

__all__ = ["render_markdown"]


def _fmt(value: Optional[float], digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _subgroup_table(title: str, groups: dict) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| Group | N | Prevalence | AUC | Sensitivity | Specificity | PPV | NPV | Selection rate | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, g in groups.items():
        lines.append(
            f"| {name} | {g['n']} | {_fmt(g['prevalence'])} | "
            f"{_fmt(g['roc_auc'])} | {_fmt(g['sensitivity'])} | "
            f"{_fmt(g['specificity'])} | {_fmt(g['ppv'])} | {_fmt(g['npv'])} | "
            f"{_fmt(g['selection_rate'])} | {_fmt(g['brier'])} |"
        )
    lines.append("")
    return lines


def render_markdown(result: dict) -> str:
    """Render the full evaluation report (Markdown) from ``run_pipeline``."""
    d, t, m = result["data"], result["training"], result["test_metrics"]
    lines: list[str] = [
        "# Disease-risk model report (SYNTHETIC demo)",
        "",
        f"> **{result['synthetic_label']}**",
        f">",
        f"> ⚠️ **{result['disclaimer']}**",
        "",
        "## Data (synthetic, generated in-code)",
        "",
        f"- Records: {d['n_total']} total "
        f"({d['n_train']} train / {d['n_test']} test, stratified split, "
        f"seed {result['seed']})",
        f"- Synthetic outcome prevalence: {_fmt(d['prevalence_total'])} "
        f"(train {_fmt(d['prevalence_train'])}, test {_fmt(d['prevalence_test'])})",
        f"- Features: {', '.join(d['features'])}",
        "",
        "## Training",
        "",
        f"- Logistic regression from scratch: full-batch gradient descent, "
        f"learning rate {t['learning_rate']}, {t['epochs']} epochs, "
        f"L2 λ={t['l2']} (intercept unpenalised), features standardised "
        f"with training-set means/SDs.",
        f"- Penalised training objective (epoch 1 → final): {_fmt(t['first_epoch_objective'])} → "
        f"{_fmt(t['final_objective'])}; train AUC {_fmt(t['train_roc_auc'])}.",
        "",
        "| Feature | Coefficient (per 1 SD) | Odds ratio per 1 SD | Train mean | Train SD |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in result["coefficients"]:
        lines.append(
            f"| {c['feature']} | {_fmt(c['coefficient_standardised'])} | "
            f"{_fmt(c['odds_ratio_per_sd'])} | {_fmt(c['train_mean'], 2)} | "
            f"{_fmt(c['train_sd'], 2)} |"
        )
    lines += [
        "",
        f"Intercept (standardised scale): {_fmt(result['intercept_standardised'])}",
        "",
        f"## Test-set performance (threshold {result['threshold']})",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| ROC AUC | {_fmt(m['roc_auc'])} |",
        f"| Sensitivity (TPR) | {_fmt(m['sensitivity'])} |",
        f"| Specificity (TNR) | {_fmt(m['specificity'])} |",
        f"| PPV (precision) | {_fmt(m['ppv'])} |",
        f"| NPV | {_fmt(m['npv'])} |",
        f"| Accuracy | {_fmt(m['accuracy'])} |",
        f"| Balanced accuracy | {_fmt(m['balanced_accuracy'])} |",
        f"| F1 | {_fmt(m['f1'])} |",
        f"| Brier score | {_fmt(m['brier_score'])} |",
        f"| ECE (calibration) | {_fmt(m['ece'])} |",
        f"| Log-loss | {_fmt(m['log_loss'])} |",
        "",
        f"Confusion counts: TP={m['tp']}, FP={m['fp']}, TN={m['tn']}, FN={m['fn']} "
        f"(N={m['n']}).",
        "",
        "## Calibration bins (test set)",
        "",
        "| Bin | N | Mean predicted | Observed rate |",
        "|---|---:|---:|---:|",
    ]
    for b in result["calibration_bins"]:
        lines.append(
            f"| [{b['bin_lower']:.2f}, {b['bin_upper']:.2f}) | {b['count']} | "
            f"{_fmt(b['mean_predicted'])} | {_fmt(b['observed_rate'])} |"
        )
    lines += [
        "",
        "## Threshold analysis (test set)",
        "",
        "| Threshold | Sensitivity | Specificity | PPV | NPV | F1 | Youden J | Selection rate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["threshold_table"]:
        lines.append(
            f"| {r['threshold']:.2f} | {_fmt(r['sensitivity'])} | "
            f"{_fmt(r['specificity'])} | {_fmt(r['ppv'])} | {_fmt(r['npv'])} | "
            f"{_fmt(r['f1'])} | {_fmt(r['youden_j'])} | "
            f"{_fmt(r['selection_rate'])} |"
        )
    lines += [
        "",
        "Choosing a threshold from this test-set table would be optimistic; "
        "in real work the operating point is pre-specified on validation data.",
        "",
        "## Subgroup / fairness audit (test set)",
        "",
    ]
    lines += _subgroup_table("By sex (synthetic attribute)", result["subgroups"]["by_sex"])
    lines += _subgroup_table("By age group", result["subgroups"]["by_age_group"])
    for label, key in (
        ("sex", "fairness_gaps_by_sex"),
        ("age-band", "fairness_gaps_by_age_group"),
    ):
        gaps = result["subgroups"][key]
        lines.append(
            f"Max−min gaps across {label} groups: "
            + ", ".join(f"{k} {_fmt(v)}" for k, v in gaps.items())
            + "."
        )
    lines += [
        "",
        "Descriptive gaps on synthetic data only — not a fairness "
        "certification. Small subgroups give noisy rates; undefined ratios "
        "are shown as —.",
        "",
        "---",
        "",
        f"> **{result['synthetic_label']}**",
        f"> ⚠️ **{result['disclaimer']}**",
        "",
        "Sample code by AtillAI — https://atillai.ir",
    ]
    return "\n".join(lines) + "\n"

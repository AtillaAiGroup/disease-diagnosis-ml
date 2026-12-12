"""MODEL_CARD.md generation (Mitchell et al.-style, honest-scope edition).

The card is generated from an actual pipeline run, so every number in it is
real output of the seeded demo — nothing is hand-typed.  The synthetic-data
label and the not-a-medical-device disclaimer lead the card.

⚠️ Synthetic demo data only.  Not a medical device; not for diagnosis.
"""

from __future__ import annotations

from typing import Optional

from . import __version__

__all__ = ["render_model_card"]


def _fmt(value: Optional[float], digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render_model_card(result: dict) -> str:
    """Render MODEL_CARD.md content from a ``run_pipeline`` result dict."""
    d, t, m = result["data"], result["training"], result["test_metrics"]
    coef_rows = "\n".join(
        f"| {c['feature']} | {_fmt(c['coefficient_standardised'])} | "
        f"{_fmt(c['odds_ratio_per_sd'])} |"
        for c in result["coefficients"]
    )
    sex_rows = "\n".join(
        f"| {name} | {g['n']} | {_fmt(g['roc_auc'])} | "
        f"{_fmt(g['sensitivity'])} | {_fmt(g['specificity'])} | "
        f"{_fmt(g['ppv'])} |"
        for name, g in result["subgroups"]["by_sex"].items()
    )
    age_rows = "\n".join(
        f"| {name} | {g['n']} | {_fmt(g['roc_auc'])} | "
        f"{_fmt(g['sensitivity'])} | {_fmt(g['specificity'])} | "
        f"{_fmt(g['ppv'])} |"
        for name, g in result["subgroups"]["by_age_group"].items()
    )
    return f"""# Model Card — disease-diagnosis-ml (SYNTHETIC demo)

> **{result['synthetic_label']}**
>
> ⚠️ **{result['disclaimer']}**

## Model details

- **Name / version:** `disease-diagnosis-ml` sample, package version {__version__}
- **Developer:** AtillAI (https://atillai.ir) — sample/teaching code
- **Model type:** L2-regularised logistic regression implemented from
  scratch (full-batch gradient descent, pure Python standard library,
  zero dependencies). Features are z-score standardised using training-set
  means/SDs; the intercept is not penalised.
- **Hyper-parameters (this run):** learning rate {t['learning_rate']},
  {t['epochs']} epochs, L2 λ={t['l2']}, operating threshold
  {result['threshold']}, seed {result['seed']}.
- **Input features:** {', '.join(d['features'])}
  (`sex_female` is a synthetic 0/1 coding: 1 = female, 0 = male).
- **Output:** a probability in [0, 1] for the *synthetic* outcome label.
  It is not a diagnosis, a risk score for any real condition, or a
  probability about any real person.

## Intended use

- **Intended:** teaching and code review — demonstrating an auditable
  train/test pipeline (stratified split, leakage-free standardisation,
  discrimination + calibration + threshold + subgroup reporting) that can
  be checked line by line.
- **Out of scope / prohibited:** diagnosis, screening, triage, treatment,
  or any clinical or personal-health decision; deployment on real patient
  data; citing its metrics as evidence about any disease or population.

## Training / evaluation data

- **Source:** generated in-code by `generate_synthetic` (seed
  {result['seed']}); covariates from simple Gaussian/Bernoulli draws and
  labels from a known invented logistic model. **No real patients, no
  real measurements, no external dataset.**
- **Size:** {d['n_total']} synthetic records — {d['n_train']} train /
  {d['n_test']} test (stratified split). Synthetic prevalence
  {_fmt(d['prevalence_total'])} overall, {_fmt(d['prevalence_test'])} in test.
- Because the true generating model is logistic, good discrimination and
  calibration here mainly verify that the implementation is correct; they
  say nothing about performance on real clinical data, where the true
  relationship is unknown, messier, and shifted across sites and time.

## Performance (held-out synthetic test set, threshold {result['threshold']})

| Metric | Value |
|---|---:|
| ROC AUC | {_fmt(m['roc_auc'])} |
| Sensitivity | {_fmt(m['sensitivity'])} |
| Specificity | {_fmt(m['specificity'])} |
| PPV | {_fmt(m['ppv'])} |
| NPV | {_fmt(m['npv'])} |
| Brier score | {_fmt(m['brier_score'])} |
| ECE (calibration) | {_fmt(m['ece'])} |

Confusion counts: TP={m['tp']}, FP={m['fp']}, TN={m['tn']}, FN={m['fn']}
(N={m['n']}). Full calibration bins and the threshold-analysis table are in
the generated report (`atillai-diagnosis demo`).

### Coefficients (standardised scale)

| Feature | Coefficient (per 1 SD) | Odds ratio per 1 SD |
|---|---:|---:|
{coef_rows}

Intercept (standardised scale): {_fmt(result['intercept_standardised'])}.

## Subgroup performance (synthetic test set)

By sex (synthetic attribute):

| Group | N | AUC | Sensitivity | Specificity | PPV |
|---|---:|---:|---:|---:|---:|
{sex_rows}

By age group:

| Group | N | AUC | Sensitivity | Specificity | PPV |
|---|---:|---:|---:|---:|---:|
{age_rows}

Age-group gaps here largely reflect genuinely different synthetic
prevalence / risk distributions across age bands (age is the strongest
synthetic predictor), which mechanically moves sensitivity, specificity
and selection rate at a fixed threshold — a gap alone does not prove
bias, and equal rates alone would not prove fairness.  These tables demonstrate *how* to audit subgroup behaviour; on synthetic
data they cannot establish fairness for any real population. Small
subgroups give noisy estimates, and no uncertainty intervals are attached
in this sample.

## Limitations & ethical considerations

- Synthetic data with a known logistic ground truth flatters logistic
  regression; real clinical data bring missingness, measurement error,
  label noise, site/time shift, and confounding that this demo does not model.
- No external validation, no calibration-in-the-large/slope analysis beyond
  bins/ECE/Brier, no decision-curve or cost analysis, no uncertainty
  quantification in this sample.
- A single threshold trades sensitivity against specificity; the right
  operating point is a clinical/policy decision, never a default 0.5.
- **Not a medical device.** Any real medical-AI work needs representative
  data, pre-specified analysis, external validation, clinical governance,
  and regulatory review. Production work: https://atillai.ir

## Reproducibility

```bash
atillai-diagnosis demo --seed {result['seed']} --threshold {result['threshold']}
atillai-diagnosis model-card --seed {result['seed']} --output MODEL_CARD.md
```

Same seed ⇒ identical synthetic data, split, weights, metrics, and card.
"""

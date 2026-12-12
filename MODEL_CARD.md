# Model Card — disease-diagnosis-ml (SYNTHETIC demo)

> **SYNTHETIC DEMO DATA — not real patients, not clinical evidence**
>
> ⚠️ **NOT A MEDICAL DEVICE. This is a synthetic-data teaching demo by AtillAI (https://atillai.ir). It must not be used for diagnosis, screening, triage, or treatment decisions, and its numbers are not clinical evidence.**

## Model details

- **Name / version:** `disease-diagnosis-ml` sample, package version 0.1.0
- **Developer:** AtillAI (https://atillai.ir) — sample/teaching code
- **Model type:** L2-regularised logistic regression implemented from
  scratch (full-batch gradient descent, pure Python standard library,
  zero dependencies). Features are z-score standardised using training-set
  means/SDs; the intercept is not penalised.
- **Hyper-parameters (this run):** learning rate 0.5,
  300 epochs, L2 λ=0.01, operating threshold
  0.5, seed 42.
- **Input features:** age_years, sex_female, bmi, systolic_bp, fasting_glucose, total_cholesterol, smoker, family_history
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
  42); covariates from simple Gaussian/Bernoulli draws and
  labels from a known invented logistic model. **No real patients, no
  real measurements, no external dataset.**
- **Size:** 800 synthetic records — 600 train /
  200 test (stratified split). Synthetic prevalence
  0.3700 overall, 0.3700 in test.
- Because the true generating model is logistic, good discrimination and
  calibration here mainly verify that the implementation is correct; they
  say nothing about performance on real clinical data, where the true
  relationship is unknown, messier, and shifted across sites and time.

## Performance (held-out synthetic test set, threshold 0.5)

| Metric | Value |
|---|---:|
| ROC AUC | 0.7546 |
| Sensitivity | 0.5135 |
| Specificity | 0.8254 |
| PPV | 0.6333 |
| NPV | 0.7429 |
| Brier score | 0.1892 |
| ECE (calibration) | 0.0719 |

Confusion counts: TP=38, FP=22, TN=104, FN=36
(N=200). Full calibration bins and the threshold-analysis table are in
the generated report (`atillai-diagnosis demo`).

### Coefficients (standardised scale)

| Feature | Coefficient (per 1 SD) | Odds ratio per 1 SD |
|---|---:|---:|
| age_years | 1.0622 | 2.8926 |
| sex_female | -0.0170 | 0.9831 |
| bmi | 0.2295 | 1.2580 |
| systolic_bp | 0.1217 | 1.1294 |
| fasting_glucose | 0.1209 | 1.1285 |
| total_cholesterol | 0.1707 | 1.1861 |
| smoker | 0.2853 | 1.3301 |
| family_history | 0.3524 | 1.4225 |

Intercept (standardised scale): -0.6859.

## Subgroup performance (synthetic test set)

By sex (synthetic attribute):

| Group | N | AUC | Sensitivity | Specificity | PPV |
|---|---:|---:|---:|---:|---:|
| female | 113 | 0.7630 | 0.6000 | 0.8205 | 0.6000 |
| male | 87 | 0.7639 | 0.4359 | 0.8333 | 0.6800 |

By age group:

| Group | N | AUC | Sensitivity | Specificity | PPV |
|---|---:|---:|---:|---:|---:|
| <40 | 47 | 0.5321 | 0.0000 | 1.0000 | — |
| 40-59 | 96 | 0.6641 | 0.2188 | 0.9219 | 0.5833 |
| 60+ | 57 | 0.6948 | 0.8857 | 0.2273 | 0.6458 |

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
atillai-diagnosis demo --seed 42 --threshold 0.5
atillai-diagnosis model-card --seed 42 --output MODEL_CARD.md
```

Same seed ⇒ identical synthetic data, split, weights, metrics, and card.

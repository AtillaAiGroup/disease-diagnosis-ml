# disease-diagnosis-ml

**خط لولهٔ مدل خطر بیماری روی دادهٔ مصنوعیِ برچسب‌خورده — رگرسیون لجستیک از صفر، فقط با کتابخانهٔ استاندارد پایتون، بدون هیچ وابستگی خارجی.**

**A disease-risk model pipeline on clearly labelled SYNTHETIC data — logistic regression from scratch, pure Python standard library, zero dependencies** (no NumPy, no scikit-learn). Stratified train/test split, leakage-free standardisation, discrimination + calibration + threshold + subgroup-fairness reporting, and a generated model card — every formula documented so each number can be checked line by line.

> ⚠️ **NOT A MEDICAL DEVICE / وسیلهٔ پزشکی نیست.** This is a teaching demo by [AtillAI](https://atillai.ir) on **synthetic data generated in-code** — no real patients, no real measurements, no external dataset. It must **not** be used for diagnosis, screening, triage, or treatment decisions, and none of its numbers are clinical evidence. The `SYNTHETIC` label and this disclaimer appear in the data file, the CLI output, the Markdown report, the model card, and the web UI.
>
> این پروژه یک **نمونه‌کد آموزشی** از آتیلا (AtillAI) روی **دادهٔ مصنوعیِ تولیدشده در کد** است؛ بیمار واقعی یا اندازه‌گیری واقعی در کار نیست. برای تشخیص، غربالگری یا تصمیم درمانی استفاده نکنید و اعداد آن شواهد بالینی نیستند. برچسب `SYNTHETIC` و این هشدار در فایل داده، خروجی خط فرمان، گزارش، کارت مدل و رابط وب آمده است.

![Measured held-out results on synthetic data: calibration plot, sensitivity/specificity threshold trade-off, and standardised coefficients](docs/assets/results.svg)

![Architecture: synthetic cohort, stratified split, train-only standardisation, logistic regression, evaluation, and audit/report guardrails](docs/assets/architecture.svg)

*Figures are generated from a real run on **synthetic** data
(`run_pipeline(n=800, seed=42)`, test ROC AUC 0.755) by
[`scripts/make_figures.py`](scripts/make_figures.py) — regenerate with
`pip install -e ".[figures]" && python scripts/make_figures.py`.
Not a medical device; not clinical evidence.*

---

## چه چیزی را نشان می‌دهد؟ / What it demonstrates

| مرحله / Stage | جزئیات / Details |
|---|---|
| دادهٔ مصنوعی / Synthetic data | تولید در کد با بذر ثابت؛ فرایند تولید و ضرایب «حقیقی» ساختگی کاملاً مستند در `data.py` / generated in-code, seeded, generating process + invented true coefficients fully documented |
| تقسیم داده / Split | آموزش/آزمون طبقه‌بندی‌شده (stratified) با بذر ثابت / seeded, class ratio preserved |
| پیش‌پردازش / Preprocessing | استانداردسازی z-score فقط با میانگین/انحراف معیار **مجموعهٔ آموزش** (بدون نشت داده) / training-set statistics only, no leakage |
| مدل / Model | رگرسیون لجستیک از صفر: گرادیان کاهشی تمام‌دسته‌ای + جریمهٔ L2 (بدون جریمه روی عرض از مبدأ) / full-batch gradient descent + L2, intercept unpenalised |
| تمایز و آستانه / Discrimination & threshold | ROC AUC، حساسیت، ویژگی، PPV، NPV، دقت متوازن، F1 + جدول تحلیل آستانه ۰٫۱ تا ۰٫۹ / + threshold-analysis table 0.10–0.90 |
| کالیبراسیون / Calibration | بازه‌های کالیبراسیون، ECE و Brier score روی مجموعهٔ آزمون |
| زیرگروه و انصاف / Subgroups & fairness | شاخص‌ها به تفکیک جنس و گروه سنی + شکاف بیشینه−کمینه / by sex and age group, max−min gaps |
| مستندسازی / Documentation | `MODEL_CARD.md` تولیدشده از اجرای واقعی (کاربرد مجاز/ممنوع، محدودیت‌ها) / generated from the actual run |
| خروجی / Output | گزارش Markdown یا JSON، رابط وب فارسی راست‌چین سفید/نارنجی / Persian RTL white/orange web UI |

## روش‌ها و فرمول‌ها / Methods & formulas

Features (synthetic): `age_years, sex_female, bmi, systolic_bp, fasting_glucose, total_cholesterol, smoker, family_history`. Labels are Bernoulli draws from a known invented logistic model (coefficients in `data.py`), so a correct implementation should recover their direction — good performance here verifies the *code*, not any clinical claim.

**Model:** with standardised features `z = (x − mean_train)/sd_train`,

```
p(y=1|x) = sigmoid(b + w·z)
objective = mean log-loss + (λ/2)·||w||²      (intercept b unpenalised)
```

trained by full-batch gradient descent from zero weights — deterministic, no shuffling, same seed ⇒ bit-identical weights.

**Metrics** (positive iff `p ≥ t` at threshold `t`; undefined ratios are `None`/`—`, never silently 0):

```
Sensitivity = TP/(TP+FN)    Specificity = TN/(TN+FP)
PPV         = TP/(TP+FP)    NPV         = TN/(TN+FN)
Brier = mean((p − y)²)      ECE = Σ_b (n_b/N)·|mean predicted_b − observed_b|
AUC   = (Σ ranks of positives − n_pos(n_pos+1)/2) / (n_pos·n_neg)   (ties: average ranks)
```

**Subgroups:** per-group N, prevalence, AUC, sensitivity/specificity/PPV/NPV, selection rate and Brier, plus max−min gaps. ⚠️ A fixed threshold mechanically produces different sensitivity/specificity in groups with different prevalence (see the age bands in the demo) — a gap alone does not prove bias, and equal rates alone would not prove fairness. These are descriptive audits on synthetic data, not a fairness certification.

## نصب / Install

Python ≥ 3.10. No runtime dependencies.

```bash
git clone <this-repo>
cd disease-diagnosis-ml
pip install -e .          # provides the `atillai-diagnosis` command
# …or run without installing:
PYTHONPATH=src python -m disease_diagnosis_ml demo
```

## استفاده / Usage

### ۱) دمو با دادهٔ مصنوعی / Demo on labelled synthetic data

```bash
atillai-diagnosis demo                                   # Markdown report
atillai-diagnosis demo --format json
atillai-diagnosis demo --n 2000 --seed 7 --threshold 0.4 --l2 0.05
atillai-diagnosis demo --csv synthetic.csv --model-card MODEL_CARD.md --output report.md
```

### ۲) کارت مدل / Model card

```bash
atillai-diagnosis model-card --output MODEL_CARD.md
```

The committed [MODEL_CARD.md](MODEL_CARD.md) is generated this way with the default seed — regenerate it, don't hand-edit it.

### ۳) رابط وب فارسی / Persian RTL web UI

```bash
atillai-diagnosis serve --port 8000   # then open http://127.0.0.1:8000
```

White/orange, right-to-left Persian UI on the stdlib `http.server`: set the synthetic-record count, seed, threshold and L2 strength, run the pipeline, and read the metrics/calibration/threshold/subgroup tables — with the synthetic-data / not-a-medical-device warning at the top and bottom of the page. Local demo server only — no authentication, do not expose it to an untrusted network.

### ۴) به‌صورت کتابخانه / As a library

```python
from disease_diagnosis_ml import run_pipeline, render_model_card

result = run_pipeline(n=800, seed=42)          # SYNTHETIC data only
print(result["test_metrics"]["roc_auc"])       # 0.7546...
print(render_model_card(result)[:200])
```

## نمونهٔ خروجی (دادهٔ مصنوعی) / Example output (SYNTHETIC data)

Real output of `atillai-diagnosis demo` with defaults (n=800 synthetic records, 600 train / 200 test, seed 42, threshold 0.5 — synthetic, not patients):

```markdown
> **SYNTHETIC DEMO DATA — not real patients, not clinical evidence**
> ⚠️ **NOT A MEDICAL DEVICE. ... must not be used for diagnosis, ...**

Synthetic outcome prevalence: 0.3700 (train 0.3700, test 0.3700)
Penalised training objective (epoch 1 → final): 0.6534 → 0.5268; train AUC 0.7922

| ROC AUC | 0.7546 |
| Sensitivity (TPR) | 0.5135 |
| Specificity (TNR) | 0.8254 |
| PPV (precision) | 0.6333 |
| NPV | 0.7429 |
| Brier score | 0.1892 |
| ECE (calibration) | 0.0719 |

Confusion counts: TP=38, FP=22, TN=104, FN=36 (N=200).

By sex:    female AUC 0.7630, sensitivity 0.6000 | male AUC 0.7639, sensitivity 0.4359
By age:    <40 sensitivity 0.0000 (prevalence 0.1489) | 60+ sensitivity 0.8857 (prevalence 0.6140)
```

Note the deliberately honest teaching points: at threshold 0.5 the model misses about half the synthetic cases (sensitivity 0.51) despite a respectable AUC — the threshold table shows what other operating points trade off; and the huge age-band sensitivity gap mostly reflects genuinely different synthetic prevalence across age bands at a fixed threshold, which is exactly why subgroup tables must be read with prevalence next to them. AUC alone never makes a medical model usable.

## محدودیت‌ها / Limitations

- **Synthetic data with a known logistic ground truth flatters logistic regression.** Real clinical data bring missingness, measurement error, label noise, site/time shift and confounding — none modelled here.
- No external validation, no uncertainty intervals, no decision-curve/cost analysis in this sample; calibration is bins + ECE + Brier only.
- Full-batch gradient descent on dense lists — fine for teaching-scale data, not for millions of rows.
- **Not a medical device.** Real medical-AI work needs representative data, a pre-specified analysis and threshold, external validation, clinical governance, and regulatory review.

## نسخهٔ تولیدی / Production

This repository is a transparent sample of how AtillAI builds and audits medical-AI / data-science code — statistics-first, reproducible, with honest scope and model documentation. Production work — model development, rigorous evaluation, Persian-language interfaces — lives at **[https://atillai.ir](https://atillai.ir)**.

این مخزن نمونه‌ای شفاف از شیوهٔ ساخت و ممیزی کد هوش مصنوعی پزشکی و علم داده در آتیلاست: آمارمحور، تکرارپذیر و با دامنهٔ صادقانه و مستندسازی مدل. کار تولیدی در **[atillai.ir](https://atillai.ir)** انجام می‌شود.

## تست‌ها / Tests

```bash
pip install -e ".[test]"
python -m pytest -q
```

35 tests with hand-computed expected values (sigmoid/log-loss, standardisation, logistic regression on separable data, L2 shrinkage, AUC perfect/reversed/ties, confusion/sensitivity/specificity/PPV/NPV, Brier, calibration bins + ECE, threshold-table monotonicity, subgroup metrics + fairness gaps, stratified split, seeded reproducibility, synthetic labelling, model-card generation, CLI and web rendering). CI runs Python 3.10–3.12 plus a CLI smoke test that greps for the `SYNTHETIC` / `NOT A MEDICAL DEVICE` labelling.

## ساختار / Layout

```
src/disease_diagnosis_ml/
  data.py        labelled synthetic generator (documented ground truth)
  model.py       Standardizer + logistic regression (GD + L2) from scratch
  metrics.py     AUC, threshold metrics/table, calibration, subgroups, gaps
  pipeline.py    stratified split → standardise → fit → evaluate
  report.py      Markdown report (disclaimer top and bottom)
  model_card.py  MODEL_CARD.md generation
  cli.py         atillai-diagnosis: demo | model-card | serve
  web.py         Persian RTL UI (stdlib http.server)
tests/           hand-computed tests
examples/        synthetic CSV generator + labelled synthetic_demo.csv
MODEL_CARD.md    generated model card (default seed)
```

## مجوز / License

MIT — see [LICENSE](LICENSE). © 2026 AtillAI (https://atillai.ir).

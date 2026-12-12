"""Pipeline, synthetic-data, model-card, CLI and web tests."""

import json

import pytest

from disease_diagnosis_ml import (
    DISCLAIMER,
    age_group,
    generate_synthetic,
    render_markdown,
    render_model_card,
    run_pipeline,
    stratified_split,
    synthetic_csv_text,
)
from disease_diagnosis_ml.cli import main
from disease_diagnosis_ml.web import render_page

# Small/fast settings for tests; the demo defaults are n=800, epochs=300.
FAST = dict(n=200, epochs=80)


def test_synthetic_generation_is_seeded_and_labelled():
    a = generate_synthetic(n=50, seed=7)
    b = generate_synthetic(n=50, seed=7)
    c = generate_synthetic(n=50, seed=8)
    assert a == b  # reproducible
    assert a != c  # seed matters
    assert all(p.synthetic for p in a)
    assert all(p.label in (0, 1) for p in a)
    assert all(len(p.features) == 8 for p in a)
    with pytest.raises(ValueError):
        generate_synthetic(n=5)


def test_age_group_bands():
    assert age_group(25) == "<40"
    assert age_group(40) == "40-59"
    assert age_group(59.9) == "40-59"
    assert age_group(60) == "60+"


def test_synthetic_csv_carries_labelling():
    text = synthetic_csv_text(generate_synthetic(n=30, seed=1))
    assert "SYNTHETIC" in text
    assert "NOT a medical device" in text
    lines = text.strip().splitlines()
    assert lines[0].startswith("#")
    assert "label" in lines[3] and "synthetic" in lines[3]
    assert all(line.endswith("SYNTHETIC") for line in lines[4:])


def test_stratified_split_preserves_class_ratio_and_is_seeded():
    patients = generate_synthetic(n=400, seed=42)
    train, test = stratified_split(patients, test_fraction=0.25, seed=42)
    assert len(train) + len(test) == 400
    assert len(test) == pytest.approx(100, abs=2)
    prev = lambda rows: sum(p.label for p in rows) / len(rows)  # noqa: E731
    assert prev(test) == pytest.approx(prev(patients), abs=0.03)
    assert prev(train) == pytest.approx(prev(patients), abs=0.03)
    train2, test2 = stratified_split(patients, test_fraction=0.25, seed=42)
    assert train == train2 and test == test2  # reproducible
    # No record appears in both splits.
    assert not (set(train) & set(test))
    with pytest.raises(ValueError):
        stratified_split(patients, test_fraction=1.5)


def test_pipeline_end_to_end_structure_and_sanity():
    result = run_pipeline(**FAST)
    assert result["synthetic"] is True
    assert "NOT A MEDICAL DEVICE" in result["disclaimer"]
    assert result["data"]["n_train"] + result["data"]["n_test"] == 200
    m = result["test_metrics"]
    # The synthetic ground truth is logistic with real signal, so a correct
    # implementation must beat chance clearly (loose bounds, not exact
    # values, so the test checks learning rather than memorising output).
    assert 0.6 < m["roc_auc"] <= 1.0
    assert 0.0 <= m["brier_score"] < 0.25
    assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == m["n"]
    assert len(result["calibration_bins"]) == 10
    assert sum(b["count"] for b in result["calibration_bins"]) == m["n"]
    assert len(result["threshold_table"]) == 9
    assert set(result["subgroups"]["by_sex"]) == {"female", "male"}
    assert set(result["subgroups"]["by_age_group"]) <= {"<40", "40-59", "60+"}
    assert len(result["coefficients"]) == 8
    json.dumps(result)  # fully JSON-serialisable


def test_pipeline_reproducibility():
    a = run_pipeline(**FAST)
    b = run_pipeline(**FAST)
    assert a == b  # identical data, split, weights, metrics
    c = run_pipeline(n=200, epochs=80, seed=43)
    assert c["test_metrics"]["roc_auc"] != a["test_metrics"]["roc_auc"]


def test_pipeline_recovers_age_signal():
    # Age has the strongest true coefficient; fitted standardised
    # coefficient must be positive and the largest in magnitude.
    result = run_pipeline(n=800, epochs=150)
    coefs = {c["feature"]: c["coefficient_standardised"]
             for c in result["coefficients"]}
    assert coefs["age_years"] > 0
    assert coefs["age_years"] == max(coefs.values())
    assert coefs["family_history"] > 0
    assert coefs["smoker"] > 0


def test_report_contains_disclaimers_and_tables():
    report = render_markdown(run_pipeline(**FAST))
    assert report.count("SYNTHETIC") >= 3
    assert "NOT A MEDICAL DEVICE" in report
    assert "not for diagnosis" in report.lower() or "Not for diagnosis" in report \
        or "must not be used for diagnosis" in report
    for heading in ("Calibration bins", "Threshold analysis",
                    "Subgroup / fairness audit", "By sex", "By age group"):
        assert heading in report
    assert "atillai.ir" in report


def test_model_card_generation():
    result = run_pipeline(**FAST)
    card = render_model_card(result)
    assert card.startswith("# Model Card")
    assert "SYNTHETIC" in card
    assert "NOT A MEDICAL DEVICE" in card
    assert "Out of scope" in card
    assert "No real patients" in card
    # Numbers in the card are the run's real numbers, formatted.
    assert f"{result['test_metrics']['roc_auc']:.4f}" in card
    assert f"{result['test_metrics']['brier_score']:.4f}" in card
    assert "age_years" in card and "female" in card
    # Regenerating from the same result is byte-identical.
    assert render_model_card(result) == card


def test_cli_demo_markdown_and_json(capsys):
    assert main(["demo", "--n", "200", "--epochs", "50"]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out and "ROC AUC" in out
    assert main(["demo", "--n", "200", "--epochs", "50",
                 "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["synthetic"] is True
    assert "roc_auc" in payload["test_metrics"]


def test_cli_writes_csv_and_model_card(tmp_path, capsys):
    csv_path = tmp_path / "synthetic.csv"
    card_path = tmp_path / "MODEL_CARD.md"
    report_path = tmp_path / "report.md"
    assert main([
        "demo", "--n", "200", "--epochs", "50",
        "--csv", str(csv_path),
        "--model-card", str(card_path),
        "--output", str(report_path),
    ]) == 0
    assert "SYNTHETIC" in csv_path.read_text(encoding="utf-8")
    assert "NOT A MEDICAL DEVICE" in card_path.read_text(encoding="utf-8")
    assert "SYNTHETIC" in report_path.read_text(encoding="utf-8")


def test_cli_model_card_subcommand(capsys):
    assert main(["model-card", "--n", "200", "--epochs", "50"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Model Card")
    assert "SYNTHETIC" in out


def test_cli_invalid_input_returns_2(capsys):
    assert main(["demo", "--n", "5"]) == 2
    assert "error" in capsys.readouterr().err


def test_web_page_rtl_disclaimer_and_result():
    page = render_page()
    assert 'dir="rtl"' in page and 'lang="fa"' in page
    assert "SYNTHETIC" in page
    assert "وسیلهٔ پزشکی نیست" in page
    assert DISCLAIMER.split(".")[0] in page  # NOT A MEDICAL DEVICE
    result_page = render_page(run_pipeline(**FAST))
    assert "ROC AUC" in result_page
    assert "کالیبراسیون" in result_page
    assert "SYNTHETIC" in result_page
    # Error text is HTML-escaped, not injected.
    err_page = render_page(error="<script>alert(1)</script>")
    assert "<script>alert(1)</script>" not in err_page
    assert "&lt;script&gt;" in err_page

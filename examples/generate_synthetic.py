"""Write the labelled SYNTHETIC demo CSV next to this script.

Usage (from the repository root, no install needed):

    PYTHONPATH=src python examples/generate_synthetic.py

⚠️ SYNTHETIC DEMO DATA — not real patients, not clinical evidence.
Not a medical device; not for diagnosis.
"""

from pathlib import Path

from disease_diagnosis_ml import generate_synthetic, synthetic_csv_text


def main() -> None:
    patients = generate_synthetic(n=200, seed=42)
    out = Path(__file__).with_name("synthetic_demo.csv")
    out.write_text(synthetic_csv_text(patients), encoding="utf-8")
    print(f"wrote SYNTHETIC demo CSV ({len(patients)} records) to {out}")


if __name__ == "__main__":
    main()

"""Command-line interface: ``atillai-diagnosis``.

Subcommands
-----------
* ``demo`` — train + evaluate on labelled SYNTHETIC data (Markdown/JSON
  report; optionally also write the synthetic CSV and/or MODEL_CARD.md).
* ``model-card`` — generate MODEL_CARD.md from a seeded synthetic run.
* ``serve`` — Persian RTL web UI on the stdlib HTTP server.

⚠️ Synthetic demo data only.  Not a medical device; not for diagnosis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .data import generate_synthetic, synthetic_csv_text
from .model_card import render_model_card
from .pipeline import DISCLAIMER, run_pipeline
from .report import render_markdown
from .web import serve

__all__ = ["main", "build_parser"]


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n", type=int, default=800,
                        help="synthetic records to generate (default 800)")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed for data generation and split (default 42)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="operating threshold (default 0.5)")
    parser.add_argument("--l2", type=float, default=0.01,
                        help="L2 penalty strength (default 0.01)")
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=300)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atillai-diagnosis",
        description=(
            "Disease-risk logistic-regression pipeline on labelled "
            "SYNTHETIC data (pure stdlib). AtillAI sample code — "
            "https://atillai.ir. " + DISCLAIMER
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser(
        "demo", help="train + evaluate on labelled SYNTHETIC data (not patients)"
    )
    _add_run_args(demo)
    demo.add_argument("--format", choices=("md", "json"), default="md")
    demo.add_argument("--output", metavar="PATH", default=None,
                      help="write the report to PATH instead of stdout")
    demo.add_argument("--csv", metavar="PATH", default=None,
                      help="also write the labelled SYNTHETIC CSV to PATH")
    demo.add_argument("--model-card", metavar="PATH", default=None,
                      help="also write a generated MODEL_CARD.md to PATH")

    card = sub.add_parser(
        "model-card", help="generate MODEL_CARD.md from a seeded synthetic run"
    )
    _add_run_args(card)
    card.add_argument("--output", metavar="PATH", default=None,
                      help="write the model card to PATH instead of stdout")

    srv = sub.add_parser("serve", help="run the Persian RTL web UI locally")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    return parser


def _run(args: argparse.Namespace) -> dict:
    return run_pipeline(
        n=args.n,
        seed=args.seed,
        threshold=args.threshold,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        l2=args.l2,
    )


def _emit(text: str, output: Optional[str]) -> None:
    if output:
        Path(output).write_text(text, encoding="utf-8")
        print(f"wrote {output}", file=sys.stderr)
    else:
        print(text, end="" if text.endswith("\n") else "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "serve":
            serve(host=args.host, port=args.port)
            return 0
        if args.command == "demo":
            if args.csv:
                patients = generate_synthetic(n=args.n, seed=args.seed)
                Path(args.csv).write_text(
                    synthetic_csv_text(patients), encoding="utf-8"
                )
                print(f"wrote SYNTHETIC demo CSV to {args.csv}", file=sys.stderr)
            result = _run(args)
            if args.model_card:
                Path(args.model_card).write_text(
                    render_model_card(result), encoding="utf-8"
                )
                print(f"wrote model card to {args.model_card}", file=sys.stderr)
            text = (
                json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n"
                if args.format == "json"
                else render_markdown(result)
            )
            _emit(text, args.output)
            return 0
        if args.command == "model-card":
            _emit(render_model_card(_run(args)), args.output)
            return 0
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2  # unreachable: argparse enforces a subcommand


if __name__ == "__main__":
    raise SystemExit(main())

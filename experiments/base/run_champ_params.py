"""Run CHAMP parameter sweeps with a fixed comparison protocol."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CHAMP_RUNNER = Path(__file__).resolve().with_name("run_champ.py")

DEFAULT_VALUES = {
    "lr": ("0.001", "0.0005", "0.0001"),
    "batch-size": ("1", "2", "4"),
    "dropout": ("0.0", "0.1", "0.3"),
    "embed-dim": ("32", "64", "128"),
    "lambda-event": ("0.5", "1.0", "2.0"),
    "lambda-consistency": ("0.05", "0.1", "0.2"),
    "lambda-smooth": ("0.005", "0.01", "0.02"),
}

EVENT_ARGS = [
    "--event-target-min-count",
    "1",
    "--event-top-k",
    "1,5,10",
]

SICHUAN_DATA_ARGS = [
    "--dataset",
    "sichuan",
    "--headache-dir",
    r"data\sichuan\头痛数据\cluster_filter.csv",
    "--poi-dir",
    r"data\sichuan\poi\cluster_filter_chongqing_style",
]


def _safe_token(value: str) -> str:
    return (
        value.strip()
        .replace(":", "")
        .replace(",", "_")
        .replace(".", "p")
        .replace("-", "m")
        .replace("\\", "_")
        .replace("/", "_")
    )


def _csv_items(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one-parameter-at-a-time CHAMP sweeps."
    )
    parser.add_argument(
        "--param",
        default="lr",
        choices=sorted(DEFAULT_VALUES),
        help="Parameter to sweep.",
    )
    parser.add_argument(
        "--values",
        help="Comma-separated values. Defaults depend on --param.",
    )
    parser.add_argument("--pairs", default="month:4000")
    parser.add_argument(
        "--dataset", choices=["chongqing", "sichuan"], default="chongqing"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--base-lr", type=float, default=0.001)
    parser.add_argument("--base-batch-size", type=int, default=4)
    parser.add_argument("--output-dir", default="results/champ_params")
    parser.add_argument("--run-prefix", default="param")
    parser.add_argument(
        "--extra-args",
        default="",
        help="Additional arguments forwarded to 2_run_champ.py.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _command(args: argparse.Namespace, value: str) -> list[str]:
    pair_token = _safe_token(args.pairs)
    value_token = _safe_token(value)
    run_name = f"{args.run_prefix}_{args.param}_{value_token}_{pair_token}"
    command = [
        sys.executable,
        str(CHAMP_RUNNER),
        "--preset",
        "formal_default",
        "--pairs",
        args.pairs,
        "--epochs",
        str(args.epochs),
        "--output-dir",
        args.output_dir,
        "--run-name",
        run_name,
        *EVENT_ARGS,
    ]

    if args.param != "lr":
        command.extend(["--lr", str(args.base_lr)])
    if args.param != "batch-size":
        command.extend(["--batch-size", str(args.base_batch_size)])
    command.extend([f"--{args.param}", value])

    if args.dataset == "sichuan":
        command.extend(SICHUAN_DATA_ARGS)
    command.extend(shlex.split(args.extra_args))
    return command


def main() -> int:
    args = build_parser().parse_args()
    values = (
        _csv_items(args.values) if args.values else list(DEFAULT_VALUES[args.param])
    )
    if not values:
        raise ValueError("--values must contain at least one value")

    for value in values:
        command = _command(args, value)
        print(" ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

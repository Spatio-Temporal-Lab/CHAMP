"""Run baseline comparison batches for the configured Chongqing and Sichuan data."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

COMMON_EVENT_ARGS = [
    "--event-target-min-count",
    "1",
    "--event-top-k",
    "1,5,10",
]

CHONGQING_PAIRS = "all"
SICHUAN_PAIRS = ",".join(
    f"{time_scale}:{space_scale}"
    for time_scale in ("month", "week", "day")
    for space_scale in ("20000", "4000", "2000", "1000")
)

SICHUAN_DATA_ARGS = [
    "--headache-dir",
    r"data\sichuan\头痛数据\cluster_filter.csv",
    "--poi-dir",
    r"data\sichuan\poi\cluster_filter_chongqing_style",
]


def _run(command: list[str], *, dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if dry_run:
        return
    subprocess.run(command, cwd=ROOT, check=True)


def _python(script: str) -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / script)]


def _batch_commands(
    *,
    dataset: str,
    pairs: str,
    batch_size: int | None,
    extra_data_args: list[str],
) -> list[list[str]]:
    base_run = f"all_{dataset}_base"
    extend_run = f"all_{dataset}_extend"

    batch_size_args = [] if batch_size is None else ["--batch-size", str(batch_size)]
    pair_args = [] if pairs == "all" else ["--pairs", pairs]

    return [
        [
            *_python("run_baselines.py"),
            "--preset",
            "formal_default",
            "--baselines",
            "all",
            "--run-name",
            base_run,
            *pair_args,
            *batch_size_args,
            *COMMON_EVENT_ARGS,
            *extra_data_args,
        ],
        [
            *_python("run_baselines_extend.py"),
            "--preset",
            "formal_default",
            "--baselines",
            "all",
            "--run-name",
            extend_run,
            *pair_args,
            *batch_size_args,
            *COMMON_EVENT_ARGS,
            *extra_data_args,
        ],
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run base and extended baseline comparison methods for all runnable "
            "data/scale settings."
        )
    )
    parser.add_argument(
        "--datasets",
        default="chongqing,sichuan",
        help="Comma-separated datasets to run: chongqing,sichuan.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Optional shared batch size for stricter protocol matching.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    unknown = [item for item in datasets if item not in {"chongqing", "sichuan"}]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")

    commands: list[list[str]] = []
    if "chongqing" in datasets:
        commands.extend(
            _batch_commands(
                dataset="chongqing",
                pairs=CHONGQING_PAIRS,
                batch_size=args.batch_size,
                extra_data_args=[],
            )
        )
    if "sichuan" in datasets:
        commands.extend(
            _batch_commands(
                dataset="sichuan",
                pairs=SICHUAN_PAIRS,
                batch_size=args.batch_size,
                extra_data_args=SICHUAN_DATA_ARGS,
            )
        )

    for command in commands:
        _run(command, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

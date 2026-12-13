"""Current-method batch runner for CHAMP across project scale pairs."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
BASE_RUNNER_PATH = ROOT / "scripts" / "run_baselines.py"


def _load_base_runner():
    spec = importlib.util.spec_from_file_location(
        "_champ_basic_baseline_runner", BASE_RUNNER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load base runner from {BASE_RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = _load_base_runner()

BASELINE_CONFIGS: dict[str, dict[str, Any]] = {
    "CHAMP": copy.deepcopy(base.BASELINE_CONFIGS["CHAMP"])
}

EXPERIMENT_PRESETS = copy.deepcopy(base.EXPERIMENT_PRESETS)
CHAMP_OUTPUT_DIRS = {
    "debug_small": "results/champ_debug",
    "formal_default": "results/champ_formal",
    "formal_full_space": "results/champ_full_space",
}
for preset in EXPERIMENT_PRESETS.values():
    preset["baselines"] = ["CHAMP"]
for preset_name, output_dir in CHAMP_OUTPUT_DIRS.items():
    if preset_name in EXPERIMENT_PRESETS:
        EXPERIMENT_PRESETS[preset_name]["output_dir"] = output_dir


CHAMP_ARG_TYPES: dict[str, type] = {
    "embed-dim": int,
    "source-hidden": int,
    "event-hidden": int,
    "dropout": float,
    "weight-decay": float,
    "event-time-radius": int,
    "event-space-radius": int,
    "delta-weight": float,
    "lambda-event": float,
    "lambda-consistency": float,
    "lambda-smooth": float,
    "event-pos-weight": float,
    "event-neg-weight": float,
    "coarse-space-scale": str,
    "weather-dir": str,
    "data-start-date": str,
}


def parse_args() -> argparse.Namespace:
    parser = base.build_parser(
        description=(
            "Current-method CHAMP runner. By default it runs CHAMP on every "
            "time/space scale pair in the selected preset."
        ),
        experiment_presets=EXPERIMENT_PRESETS,
    )
    for name, value_type in CHAMP_ARG_TYPES.items():
        parser.add_argument(f"--{name}", type=value_type)
    parser.add_argument(
        "--ablation",
        choices=[
            "full",
            "no_weather",
            "no_poi",
            "no_external",
            "no_fusion",
            "no_hierarchy",
            "no_regression_pool",
            "no_epm",
        ],
    )
    parser.add_argument("--no-visualizations", action="store_true")
    parser.add_argument("--dataset", choices=["chongqing", "sichuan"])
    args = parser.parse_args()

    champ_args = BASELINE_CONFIGS["CHAMP"].setdefault("args", {})
    for name in CHAMP_ARG_TYPES:
        value = getattr(args, name.replace("-", "_"))
        if value is not None:
            champ_args[name] = value
    if args.ablation is not None:
        champ_args["ablation"] = args.ablation
    if args.dataset is not None:
        champ_args["dataset"] = args.dataset
    if args.no_visualizations:
        champ_args["no-visualizations"] = True
    return args


def main() -> int:
    base.BASELINE_CONFIGS = BASELINE_CONFIGS
    base.EXPERIMENT_PRESETS = EXPERIMENT_PRESETS
    base.parse_args = parse_args
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())

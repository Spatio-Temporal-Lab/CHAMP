from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]

BASIC_BASELINES = [
    "MGHSTN",
    "STD-MAE",
    "UniST",
    "ST-Diffusion-PP",
    "STD-PLM",
    "ST-TTC",
    "STHSepNet",
    "SVQ-Forecasting",
    "MixLinear",
    "UrbanDiT",
]
ALL_BASELINES = BASIC_BASELINES
# Time scales use fixed windows in the regenerated Chongqing headache data:
# day=1, week=7, month=28, quarter=84, year=336 days.
ALL_TIME_SCALES = ["year", "quarter", "month", "week", "day"]
ALL_SPACE_SCALES = ["20000", "4000", "2000", "1000"]


# You will usually edit this file first when preparing formal baseline experiments.
# Common args can be overridden in run_baselines.py from the command line.
COMMON_FORMAL_ARGS = {
    "hist-len": 4,
    "horizon": 1,
    "max-samples": 0,
    "spatial-size": 32,
    "batch-size": 4,
    "epochs": 20,
    "lr": 1e-3,
    "device": "auto",
    "seed": 2026,
    "active-mask-scope": "full",
}

COMMON_FULL_SPACE_ARGS = {
    "hist-len": 4,
    "horizon": 1,
    "max-samples": 0,
    "spatial-size": 0,
    "batch-size": 2,
    "epochs": 20,
    "lr": 1e-3,
    "device": "auto",
    "seed": 2026,
    "active-mask-scope": "full",
}

COMMON_DEBUG_ARGS = {
    "hist-len": 4,
    "horizon": 1,
    "max-samples": 6,
    "spatial-size": 8,
    "batch-size": 2,
    "epochs": 1,
    "lr": 1e-3,
    "device": "cpu",
    "seed": 2026,
    "active-mask-scope": "full",
}


BASELINE_CONFIGS: dict[str, dict[str, Any]] = {
    "MGHSTN": {
        "script": ROOT / "src_model" / "base" / "MGHSTN_run.py",
        "args": {
            "hidden-size": 32,
        },
    },
    "STD-MAE": {
        "script": ROOT / "src_model" / "base" / "STD-MAE_run.py",
        "args": {
            "batch-size": 2,
            "residual-channels": 32,
            "skip-channels": 256,
            "end-channels": 128,
        },
    },
    "UniST": {
        "script": ROOT / "src_model" / "base" / "UniST_run.py",
        "args": {
            "batch-size": 2,
            "embed-dim": 64,
            "depth": 2,
            "decoder-embed-dim": 64,
            "decoder-depth": 1,
            "num-heads": 4,
            "decoder-num-heads": 4,
            "mlp-ratio": 2.0,
            "patch-size": 2,
            "t-patch-size": 1,
        },
    },
    "ST-Diffusion-PP": {
        "script": ROOT / "src_model" / "base" / "ST-Diffusion-PP_run.py",
        "args": {
            "hidden-dim": 32,
            "diffusion-steps": 8,
        },
    },
    "STD-PLM": {
        "script": ROOT / "src_model" / "base" / "STD-PLM_run.py",
        "args": {
            "batch-size": 1,
            "embed-dim": 128,
            "llm-layers": 2,
            "num-heads": 4,
            "ff-hidden-dim": 256,
            "weight-decay": 0.05,
            "t-dim": 32,
            "node-emb-dim": 64,
            "trunc-k": 16,
            "sag-dim": 128,
            "sag-tokens": 64,
        },
    },
    "ST-TTC": {
        "script": ROOT / "src_model" / "base" / "ST-TTC_run.py",
        "args": {
            "batch-size": 1,
            "layers": 1,
            "factors": 1,
            "input-dims": 16,
            "node-dims": 16,
            "tod-dims": 8,
            "dow-dims": 8,
            "spa-patchsize": 8,
            "weight-decay": 1e-4,
            "ttc-groups": 4,
            "ttc-lr": 1e-4,
            "ttc-queue-len": 4,
            "use-ttc": True,
        },
    },
    "STHSepNet": {
        "script": ROOT / "src_model" / "base" / "STHSepNet_run.py",
        "args": {
            "batch-size": 1,
            "llm-dim": 128,
            "llm-layers": 2,
            "d-model": 8,
            "d-ff": 16,
            "n-heads": 4,
            "patch-len": 2,
            "stride": 1,
            "weight-decay": 1e-4,
            "fusion-gate": "adaptive",
            "adaptive-hyperhgnn": "hgat",
            "scale-hyperedges": 3,
        },
    },
    "SVQ-Forecasting": {
        "script": ROOT / "src_model" / "base" / "SVQ-Forecasting_run.py",
        "args": {
            "batch-size": 1,
            "hid-s": 8,
            "hid-t": 32,
            "n-s": 4,
            "n-t": 2,
            "model-type": "gSTA",
            "mlp-ratio": 4.0,
            "weight-decay": 1e-4,
            "vq-codebook-size": 64,
            "vq-hidden-dim": 32,
        },
    },
    "MixLinear": {
        "script": ROOT / "src_model" / "base" / "MixLinear_run.py",
        "args": {
            "batch-size": 2,
            "period-len": 2,
            "lpf": 2,
            "alpha": 0.5,
            "weight-decay": 1e-4,
        },
    },
    "UrbanDiT": {
        "script": ROOT / "src_model" / "base" / "UrbanDiT_run.py",
        "args": {
            "batch-size": 1,
            "model-name": "UrbanDiT-S/1",
            "diffusion-steps": 8,
            "inference-steps": 4,
            "inference-noise": 1.0,
            "weight-decay": 1e-4,
            "hour-num": "24",
            "t-patch-len": 1,
            "stride": 1,
            "is-spatial": 1,
            "num-memory": 32,
            "fft-mode": 1,
            "fft-threshold-mode": 0,
            "is-prompt": 0,
            "prompt-content": "",
        },
    },
    "CHAMP": {
        "script": ROOT / "src_model" / "CHAMP_run.py",
        "args": {
            "embed-dim": 128,
            "source-hidden": 32,
            "event-hidden": 48,
            "dropout": 0.3,
            "weight-decay": 1e-4,
            "event-time-radius": 1,
            "event-space-radius": 1,
            "delta-weight": 0.001,
            "lambda-event": 0.2,
            "lambda-consistency": 0.01,
            "lambda-smooth": 0.001,
            "event-pos-weight": 2.0,
            "event-neg-weight": 1.0,
            "coarse-space-scale": "20000",
            "ablation": "full",
        },
    },
}


def _preset(
    *,
    description: str,
    output_dir: str,
    common_args: dict,
    baselines: list[str] | None = None,
    time_scales: list[str] | None = None,
    space_scales: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "description": description,
        "output_dir": output_dir,
        "baselines": list(ALL_BASELINES if baselines is None else baselines),
        "time_scales": list(ALL_TIME_SCALES if time_scales is None else time_scales),
        "space_scales": list(
            ALL_SPACE_SCALES if space_scales is None else space_scales
        ),
        "common_args": deepcopy(common_args),
    }


EXPERIMENT_PRESETS: dict[str, dict[str, Any]] = {
    "formal_default": _preset(
        description=(
            "Formal baseline run with all time windows and a moderate " "spatial crop."
        ),
        output_dir="results/baselines_formal",
        common_args=COMMON_FORMAL_ARGS,
    ),
    "formal_full_space": _preset(
        description=(
            "Formal run with all time windows and the largest valid spatial "
            "crop. High memory usage."
        ),
        output_dir="results/baselines_full_space",
        common_args=COMMON_FULL_SPACE_ARGS,
    ),
    "debug_small": _preset(
        description="Small debug run for quick checks.",
        output_dir="results/baselines_debug",
        common_args=COMMON_DEBUG_ARGS,
    ),
}

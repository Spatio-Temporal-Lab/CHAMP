"""Render CHAMP diagnostics in a process that never imports PyTorch.

The training process writes plain NumPy/JSON sidecars and launches this module
as ``python -m src_model.champ.render``. Keeping plotting outside the training
process avoids incompatible OpenMP runtimes in the local Conda environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

if not __package__:  # Supports ``python src_model/champ/render.py``.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src_model.champ.visualize import (
    save_consistency_maps,
    save_drm_weights,
    save_event_maps,
    save_loss_history,
    save_source_attention,
)


DEFAULT_EXPERT_NAMES = (
    "linear",
    "ridge",
    "lasso",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "elastic_net",
    "ada_boost",
    "svr",
    "knn",
)
EVENT_KEYS = (
    "history",
    "event_mask",
    "event_probability",
    "count_intensity",
    "prediction",
    "target",
)
CONSISTENCY_KEYS = (
    "coarse_prediction",
    "aggregated_fine_prediction",
    "coarse_target",
)


def _loss_rows(path: Path) -> list[dict[str, float]]:
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        records = frame.to_dict(orient="records")
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            payload = payload.get("rows")
        if not isinstance(payload, list):
            raise ValueError("Loss history JSON must be a list or {'rows': [...]}")
        records = payload

    rows: list[dict[str, float]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"Loss history row {index} must be an object")
        row: dict[str, float] = {}
        for key, value in record.items():
            numeric = float(value)
            if not np.isfinite(numeric):
                raise ValueError(
                    f"Loss history value {key!r} at row {index} is not finite"
                )
            row[str(key)] = numeric
        rows.append(row)
    return rows


def _expert_names(
    arrays: Mapping[str, np.ndarray],
    command_value: str,
) -> tuple[str, ...]:
    if "expert_names" in arrays:
        names = tuple(str(value) for value in arrays["expert_names"].reshape(-1))
    elif command_value.strip():
        names = tuple(item.strip() for item in command_value.split(",") if item.strip())
    else:
        names = DEFAULT_EXPERT_NAMES
    if not names or len(set(names)) != len(names):
        raise ValueError("Expert names must be non-empty and unique")
    return names


def _delta_weight(
    arrays: Mapping[str, np.ndarray],
    command_value: float,
) -> float:
    if "delta_weight" not in arrays:
        return float(command_value)
    values = arrays["delta_weight"].reshape(-1)
    if values.size != 1:
        raise ValueError("delta_weight in the NPZ must be scalar")
    return float(values[0])


def render(
    *,
    inputs_path: Path,
    loss_history_path: Path,
    output_dir: Path,
    expert_names: str = "",
    delta_weight: float = 0.001,
) -> dict[str, object]:
    """Render every diagnostic whose required arrays are present."""
    inputs_path = inputs_path.resolve()
    loss_history_path = loss_history_path.resolve()
    output_dir = output_dir.resolve()
    if not inputs_path.is_file():
        raise FileNotFoundError(f"Missing visualization inputs: {inputs_path}")
    if not loss_history_path.is_file():
        raise FileNotFoundError(f"Missing loss history: {loss_history_path}")

    with np.load(inputs_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    rows = _loss_rows(loss_history_path)
    names = _expert_names(arrays, expert_names)
    selector_delta = _delta_weight(arrays, delta_weight)

    generated: dict[str, str] = {}
    skipped: dict[str, str] = {}
    generated.update(save_loss_history(output_dir, rows))

    if "source_attention" in arrays:
        generated.update(
            save_source_attention(
                output_dir,
                arrays["source_attention"],
                source_names=("clinical", "weather", "poi"),
            )
        )
    else:
        skipped["source_attention"] = "missing source_attention"

    if "drm_weights" in arrays and arrays["drm_weights"].size:
        generated.update(
            save_drm_weights(
                output_dir,
                arrays["drm_weights"],
                names,
                selector_delta,
            )
        )
    else:
        skipped["drm_weights"] = "DRM selector is disabled or missing"

    missing_event = [name for name in EVENT_KEYS if name not in arrays]
    if not missing_event:
        generated.update(
            save_event_maps(
                output_dir,
                history=arrays["history"],
                event_mask=arrays["event_mask"],
                event_probability=arrays["event_probability"],
                count_intensity=arrays["count_intensity"],
                prediction=arrays["prediction"],
                target=arrays["target"],
            )
        )
    else:
        skipped["event_maps"] = "missing " + ", ".join(missing_event)

    missing_consistency = [name for name in CONSISTENCY_KEYS if name not in arrays]
    if not missing_consistency:
        generated.update(
            save_consistency_maps(
                output_dir,
                coarse_prediction=arrays["coarse_prediction"],
                aggregated_fine_prediction=arrays["aggregated_fine_prediction"],
                coarse_target=arrays["coarse_target"],
            )
        )
    else:
        skipped["consistency"] = "missing " + ", ".join(missing_consistency)

    return {
        "implementation_origin": "independent_from_paper",
        "inputs": str(inputs_path),
        "loss_history": str(loss_history_path),
        "output_dir": str(output_dir),
        "generated": generated,
        "skipped": skipped,
        "torch_imported": "torch" in sys.modules,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Render CHAMP diagnostics from NumPy and JSON/CSV sidecars.")
    )
    parser.add_argument(
        "--input",
        "--inputs",
        dest="inputs",
        required=True,
        help="visualization_inputs.npz produced by the CHAMP runner.",
    )
    parser.add_argument(
        "--loss-history",
        required=True,
        help="Loss-component history as JSON or CSV.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--expert-names",
        default="",
        help=("Comma-separated fallback when expert_names is absent " "from the NPZ."),
    )
    parser.add_argument("--delta-weight", type=float, default=0.001)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="backslashreplace")
    args = _parser().parse_args(argv)
    result = render(
        inputs_path=Path(args.inputs),
        loss_history_path=Path(args.loss_history),
        output_dir=Path(args.output_dir),
        expert_names=str(args.expert_names),
        delta_weight=float(args.delta_weight),
    )
    manifest_path = Path(str(result["output_dir"])) / "visualizations.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(
        "RENDER_JSON: "
        + json.dumps(
            {
                "manifest": str(manifest_path),
                "files": result["generated"],
                "skipped": result["skipped"],
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

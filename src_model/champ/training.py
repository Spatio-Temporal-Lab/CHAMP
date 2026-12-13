"""Train and evaluate the independent CHAMP reproduction."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, cast

import numpy as np
import torch
from torch import Tensor

from src_model.common.baseline_common import (
    add_common_args,
    checkpoint_path,
    forecast_grid_metrics,
    load_checkpoint,
    resolve_device,
    result_json,
    save_checkpoint,
    save_run_outputs,
    set_seed,
    to_numpy,
    write_json,
)

from .config import ABLATION_NAMES, ChampConfig
from .data import (
    IMPLEMENTATION_ORIGIN,
    WEATHER_ALIGNMENT,
    ChampProjectData,
    add_champ_data_args,
    load_champ_project_data,
)
from .drm import EXPERT_NAMES
from .losses import (
    hierarchical_consistency_loss,
    joint_loss,
    masked_mse,
    selector_smoothness_loss,
    sum_pool2d,
    weighted_event_bce,
)
from .model import CHAMP, ChampOutput, hierarchy_factor

BASELINE_NAME = "CHAMP"
PROTOCOL_NAME = "root_adapter_comparison_v1"


@dataclass
class LossComponents:
    """Reduced objectives used in the paper's joint training loss."""

    total: Tensor
    coarse: Tensor
    fine: Tensor
    event: Tensor
    consistency: Tensor
    smoothness: Tensor
    drm_regularization: Tensor

    def detached(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().cpu()),
            "coarse": float(self.coarse.detach().cpu()),
            "fine": float(self.fine.detach().cpu()),
            "event": float(self.event.detach().cpu()),
            "consistency": float(self.consistency.detach().cpu()),
            "smoothness": float(self.smoothness.detach().cpu()),
            "drm_regularization": float(self.drm_regularization.detach().cpu()),
        }


def add_champ_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the paper parameters without changing the common baseline names."""

    add_common_args(parser)
    add_champ_data_args(parser)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--source-hidden", type=int, default=32)
    parser.add_argument("--event-hidden", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--event-time-radius", type=int, default=1)
    parser.add_argument("--event-space-radius", type=int, default=1)
    parser.add_argument("--delta-weight", type=float, default=0.001)
    parser.add_argument("--lambda-event", type=float, default=0.2)
    parser.add_argument("--lambda-consistency", type=float, default=0.01)
    parser.add_argument("--lambda-smooth", type=float, default=0.001)
    parser.add_argument("--event-pos-weight", type=float, default=2.0)
    parser.add_argument("--event-neg-weight", type=float, default=1.0)
    parser.add_argument("--coarse-space-scale", default="20000")
    parser.add_argument("--ablation", choices=ABLATION_NAMES, default="full")
    parser.add_argument(
        "--no-visualizations",
        action="store_false",
        dest="visualizations",
        help="Do not write CHAMP diagnostic figures and numeric sidecars.",
    )
    parser.set_defaults(
        hist_len=4,
        horizon=1,
        batch_size=4,
        epochs=20,
        lr=1e-3,
        max_samples=0,
        spatial_size=32,
        device="auto",
        visualizations=True,
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    return add_champ_args(
        argparse.ArgumentParser(
            description="Independent CHAMP paper reproduction on project data"
        )
    )


def config_from_args(args: argparse.Namespace) -> ChampConfig:
    return ChampConfig(
        embed_dim=args.embed_dim,
        source_hidden=args.source_hidden,
        event_hidden=args.event_hidden,
        dropout=args.dropout,
        temporal_radius=args.event_time_radius,
        spatial_radius=args.event_space_radius,
        delta_weight=args.delta_weight,
        lambda_event=args.lambda_event,
        lambda_cons=args.lambda_consistency,
        lambda_smooth=args.lambda_smooth,
        pos_weight=args.event_pos_weight,
        neg_weight=args.event_neg_weight,
        ablation=args.ablation,
        assumption_profile="independent_paper_v1",
    )


def _zero(reference: Tensor) -> Tensor:
    return reference.sum() * 0.0


def coarse_target_and_mask(
    target_raw: Tensor,
    active_mask: Tensor,
    pool_factor: int,
) -> tuple[Tensor, Tensor]:
    """Aggregate counts and mark coarse cells containing active fine cells."""

    coarse_target = sum_pool2d(
        target_raw,
        pool_factor,
        active_mask=active_mask,
    )
    covered = sum_pool2d(
        torch.ones_like(target_raw),
        pool_factor,
        active_mask=active_mask,
    )
    return coarse_target, covered > 0


def compute_loss_components(
    output: ChampOutput,
    batch: Mapping[str, Tensor],
    active_mask: Tensor,
    config: ChampConfig,
    pool_factor: int,
) -> LossComponents:
    """Compute every objective with ablation-aware zeroing."""

    target_raw = batch["target_raw"].to(
        device=output.fine_count.device,
        dtype=output.fine_count.dtype,
    )
    target_event = batch["target_event"].to(
        device=output.fine_count.device,
        dtype=output.fine_count.dtype,
    )
    zero = _zero(output.fine_count)
    fine = masked_mse(output.fine_count, target_raw, active_mask)

    if output.event_logits is None:
        event = zero
    else:
        event = weighted_event_bce(
            output.event_logits,
            target_event,
            active_mask,
            pos_weight=config.pos_weight,
            neg_weight=config.neg_weight,
        )

    flags = config.effective_flags()
    if flags["use_hierarchy"]:
        if output.coarse_count is None:
            raise RuntimeError(
                "Hierarchy is enabled but CHAMP returned no coarse count"
            )
        coarse_target, coarse_mask = coarse_target_and_mask(
            target_raw,
            active_mask,
            pool_factor,
        )
        coarse = masked_mse(
            output.coarse_count,
            coarse_target,
            coarse_mask,
        )
        consistency = hierarchical_consistency_loss(
            output.coarse_count,
            output.fine_count,
            pool_factor,
            fine_active_mask=active_mask,
            coarse_active_mask=coarse_mask,
        )
        smoothness = (
            selector_smoothness_loss(
                output.drm_weights,
                delta_weight=config.delta_weight,
            )
            if output.drm_weights is not None
            else zero
        )
        drm_regularization = output.drm_regularization
    else:
        coarse = zero
        consistency = zero
        smoothness = zero
        drm_regularization = zero

    lambdas = config.effective_lambdas()
    total = joint_loss(
        coarse,
        fine,
        event,
        consistency,
        smoothness,
        lambda_event=lambdas["event"],
        lambda_cons=lambdas["cons"],
        lambda_smooth=lambdas["smooth"],
    )
    total = total + drm_regularization
    return LossComponents(
        total=total,
        coarse=coarse,
        fine=fine,
        event=event,
        consistency=consistency,
        smoothness=smoothness,
        drm_regularization=drm_regularization,
    )


def _batch_to_device(
    batch: Mapping[str, Tensor],
    device: torch.device,
) -> dict[str, Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


def _forward(model: CHAMP, batch: Mapping[str, Tensor]) -> ChampOutput:
    return model(
        clinical=batch["clinical"],
        weather=batch["weather"],
        poi=batch["poi"],
        weather_observed_mask=batch["weather_observed_mask"],
    )


def _mean_components(
    totals: Mapping[str, float],
    count: int,
) -> dict[str, float]:
    return {name: value / max(count, 1) for name, value in totals.items()}


def _accumulate_components(
    totals: dict[str, float],
    components: LossComponents,
    batch_size: int,
) -> None:
    for name, value in components.detached().items():
        totals[name] = totals.get(name, 0.0) + value * batch_size


def _normalized_counts(
    values: np.ndarray,
    value_min: float,
    value_max: float,
) -> np.ndarray:
    value_range = float(value_max) - float(value_min)
    if abs(value_range) < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - float(value_min)) / value_range).astype(
        np.float32,
        copy=False,
    )


def _save_visualizations(
    output_dir: Path,
    *,
    loss_rows: list[dict[str, float]],
    attention: list[Tensor],
    drm_weights: list[Tensor],
    first_auxiliary: dict[str, Tensor],
    config: ChampConfig,
    pool_factor: int,
    active_mask: Tensor,
) -> dict[str, str]:
    visual_dir = output_dir / "visualizations"
    visual_dir.mkdir(parents=True, exist_ok=True)
    loss_json_path = visual_dir / "loss_history.json"
    loss_csv_path = visual_dir / "loss_history.csv"
    write_json(loss_json_path, {"rows": loss_rows})
    field_names = ["epoch"]
    for name in (
        "total",
        "coarse",
        "fine",
        "event",
        "consistency",
        "smoothness",
        "drm_regularization",
    ):
        if any(name in row for row in loss_rows):
            field_names.append(name)
    with loss_csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=field_names,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(loss_rows)

    arrays: dict[str, np.ndarray] = {
        "active_mask": to_numpy(active_mask),
        "pool_factor": np.asarray(pool_factor, dtype=np.int64),
        "delta_weight": np.asarray(config.delta_weight, dtype=np.float32),
        "source_names": np.asarray(("clinical", "weather", "poi")),
        "expert_names": np.asarray(EXPERT_NAMES),
    }
    if attention:
        arrays["source_attention"] = to_numpy(torch.cat(attention, dim=0))
    if drm_weights:
        arrays["drm_weights"] = to_numpy(torch.cat(drm_weights, dim=0))

    required_event = {
        "history",
        "event_mask",
        "event_probability",
        "count_intensity",
        "prediction",
        "target",
    }
    if required_event.issubset(first_auxiliary):
        arrays.update(
            {
                "history": to_numpy(first_auxiliary["history"]),
                "event_mask": to_numpy(first_auxiliary["event_mask"]),
                "event_probability": to_numpy(first_auxiliary["event_probability"]),
                "count_intensity": to_numpy(first_auxiliary["count_intensity"]),
                "prediction": to_numpy(first_auxiliary["prediction"]),
                "target": to_numpy(first_auxiliary["target"]),
            }
        )

    if "coarse_prediction" in first_auxiliary:
        aggregated = sum_pool2d(
            first_auxiliary["fine_prediction"],
            pool_factor,
            active_mask=active_mask.cpu(),
        )
        arrays.update(
            {
                "coarse_prediction": to_numpy(first_auxiliary["coarse_prediction"]),
                "aggregated_fine_prediction": to_numpy(aggregated),
                "coarse_target": to_numpy(first_auxiliary["coarse_target"]),
            }
        )
    input_path = visual_dir / "visualization_inputs.npz"
    with input_path.open("wb") as file:
        np.savez_compressed(file, **arrays)

    render_script = Path(__file__).with_name("render.py")
    if not render_script.is_file():
        raise FileNotFoundError(
            f"CHAMP visualization renderer is missing: {render_script}"
        )
    command = [
        sys.executable,
        "-m",
        "src_model.champ.render",
        "--input",
        str(input_path),
        "--loss-history",
        str(loss_json_path),
        "--output-dir",
        str(visual_dir),
        "--delta-weight",
        str(config.delta_weight),
    ]
    process = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if process.returncode != 0:
        message = process.stderr.strip() or process.stdout.strip()
        raise RuntimeError("CHAMP visualization subprocess failed: " + message[-2000:])

    files: dict[str, str] = {
        "visualization_inputs_npz": str(input_path),
        "loss_history_json": str(loss_json_path),
        "loss_history_csv": str(loss_csv_path),
    }
    for line in reversed(process.stdout.splitlines()):
        if not line.startswith("RENDER_JSON: "):
            continue
        payload = json.loads(line[len("RENDER_JSON: ") :])
        manifest_value = payload.get("manifest")
        if isinstance(manifest_value, str):
            files["visualizations_manifest"] = manifest_value
        rendered = payload.get("files", payload)
        if isinstance(rendered, dict):
            files.update(
                {
                    str(name): str(path)
                    for name, path in rendered.items()
                    if isinstance(path, (str, Path))
                }
            )
        break
    for path in visual_dir.glob("*.png"):
        files.setdefault(path.stem + "_png", str(path))
    return files


def _metadata(
    data: ChampProjectData,
    config: ChampConfig,
    args: argparse.Namespace,
    pool_factor: int,
) -> dict[str, object]:
    meta = dict(data.meta)
    meta["adapter"] = {
        "implementation_kind": "independent_paper_reproduction",
        "implementation_origin": IMPLEMENTATION_ORIGIN,
        "public_implementation_used": False,
        "is_original_baseline": False,
        "protocol": PROTOCOL_NAME,
        "input_sources": ["clinical", "weather", "poi"],
        "comparison_contract": (
            "shared comparison parameters are recorded; "
            "scripts/compare_champ.py checks exact protocol compatibility"
        ),
    }
    meta["champ"] = {
        "config": config.to_manifest(),
        "pool_factor": pool_factor,
        "coarse_space_scale": str(args.coarse_space_scale),
        "weather_alignment": WEATHER_ALIGNMENT,
        "loss_scale": "actual_count",
    }
    return meta


def run(args: argparse.Namespace) -> dict[str, object]:
    """Train, evaluate, persist, and return the root-runner result contract."""

    set_seed(int(args.seed))
    device = resolve_device(str(args.device))
    config = config_from_args(args)
    pool_factor = hierarchy_factor(
        str(args.space_scale),
        str(args.coarse_space_scale),
    )
    data = load_champ_project_data(args, spatial_multiple=2)
    if data.horizon != 1:
        raise ValueError("CHAMP.pdf specifies next-step prediction; use --horizon 1")

    data.meta = _metadata(data, config, args, pool_factor)
    data.base_data.meta = data.meta
    model = CHAMP(
        clinical_channels=data.clinical_channels,
        weather_channels=data.weather_channels,
        poi_channels=data.poi_channels,
        active_mask=data.active_mask,
        space_scale=str(args.space_scale),
        horizon=data.horizon,
        config=config,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    ckpt_path = checkpoint_path(args, BASELINE_NAME, invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if bool(args.resume) and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline=BASELINE_NAME,
                args=args,
                meta=data.meta,
                model=model,
                optimizer=optimizer,
                device=device,
            )
            resumed = start_epoch > 0
            print(
                f"Resume checkpoint: {ckpt_path} " f"epoch={start_epoch}/{args.epochs}"
            )
        except Exception as exc:
            print(f"Warning: ignoring unusable checkpoint {ckpt_path}: {exc}")

    loss_rows: list[dict[str, float]] = [
        {"epoch": float(index + 1), "total": float(value)}
        for index, value in enumerate(train_losses[:start_epoch])
    ]
    last_train_components: dict[str, float] = {}
    train_start = time.perf_counter() - training_time_offset
    checkpoint_every = max(1, int(args.checkpoint_every))
    active_mask = cast(Tensor, model.active_mask)
    for epoch in range(start_epoch, int(args.epochs)):
        model.train()
        component_totals: dict[str, float] = {}
        seen = 0
        for cpu_batch in data.train_loader:
            batch = _batch_to_device(cpu_batch, device)
            output = _forward(model, batch)
            components = compute_loss_components(
                output,
                batch,
                active_mask,
                config,
                pool_factor,
            )
            if not bool(torch.isfinite(components.total).detach().cpu()):
                raise FloatingPointError("CHAMP training loss is not finite")
            optimizer.zero_grad(set_to_none=True)
            components.total.backward()
            optimizer.step()
            batch_size = int(batch["clinical"].shape[0])
            _accumulate_components(component_totals, components, batch_size)
            seen += batch_size

        last_train_components = _mean_components(component_totals, seen)
        last_train = last_train_components.get("total", 0.0)
        train_losses.append(last_train)
        loss_rows.append(
            {
                "epoch": float(epoch + 1),
                **last_train_components,
            }
        )
        should_checkpoint = (epoch + 1) % checkpoint_every == 0
        should_checkpoint = should_checkpoint or epoch + 1 == int(args.epochs)
        if should_checkpoint:
            save_checkpoint(
                ckpt_path,
                baseline=BASELINE_NAME,
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                train_losses=train_losses,
                training_time=time.perf_counter() - train_start,
                args=args,
                meta=data.meta,
            )
    training_time = time.perf_counter() - train_start
    last_train = train_losses[-1] if train_losses else 0.0

    model.eval()
    validation_totals: dict[str, float] = {}
    validation_seen = 0
    predictions: list[Tensor] = []
    targets_raw: list[Tensor] = []
    targets_norm: list[Tensor] = []
    targets_event: list[Tensor] = []
    epm_probabilities: list[Tensor] = []
    attention: list[Tensor] = []
    drm_weights: list[Tensor] = []
    first_auxiliary: dict[str, Tensor] = {}
    with torch.no_grad():
        for cpu_batch in data.val_loader:
            batch = _batch_to_device(cpu_batch, device)
            output = _forward(model, batch)
            components = compute_loss_components(
                output,
                batch,
                active_mask,
                config,
                pool_factor,
            )
            batch_size = int(batch["clinical"].shape[0])
            _accumulate_components(
                validation_totals,
                components,
                batch_size,
            )
            validation_seen += batch_size
            predictions.append(output.prediction.cpu())
            targets_raw.append(batch["target_raw"].cpu())
            targets_norm.append(batch["target_norm"].cpu())
            targets_event.append(batch["target_event"].cpu())
            if output.event_probability is not None:
                epm_probabilities.append(output.event_probability.cpu())
            attention.append(output.source_attention.cpu())
            if output.drm_weights is not None:
                drm_weights.append(output.drm_weights.cpu())

            if not first_auxiliary:
                first_auxiliary = {
                    "history": batch["clinical"].cpu(),
                    "event_mask": output.event_mask.cpu(),
                    "count_intensity": output.count_intensity.cpu(),
                    "prediction": output.prediction.cpu(),
                    "target": batch["target_raw"].cpu(),
                    "fine_prediction": output.fine_count.cpu(),
                }
                if output.event_probability is not None:
                    first_auxiliary["event_probability"] = (
                        output.event_probability.cpu()
                    )
                if output.coarse_count is not None:
                    coarse_target, _ = coarse_target_and_mask(
                        batch["target_raw"],
                        active_mask,
                        pool_factor,
                    )
                    first_auxiliary["coarse_prediction"] = output.coarse_count.cpu()
                    first_auxiliary["coarse_target"] = coarse_target.cpu()

    if not predictions:
        raise RuntimeError("CHAMP validation split produced no batches")
    prediction_raw = to_numpy(torch.cat(predictions, dim=0))
    target_raw = to_numpy(torch.cat(targets_raw, dim=0))
    target_norm = to_numpy(torch.cat(targets_norm, dim=0))
    target_event_array = to_numpy(torch.cat(targets_event, dim=0))
    prediction_norm = _normalized_counts(
        prediction_raw,
        data.value_min,
        data.value_max,
    )
    validation_components = _mean_components(
        validation_totals,
        validation_seen,
    )
    metrics = forecast_grid_metrics(
        prediction_raw,
        target_raw,
        to_numpy(data.active_mask),
        pred_threshold=float(args.event_pred_threshold),
        target_threshold=float(args.event_target_threshold),
        target_min_count=args.event_target_min_count,
        top_k=args.event_top_k,
    )
    if epm_probabilities:
        epm_probability = to_numpy(torch.cat(epm_probabilities, dim=0))
        epm_diagnostics = forecast_grid_metrics(
            epm_probability,
            target_event_array,
            to_numpy(data.active_mask),
            pred_threshold=0.5,
            target_min_count=1.0,
            top_k=args.event_top_k,
            metric_scale="binary_event",
            target_value_source="target_event",
        )
        for name, value in epm_diagnostics.items():
            if name.startswith("event_") or name.startswith("horizon_macro_event_"):
                metrics[f"epm_{name}"] = value
        metrics["epm_probability_threshold"] = 0.5
        metrics["epm_diagnostic_only"] = True
    metrics.update(
        {
            "train_loss": last_train,
            "val_loss": validation_components.get("total", 0.0),
            "train_loss_components": last_train_components,
            "val_loss_components": validation_components,
            "training_time": training_time,
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "trainable_parameter_count": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
            "optimizer": "AdamW",
            "weight_decay": float(args.weight_decay),
            "ablation": str(args.ablation),
            "protocol": PROTOCOL_NAME,
            "prediction_branch": (
                "coarse"
                if pool_factor == 1 and config.effective_flags()["use_hierarchy"]
                else "fine"
            ),
        }
    )

    visualization_files: dict[str, str] = {}
    if bool(args.visualizations):
        visualization_files = _save_visualizations(
            ckpt_path.parent,
            loss_rows=loss_rows,
            attention=attention,
            drm_weights=drm_weights,
            first_auxiliary=first_auxiliary,
            config=config,
            pool_factor=pool_factor,
            active_mask=data.active_mask,
        )
        metrics["visualization_files"] = visualization_files

    output_arrays: dict[str, object] = {
        "pred": prediction_norm,
        "target": target_norm,
        "pred_raw": prediction_raw,
        "target_raw": target_raw,
        "target_event": target_event_array,
        "source_attention": torch.cat(attention, dim=0),
    }
    if epm_probabilities:
        output_arrays["epm_event_probability"] = torch.cat(
            epm_probabilities,
            dim=0,
        )
    if drm_weights:
        output_arrays["drm_weights"] = torch.cat(drm_weights, dim=0)
    output_dir = save_run_outputs(
        args,
        BASELINE_NAME,
        model,
        data.base_data,
        output_arrays,
        metrics,
    )
    manifest = {
        "schema_version": 1,
        "method": BASELINE_NAME,
        "paper_source": "CHAMP.pdf",
        "implementation_origin": IMPLEMENTATION_ORIGIN,
        "public_implementation_used": False,
        "protocol": PROTOCOL_NAME,
        "config": config.to_manifest(),
        "optimizer": {
            "name": "AdamW",
            "learning_rate": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "batch_size": int(args.batch_size),
            "epochs": int(args.epochs),
        },
        "hierarchy": {
            "fine_space_scale": str(args.space_scale),
            "coarse_space_scale": str(args.coarse_space_scale),
            "pool_factor": pool_factor,
        },
        "loss": {
            "scale": "actual_count",
            "lambda_event": config.effective_lambdas()["event"],
            "lambda_consistency": config.effective_lambdas()["cons"],
            "lambda_smooth": config.effective_lambdas()["smooth"],
            "drm_regularization": "expert-internal coefficients",
        },
        "data_assumptions": {
            "weather_alignment": data.meta.get("weather_alignment"),
            "weather_is_idw": False,
            "split_and_crop_source": (
                "src_model.common.baseline_common.load_project_data"
            ),
            "source_checksums": data.meta.get("source_checksums", {}),
        },
        "metrics_schema_version": metrics.get("metrics_schema_version", 2),
        "visualization_files": visualization_files,
    }
    manifest_path = output_dir / "champ_manifest.json"
    write_json(manifest_path, manifest)
    predictions_file = (
        "" if bool(args.skip_save_predictions) else str(output_dir / "predictions.npz")
    )
    return {
        "baseline": BASELINE_NAME,
        "status": "ok",
        "resumed": resumed,
        "train_loss": last_train,
        "val_loss": metrics["val_loss"],
        "metrics": metrics,
        "pred_shape": list(prediction_raw.shape),
        "output_dir": str(output_dir),
        "predictions_file": predictions_file,
        "manifest_file": str(manifest_path),
        "meta": data.meta,
    }


def main() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="backslashreplace")
    args = build_parser().parse_args()
    result_json(run(args))


__all__ = [
    "BASELINE_NAME",
    "PROTOCOL_NAME",
    "LossComponents",
    "add_champ_args",
    "build_parser",
    "coarse_target_and_mask",
    "compute_loss_components",
    "config_from_args",
    "main",
    "run",
]

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "STD-MAE-main"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASELINE_DIR / "stdmae"))

from src_model.common.baseline_common import (
    add_common_args,
    checkpoint_path,
    forecast_grid_metrics,
    inverse_minmax,
    load_checkpoint,
    load_project_data,
    masked_mse,
    resolve_device,
    result_json,
    save_checkpoint,
    save_run_outputs,
    set_seed,
    to_numpy,
)


def _load_graphwavenet():
    model_path = BASELINE_DIR / "stdmae" / "stdmae_arch" / "graphwavenet" / "model.py"
    spec = importlib.util.spec_from_file_location("stdmae_graphwavenet_model", model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load GraphWaveNet from {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GraphWaveNet


GraphWaveNet = _load_graphwavenet()


class ProjectSTDMAE(nn.Module):
    def __init__(
        self,
        height: int,
        width: int,
        in_channels: int,
        horizon: int,
        residual_channels: int = 16,
        skip_channels: int = 256,
        end_channels: int = 128,
    ) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.horizon = horizon
        num_nodes = height * width
        supports = [torch.eye(num_nodes)]
        self.hidden_proj = nn.Linear(in_channels, 192)
        self.backbone = GraphWaveNet(
            num_nodes=num_nodes,
            supports=supports,
            dropout=0.0,
            gcn_bool=True,
            addaptadj=True,
            in_dim=in_channels,
            out_dim=horizon,
            residual_channels=residual_channels,
            dilation_channels=residual_channels,
            skip_channels=skip_channels,
            end_channels=end_channels,
            blocks=1,
            layers=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Project data: [B, T, H, W, C]. GraphWaveNet: [B, T, N, C].
        batch, steps, height, width, channels = x.shape
        flat = x.reshape(batch, steps, height * width, channels)
        hidden = self.hidden_proj(flat.mean(dim=1))
        pred = self.backbone(flat, hidden)
        if pred.dim() == 4:
            pred = pred[..., -1]
        return pred.transpose(1, 2).reshape(batch, self.horizon, self.height, self.width)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    data = load_project_data(args, spatial_multiple=2)

    model = ProjectSTDMAE(
        data.height,
        data.width,
        data.in_channels,
        data.horizon,
        residual_channels=args.residual_channels,
        skip_channels=args.skip_channels,
        end_channels=args.end_channels,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_path = checkpoint_path(args, "STD-MAE", invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline="STD-MAE",
                args=args,
                meta=data.meta,
                model=model,
                optimizer=optimizer,
                device=device,
            )
            resumed = start_epoch > 0
            print(f"Resume checkpoint: {ckpt_path} epoch={start_epoch}/{args.epochs}")
        except Exception as exc:
            print(f"Warning: ignoring unusable checkpoint {ckpt_path}: {exc}")

    last_train = train_losses[-1] if train_losses else 0.0
    train_start = time.perf_counter() - training_time_offset
    checkpoint_every = max(1, int(args.checkpoint_every))
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        seen = 0
        for x, y, _seq, _marks, _period, _target_time in data.train_loader:
            pred = model(x.to(device))
            loss = masked_mse(pred, y.to(device), data.active_mask)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_train = float(loss.detach().cpu())
            epoch_loss += last_train * x.size(0)
            seen += x.size(0)
        last_train = epoch_loss / max(seen, 1)
        train_losses.append(last_train)
        if (epoch + 1) % checkpoint_every == 0 or (epoch + 1) == args.epochs:
            save_checkpoint(
                ckpt_path,
                baseline="STD-MAE",
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                train_losses=train_losses,
                training_time=time.perf_counter() - train_start,
                args=args,
                meta=data.meta,
            )
    training_time = time.perf_counter() - train_start

    model.eval()
    val_losses = []
    preds = []
    targets = []
    pred_shape = None
    with torch.no_grad():
        for x, y, _seq, _marks, _period, _target_time in data.val_loader:
            pred = model(x.to(device))
            pred_shape = list(pred.shape)
            val_losses.append(float(masked_mse(pred, y.to(device), data.active_mask).cpu()))
            preds.append(pred.cpu())
            targets.append(y.cpu())

    pred_array = to_numpy(torch.cat(preds, dim=0))
    target_array = to_numpy(torch.cat(targets, dim=0))
    pred_raw = inverse_minmax(pred_array, data.value_min, data.value_max)
    target_raw = inverse_minmax(target_array, data.value_min, data.value_max)
    metrics = forecast_grid_metrics(
        pred_raw,
        target_raw,
        to_numpy(data.active_mask),
        pred_threshold=args.event_pred_threshold,
        target_threshold=args.event_target_threshold,
        target_min_count=args.event_target_min_count,
        top_k=args.event_top_k,
    )
    metrics.update(
        {
            "train_loss": last_train,
            "val_loss": sum(val_losses) / max(len(val_losses), 1),
            "training_time": training_time,
        }
    )
    out_dir = save_run_outputs(
        args,
        "STD-MAE",
        model,
        data,
        {
            "pred": pred_array,
            "target": target_array,
            "pred_raw": pred_raw,
            "target_raw": target_raw,
        },
        metrics,
    )
    predictions_file = "" if args.skip_save_predictions else str(out_dir / "predictions.npz")

    return {
        "baseline": "STD-MAE",
        "status": "ok",
        "resumed": resumed,
        "train_loss": last_train,
        "val_loss": metrics["val_loss"],
        "metrics": metrics,
        "pred_shape": pred_shape,
        "output_dir": str(out_dir),
        "predictions_file": predictions_file,
        "meta": data.meta,
    }


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="STD-MAE project-data runner"))
    parser.add_argument("--residual-channels", type=int, default=16)
    parser.add_argument("--skip-channels", type=int, default=256)
    parser.add_argument("--end-channels", type=int, default=128)
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

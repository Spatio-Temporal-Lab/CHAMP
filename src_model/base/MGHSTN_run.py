from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "MGHSTN"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASELINE_DIR))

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
from model.MGHSTN import RegionFeatureEncoder


class ProjectMGHSTN(nn.Module):
    def __init__(self, in_channels: int, hist_len: int, hidden_size: int = 16) -> None:
        super().__init__()
        self.encoder = RegionFeatureEncoder(
            grid_in_channel=in_channels,
            num_of_transformer_layers=1,
            seq_len=hist_len,
            transformer_hidden_size=hidden_size,
            num_of_target_time_feature=4,
            num_of_heads=1,
        )
        self.head = nn.Sequential(
            nn.Conv2d(hidden_size, 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, target_time: torch.Tensor) -> torch.Tensor:
        # Project data: [B, T, H, W, C]. MGHSTN grid encoder: [B, T, C, H, W].
        x = x.permute(0, 1, 4, 2, 3).contiguous()
        encoded = self.encoder(x, target_time)
        return self.head(encoded).squeeze(1)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    if args.horizon != 1:
        raise ValueError("MGHSTN adaptation currently supports only --horizon 1")
    data = load_project_data(args, spatial_multiple=2)

    model = ProjectMGHSTN(data.in_channels, data.hist_len, hidden_size=args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_path = checkpoint_path(args, "MGHSTN", invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline="MGHSTN",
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
        for x, y, _seq, _marks, _period, target_time in data.train_loader:
            x = x.to(device)
            y = y[:, 0].to(device)
            target_time = target_time.to(device)
            pred = model(x, target_time)
            loss = masked_mse(pred, y, data.active_mask)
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
                baseline="MGHSTN",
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
        for x, y, _seq, _marks, _period, target_time in data.val_loader:
            pred = model(x.to(device), target_time.to(device))
            pred_shape = list(pred.shape)
            target = y[:, 0].to(device)
            val_losses.append(float(masked_mse(pred, target, data.active_mask).cpu()))
            preds.append(pred.unsqueeze(1).cpu())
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
        "MGHSTN",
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
        "baseline": "MGHSTN",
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
    parser = add_common_args(argparse.ArgumentParser(description="MGHSTN project-data runner"))
    parser.add_argument("--hidden-size", type=int, default=16)
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

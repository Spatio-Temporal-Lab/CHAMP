from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "MixLinear"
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
from models.MixLinear import Model as RawMixLinear
from src_model.base.adapter_utils import (
    active_node_indices,
    active_nodes_to_grid,
    grid_to_active_nodes,
)


class PatchedMixLinear(RawMixLinear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        seq_mean = torch.mean(x, dim=1).unsqueeze(1)
        x = (x - seq_mean).permute(0, 2, 1)
        x = self.conv1d(x.reshape(-1, 1, self.seq_len)).reshape(-1, self.enc_in, self.seq_len) + x
        x = x.reshape(batch_size, self.enc_in, -1, self.period_len).permute(0, 1, 3, 2)

        x_o = F.pad(x, (0, self.sqrt_seg_num_x**2 - x.shape[-1], 0, 0, 0, 0))
        x_o = x_o.reshape(batch_size, self.enc_in, self.period_len, self.sqrt_seg_num_x, self.sqrt_seg_num_x)
        x_o = self.TLinear1(x_o).permute(0, 1, 2, 4, 3)
        x_t = self.TLinear2(x_o).permute(0, 1, 2, 4, 3)
        x_t = (
            x_t.reshape(batch_size, self.enc_in, self.period_len, -1)
            .permute(0, 1, 3, 2)
            .reshape(batch_size, self.enc_in, -1)
            .permute(0, 2, 1)
        )

        x_fft = torch.fft.fft(x, dim=3)[:, :, :, : self.lpf]
        x_fft = self.FLinear1(x_fft)
        x_fft = self.FLinear2(x_fft).reshape(batch_size, self.enc_in, self.period_len, -1)
        x_rfft = torch.fft.ifft(x_fft, dim=3).float()
        x_f = x_rfft.permute(0, 1, 3, 2).reshape(batch_size, self.enc_in, -1).permute(0, 2, 1)

        mixed = x_t[:, : self.pred_len, :] * self.alpha + seq_mean + x_f[:, : self.pred_len, :] * (1 - self.alpha)
        return mixed[:, : self.pred_len, :]


class ProjectMixLinear(nn.Module):
    def __init__(self, args: argparse.Namespace, active_mask: torch.Tensor) -> None:
        super().__init__()
        active_indices_np, _coords = active_node_indices(active_mask)
        self.height = int(active_mask.shape[-2])
        self.width = int(active_mask.shape[-1])
        self.hist_len = int(args.hist_len)
        self.horizon = int(args.horizon)
        self.node_count = int(active_indices_np.size)
        self.register_buffer("active_indices", torch.tensor(active_indices_np, dtype=torch.long))

        base_hist_len = max(2, self.hist_len)
        period_len = int(args.period_len)
        period_len = max(2, period_len)
        if period_len % 2 != 0:
            period_len += 1
        period_len = min(period_len, base_hist_len)
        if period_len % 2 != 0:
            period_len = max(2, period_len - 1)
        self.model_hist_len = math.ceil(base_hist_len / period_len) * period_len
        frequency_steps = self.model_hist_len // period_len
        lpf = min(max(1, int(args.lpf)), frequency_steps)

        cfg = SimpleNamespace(
            seq_len=self.model_hist_len,
            pred_len=self.horizon,
            enc_in=self.node_count,
            period_len=period_len,
            lpf=lpf,
            alpha=float(args.alpha),
        )
        self.period_len = period_len
        self.lpf = lpf
        self.model = PatchedMixLinear(cfg)

    def _pad_history(self, node_history: torch.Tensor) -> torch.Tensor:
        if node_history.shape[1] >= self.model_hist_len:
            return node_history[:, -self.model_hist_len :]
        pad_len = self.model_hist_len - node_history.shape[1]
        pad = node_history[:, :1].expand(-1, pad_len, -1)
        return torch.cat([pad, node_history], dim=1)

    def forward_nodes(self, node_history: torch.Tensor) -> torch.Tensor:
        return self.model(self._pad_history(node_history))

    def forward_sequence(self, history_grid: torch.Tensor) -> torch.Tensor:
        node_history = grid_to_active_nodes(history_grid, self.active_indices)
        return self.forward_nodes(node_history)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    data = load_project_data(args, spatial_multiple=1)

    model = ProjectMixLinear(args, data.active_mask).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    data.meta = dict(data.meta)
    data.meta["adapter"] = {
        "baseline_dir": str(BASELINE_DIR),
        "input_source": "primary_grid_only_active_nodes",
        "active_node_count": model.node_count,
        "model_hist_len": model.model_hist_len,
        "period_len": model.period_len,
        "lpf": model.lpf,
    }

    ckpt_path = checkpoint_path(args, "MixLinear", invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline="MixLinear",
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
            history_grid = x[..., 0].to(device)
            pred_nodes = model.forward_sequence(history_grid)
            pred_grid = active_nodes_to_grid(pred_nodes, model.active_indices, model.height, model.width)
            loss = masked_mse(pred_grid, y.to(device), data.active_mask)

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
                baseline="MixLinear",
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
    with torch.no_grad():
        for x, y, _seq, _marks, _period, _target_time in data.val_loader:
            history_grid = x[..., 0].to(device)
            pred_nodes = model.forward_sequence(history_grid)
            pred_grid = active_nodes_to_grid(pred_nodes, model.active_indices, model.height, model.width)
            val_losses.append(float(masked_mse(pred_grid, y.to(device), data.active_mask).cpu()))
            preds.append(pred_grid.cpu())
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
        "MixLinear",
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
        "baseline": "MixLinear",
        "status": "ok",
        "resumed": resumed,
        "train_loss": last_train,
        "val_loss": metrics["val_loss"],
        "metrics": metrics,
        "pred_shape": list(pred_array.shape),
        "output_dir": str(out_dir),
        "predictions_file": predictions_file,
        "meta": data.meta,
    }


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="MixLinear project-data runner"))
    parser.add_argument("--period-len", type=int, default=2)
    parser.add_argument("--lpf", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

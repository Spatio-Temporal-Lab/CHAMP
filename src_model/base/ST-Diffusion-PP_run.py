from __future__ import annotations

import argparse
import importlib.machinery
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "Spatio-temporal-Diffusion-Point-Processes-main"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASELINE_DIR))

from src_model.common.baseline_common import (
    add_common_args,
    checkpoint_path,
    event_target_labels,
    forecast_grid_metrics,
    inverse_minmax,
    load_checkpoint,
    load_project_data,
    resolve_device,
    result_json,
    save_checkpoint,
    save_run_outputs,
    set_seed,
    to_numpy,
)


def _install_tensorflow_stub() -> None:
    if "tensorflow.compat.v1" in sys.modules:
        return
    tensorflow = types.ModuleType("tensorflow")
    compat = types.ModuleType("tensorflow.compat")
    v1 = types.ModuleType("tensorflow.compat.v1")
    tensorflow.__spec__ = importlib.machinery.ModuleSpec("tensorflow", loader=None)
    compat.__spec__ = importlib.machinery.ModuleSpec("tensorflow.compat", loader=None)
    v1.__spec__ = importlib.machinery.ModuleSpec("tensorflow.compat.v1", loader=None)

    class _Tensor:
        pass

    tensorflow.Tensor = _Tensor
    tensorflow.Variable = _Tensor
    tensorflow.compat = compat
    compat.v1 = v1
    sys.modules["tensorflow"] = tensorflow
    sys.modules["tensorflow.compat"] = compat
    sys.modules["tensorflow.compat.v1"] = v1


_install_tensorflow_stub()

from DSTPP import GaussianDiffusion_ST, ST_Diffusion, Transformer_ST


class ProjectDSTPP(nn.Module):
    def __init__(self, active_mask: torch.Tensor, hist_len: int, hidden_dim: int = 16, timesteps: int = 4) -> None:
        super().__init__()
        self.hist_len = hist_len
        self.height = int(active_mask.shape[-2])
        self.width = int(active_mask.shape[-1])
        self.register_buffer("active_mask", active_mask.float())
        self.transformer = Transformer_ST(
            d_model=hidden_dim,
            d_rnn=32,
            d_inner=32,
            n_layers=1,
            n_head=2,
            d_k=8,
            d_v=8,
            dropout=0.0,
            device=torch.device("cpu"),
            loc_dim=2,
            CosSin=True,
        )
        denoiser = ST_Diffusion(
            n_steps=timesteps,
            dim=3,
            num_units=hidden_dim,
            condition=True,
            cond_dim=hidden_dim,
        )
        self.diffusion = GaussianDiffusion_ST(
            denoiser,
            loss_type="l2",
            seq_length=3,
            timesteps=timesteps,
            sampling_timesteps=timesteps,
            objective="pred_noise",
            beta_schedule="cosine",
        )

    def grid_to_events(self, seq: torch.Tensor, time_axis: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # seq: [B, 1, T, H, W]. Create one representative event per frame from active grids only.
        frames = seq[:, 0]
        batch, steps, height, width = frames.shape
        flat = frames.reshape(batch, steps, height * width)
        active = self.active_mask.reshape(-1).bool().to(flat.device)
        neg_inf = torch.full_like(flat, -1e9)
        flat = torch.where(active.view(1, 1, -1), flat, neg_inf)
        flat_idx = flat.argmax(dim=-1)
        row = (flat_idx // width).float()
        col = (flat_idx % width).float()
        loc = torch.stack(((row + 0.5) / height, (col + 0.5) / width), dim=-1)
        if time_axis is None:
            time_axis = torch.linspace(0.1, 1.0, steps, device=seq.device)
        event_time = time_axis.to(seq.device).view(1, steps).repeat(batch, 1)
        return loc, event_time

    def future_target_and_cond(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        full_time = torch.linspace(0.1, 1.0, self.hist_len + 1, device=seq.device)
        hist_loc, hist_time = self.grid_to_events(seq[:, :, :-1], full_time[:-1])
        future_loc, _future_time = self.grid_to_events(seq[:, :, -1:], full_time[-1:])
        enc_out, _mask = self.transformer(hist_loc, hist_time)
        delta = torch.full((seq.shape[0], 1, 1), float(full_time[-1] - full_time[-2]), device=seq.device)
        target = torch.cat([delta, future_loc], dim=-1)
        cond = enc_out[:, -1:].contiguous()
        return target, cond

    def events_to_grid(self, events: torch.Tensor) -> torch.Tensor:
        batch = events.shape[0]
        grid = torch.zeros(batch, 1, self.height * self.width, device=events.device)
        row = torch.clamp((events[:, 0, 1] * self.height).long(), min=0, max=self.height - 1)
        col = torch.clamp((events[:, 0, 2] * self.width).long(), min=0, max=self.width - 1)
        index = row * self.width + col
        grid[torch.arange(batch, device=events.device), 0, index] = 1.0
        grid = grid.view(batch, 1, self.height, self.width)
        return grid * self.active_mask.view(1, 1, self.height, self.width).to(events.device)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        target, cond = self.future_target_and_cond(seq)
        return self.diffusion(target, cond)

    def predict(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        target, cond = self.future_target_and_cond(seq)
        pred = self.diffusion.sample(batch_size=target.shape[0], cond=cond)
        return pred, target, self.events_to_grid(pred), self.events_to_grid(target)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    if args.horizon != 1:
        raise ValueError("ST-Diffusion-PP adaptation currently supports only --horizon 1")
    data = load_project_data(args, spatial_multiple=2)

    model = ProjectDSTPP(
        data.active_mask,
        hist_len=data.hist_len,
        hidden_dim=args.hidden_dim,
        timesteps=args.diffusion_steps,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_path = checkpoint_path(args, "ST-Diffusion-PP", invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline="ST-Diffusion-PP",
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
        for _x, _y, seq, _marks, _period, _target_time in data.train_loader:
            loss = model(seq.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_train = float(loss.detach().cpu())
            epoch_loss += last_train * seq.size(0)
            seen += seq.size(0)
        last_train = epoch_loss / max(seen, 1)
        train_losses.append(last_train)
        if (epoch + 1) % checkpoint_every == 0 or (epoch + 1) == args.epochs:
            save_checkpoint(
                ckpt_path,
                baseline="ST-Diffusion-PP",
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
    pred_events = []
    model_target_events = []
    pred_grids = []
    model_target_grids = []
    true_targets = []
    with torch.no_grad():
        for _x, y, seq, _marks, _period, _target_time in data.val_loader:
            seq = seq.to(device)
            val_losses.append(float(model(seq).cpu()))
            pred_event, model_target_event, pred_grid, model_target_grid = model.predict(seq)
            pred_events.append(pred_event.cpu())
            model_target_events.append(model_target_event.cpu())
            pred_grids.append(pred_grid.cpu())
            model_target_grids.append(model_target_grid.cpu())
            true_targets.append(y.cpu())

    pred_event_array = to_numpy(torch.cat(pred_events, dim=0))
    model_target_event_array = to_numpy(torch.cat(model_target_events, dim=0))
    pred_grid_array = to_numpy(torch.cat(pred_grids, dim=0))
    model_target_grid_array = to_numpy(torch.cat(model_target_grids, dim=0))
    target_array = to_numpy(torch.cat(true_targets, dim=0))
    target_raw = inverse_minmax(target_array, data.value_min, data.value_max)
    target_event_grid_array = event_target_labels(
        target_raw,
        target_threshold=args.event_target_threshold,
        target_min_count=args.event_target_min_count,
    ).astype("float32")
    active_mask = to_numpy(data.active_mask)
    metrics = forecast_grid_metrics(
        pred_grid_array,
        target_raw,
        active_mask,
        pred_threshold=args.event_pred_threshold,
        target_threshold=args.event_target_threshold,
        target_min_count=args.event_target_min_count,
        top_k=args.event_top_k,
        count_target=target_event_grid_array,
        metric_scale="binary_event",
        target_value_source="target_event",
    )
    metrics.update(
        {
            "metric_scale": "binary_event",
            "target_value_source": "target_event",
            "train_loss": last_train,
            "val_loss": sum(val_losses) / max(len(val_losses), 1),
            "training_time": training_time,
        }
    )
    out_dir = save_run_outputs(
        args,
        "ST-Diffusion-PP",
        model,
        data,
        {
            "pred": pred_grid_array,
            "target": target_event_grid_array,
            "target_event": target_event_grid_array,
            "target_scaled": target_array,
            "target_raw": target_raw,
            "pred_event": pred_event_array,
            "model_target_event": model_target_event_array,
            "model_target": model_target_grid_array,
        },
        metrics,
    )
    predictions_file = "" if args.skip_save_predictions else str(out_dir / "predictions.npz")

    return {
        "baseline": "ST-Diffusion-PP",
        "status": "ok",
        "resumed": resumed,
        "train_loss": last_train,
        "val_loss": metrics["val_loss"],
        "metrics": metrics,
        "pred_shape": list(pred_grid_array.shape),
        "output_dir": str(out_dir),
        "predictions_file": predictions_file,
        "meta": data.meta,
    }


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="ST-Diffusion-PP project-data runner"))
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--diffusion-steps", type=int, default=4)
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

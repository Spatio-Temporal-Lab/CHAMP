from __future__ import annotations

import argparse
import math
import sys
import time
import types
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "ST-TTC" / "large_scale_scenario"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASELINE_DIR))


def _install_timm_stub() -> None:
    if "timm.models.vision_transformer" in sys.modules:
        return

    timm = types.ModuleType("timm")
    timm_models = types.ModuleType("timm.models")
    timm_vit = types.ModuleType("timm.models.vision_transformer")

    class Attention(nn.Module):
        def __init__(self, dim, num_heads=1, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
            super().__init__()
            self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)

        def forward(self, x):
            out, _ = self.attn(x, x, x, need_weights=False)
            return self.proj_drop(self.proj(out))

    class Mlp(nn.Module):
        def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
            super().__init__()
            hidden_features = hidden_features or in_features
            out_features = out_features or in_features
            self.net = nn.Sequential(
                nn.Linear(in_features, hidden_features),
                act_layer(),
                nn.Dropout(drop),
                nn.Linear(hidden_features, out_features),
                nn.Dropout(drop),
            )

        def forward(self, x):
            return self.net(x)

    timm_vit.Attention = Attention
    timm_vit.Mlp = Mlp
    sys.modules["timm"] = timm
    sys.modules["timm.models"] = timm_models
    sys.modules["timm.models.vision_transformer"] = timm_vit


_install_timm_stub()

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
from lib.utils import kdTree, reorderData
from models.model import PatchSTG
from src_model.base.adapter_utils import (
    active_node_indices,
    active_nodes_to_grid,
    grid_to_active_nodes,
    marks_to_calendar,
    shifted_grid_target,
)


class SDCModule(nn.Module):
    def __init__(self, num_nodes: int, freq_bins: int, groups: int = 4) -> None:
        super().__init__()
        self.groups = max(1, min(groups, freq_bins))
        self.group_size = max(1, freq_bins // self.groups)
        self.lambda_amp = nn.Parameter(torch.zeros(self.groups, num_nodes, 1))
        self.lambda_phi = nn.Parameter(torch.zeros(self.groups, num_nodes, 1))

    def forward(self, y_pred: torch.Tensor) -> torch.Tensor:
        batch, channels, nodes, steps = y_pred.shape
        spectrum = torch.fft.rfft(y_pred[:, 0], dim=-1)
        amplitude = torch.abs(spectrum)
        phase = torch.angle(spectrum)
        corrected = torch.zeros_like(spectrum)
        for group in range(self.groups):
            start = group * self.group_size
            end = spectrum.shape[-1] if group == self.groups - 1 else min(spectrum.shape[-1], (group + 1) * self.group_size)
            if start >= end:
                continue
            amp = amplitude[:, :, start:end] * (1 + self.lambda_amp[group].unsqueeze(0))
            phi = phase[:, :, start:end] + self.lambda_phi[group].unsqueeze(0)
            corrected[:, :, start:end] = amp * torch.exp(1j * phi)
        restored = torch.fft.irfft(corrected, n=steps, dim=-1)
        return restored.unsqueeze(1)


def _coordinate_similarity(coords: np.ndarray) -> np.ndarray:
    if coords.shape[0] <= 1:
        return np.ones((coords.shape[0], coords.shape[0]), dtype=np.float32)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff.astype(np.float32) ** 2).sum(axis=-1))
    positive = dist[dist > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    scale = max(scale, 1.0)
    sim = np.exp(-dist / scale).astype(np.float32)
    np.fill_diagonal(sim, 1.0)
    return sim


def _partition_nodes(coords: np.ndarray, patch_size: int, recur_times: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    node_count = int(coords.shape[0])
    if node_count <= 1:
        idx = np.arange(node_count, dtype=np.int64)
        return idx, idx, idx, max(1, patch_size), 1

    if recur_times <= 0:
        target_leaf_size = max(1, patch_size)
        leaf_count = max(1.0, node_count / target_leaf_size)
        recur_times = max(1, int(math.ceil(math.log2(leaf_count))))

    locations = np.stack([coords[:, 0].astype(np.float32), coords[:, 1].astype(np.float32)], axis=0)
    similarity = _coordinate_similarity(coords)
    parts_idx, maxlen = kdTree(locations, recur_times, 0)
    patch_size = max(int(patch_size), int(maxlen))
    ori_parts_idx, reo_parts_idx, reo_all_idx = reorderData(parts_idx, maxlen, similarity, patch_size)
    return ori_parts_idx, reo_parts_idx, reo_all_idx, patch_size, len(parts_idx)


class ProjectSTTTC(nn.Module):
    def __init__(self, args: argparse.Namespace, active_mask: torch.Tensor) -> None:
        super().__init__()
        flat_active, coords = active_node_indices(active_mask)
        ori_idx, reo_idx, all_idx, spa_patchsize, spa_patchnum = _partition_nodes(
            coords, args.spa_patchsize, args.recur_times
        )
        self.height = int(active_mask.shape[-2])
        self.width = int(active_mask.shape[-1])
        self.hist_len = int(args.hist_len)
        self.tod_bins = int(args.tod_bins)
        self.dow_bins = int(args.dow_bins)
        self.node_count = int(flat_active.size)
        self.spa_patchsize = int(spa_patchsize)
        self.spa_patchnum = int(spa_patchnum)
        self.recur_times = int(args.recur_times if args.recur_times > 0 else max(1, int(round(math.log2(max(spa_patchnum, 1))))))
        self.register_buffer("active_indices", torch.tensor(flat_active, dtype=torch.long))
        self.model = PatchSTG(
            tem_patchsize=1,
            tem_patchnum=self.hist_len,
            node_num=self.node_count,
            spa_patchsize=self.spa_patchsize,
            spa_patchnum=self.spa_patchnum,
            tod=self.tod_bins,
            dow=self.dow_bins,
            layers=args.layers,
            factors=max(1, int(args.factors)),
            input_dims=args.input_dims,
            node_dims=args.node_dims,
            tod_dims=args.tod_dims,
            dow_dims=args.dow_dims,
            ori_parts_idx=ori_idx,
            reo_parts_idx=reo_idx,
            reo_all_idx=all_idx,
        )

    def _build_te(self, marks: torch.Tensor) -> torch.Tensor:
        calendar = marks_to_calendar(marks)
        tod = (calendar[..., 2] * 24 + calendar[..., 3]) % self.tod_bins
        dow = calendar[..., 2] % self.dow_bins
        te = torch.stack([tod, dow], dim=-1)
        return te.unsqueeze(2).expand(-1, -1, self.node_count, -1).contiguous()

    def forward_nodes(self, node_history: torch.Tensor, marks: torch.Tensor) -> torch.Tensor:
        te = self._build_te(marks)
        return self.model(node_history.unsqueeze(-1), te).squeeze(-1)

    def forward_sequence(self, history_grid: torch.Tensor, marks: torch.Tensor) -> torch.Tensor:
        node_history = grid_to_active_nodes(history_grid, self.active_indices)
        return self.forward_nodes(node_history, marks)


def _rollout_predictions(
    model: ProjectSTTTC,
    history_grid: torch.Tensor,
    marks_full: torch.Tensor,
    horizon: int,
    calibrator: SDCModule | None = None,
) -> torch.Tensor:
    current_nodes = grid_to_active_nodes(history_grid, model.active_indices)
    predictions = []
    for step in range(horizon):
        marks_enc = marks_full[:, step : step + model.hist_len]
        pred_nodes = model.forward_nodes(current_nodes, marks_enc)
        if calibrator is not None:
            pred_nodes = calibrator(pred_nodes.permute(0, 2, 1).unsqueeze(1)).squeeze(1).permute(0, 2, 1)
        next_nodes = pred_nodes[:, -1]
        predictions.append(next_nodes)
        current_nodes = torch.cat([current_nodes[:, 1:], next_nodes.unsqueeze(1)], dim=1)
    return torch.stack(predictions, dim=1)


def _evaluate_plain(
    model: ProjectSTTTC,
    data,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    preds = []
    targets = []
    val_losses = []
    with torch.no_grad():
        for x, y, _seq, marks, _period, _target_time in data.val_loader:
            history_grid = x[..., 0].to(device)
            pred_nodes = _rollout_predictions(model, history_grid, marks.to(device), data.horizon)
            pred_grid = active_nodes_to_grid(pred_nodes, model.active_indices, model.height, model.width)
            val_losses.append(float(masked_mse(pred_grid, y.to(device), data.active_mask).cpu()))
            preds.append(pred_grid.cpu())
            targets.append(y.cpu())
    return to_numpy(torch.cat(preds, dim=0)), to_numpy(torch.cat(targets, dim=0)), val_losses


def _evaluate_ttc(
    model: ProjectSTTTC,
    data,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    freq_bins = model.hist_len // 2 + 1
    calibrator = SDCModule(model.node_count, freq_bins, groups=args.ttc_groups).to(device)
    calibrator_optim = torch.optim.Adam(calibrator.parameters(), lr=args.ttc_lr)
    max_history = max(1, len(data.val_loader.dataset) - 1)
    memory = deque(maxlen=min(max(1, int(args.ttc_queue_len)), max_history))
    preds = []
    targets = []
    val_losses = []
    dataset = data.val_loader.dataset

    for index in range(len(dataset)):
        x, y, seq, marks, _period, _target_time = dataset[index]
        history_grid = x.unsqueeze(0)[..., 0].to(device)
        y = y.unsqueeze(0).to(device)
        seq = seq.unsqueeze(0).to(device)
        marks = marks.unsqueeze(0).to(device)

        with torch.no_grad():
            pred_nodes = _rollout_predictions(model, history_grid, marks, data.horizon, calibrator=calibrator)
            pred_grid = active_nodes_to_grid(pred_nodes, model.active_indices, model.height, model.width)

        preds.append(pred_grid.cpu())
        targets.append(y.cpu())
        val_losses.append(float(masked_mse(pred_grid, y, data.active_mask).cpu()))

        shift_target = shifted_grid_target(seq, model.hist_len)
        shift_target_nodes = grid_to_active_nodes(shift_target, model.active_indices)
        memory.append((grid_to_active_nodes(history_grid, model.active_indices).detach(), marks[:, : model.hist_len].detach(), shift_target_nodes.detach()))

        if len(memory) == memory.maxlen:
            past_nodes, past_marks, past_target = memory.popleft()
            calibrator.train()
            calibrator_optim.zero_grad()
            pred_seq = model.forward_nodes(past_nodes, past_marks)
            pred_seq = calibrator(pred_seq.permute(0, 2, 1).unsqueeze(1)).squeeze(1).permute(0, 2, 1)
            loss = F.mse_loss(pred_seq, past_target)
            loss.backward()
            calibrator_optim.step()
            calibrator.eval()

    return to_numpy(torch.cat(preds, dim=0)), to_numpy(torch.cat(targets, dim=0)), val_losses


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    data = load_project_data(args, spatial_multiple=2)

    model = ProjectSTTTC(args, data.active_mask).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    data.meta = dict(data.meta)
    data.meta["adapter"] = {
        "baseline_dir": str(BASELINE_DIR),
        "input_source": "primary_grid_only",
        "active_node_count": model.node_count,
        "spa_patchsize": model.spa_patchsize,
        "spa_patchnum": model.spa_patchnum,
        "tod_bins": model.tod_bins,
        "use_ttc": bool(args.use_ttc),
        "ttc_queue_len_requested": int(args.ttc_queue_len),
        "ttc_queue_len_effective": min(
            max(1, int(args.ttc_queue_len)),
            max(1, len(data.val_loader.dataset) - 1),
        ),
    }

    ckpt_path = checkpoint_path(args, "ST-TTC", invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline="ST-TTC",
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
        for x, _y, seq, marks, _period, _target_time in data.train_loader:
            history_grid = x[..., 0].to(device)
            target_grid = shifted_grid_target(seq.to(device), data.hist_len)
            pred_nodes = model.forward_sequence(history_grid, marks[:, : data.hist_len].to(device))
            pred_grid = active_nodes_to_grid(pred_nodes, model.active_indices, model.height, model.width)
            loss = masked_mse(pred_grid, target_grid, data.active_mask)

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
                baseline="ST-TTC",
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
    if args.use_ttc:
        pred_array, target_array, val_losses = _evaluate_ttc(model, data, device, args)
    else:
        pred_array, target_array, val_losses = _evaluate_plain(model, data, device)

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
        "ST-TTC",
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
        "baseline": "ST-TTC",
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
    parser = add_common_args(argparse.ArgumentParser(description="ST-TTC project-data runner"))
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--factors", type=int, default=1)
    parser.add_argument("--input-dims", type=int, default=16)
    parser.add_argument("--node-dims", type=int, default=16)
    parser.add_argument("--tod-dims", type=int, default=8)
    parser.add_argument("--dow-dims", type=int, default=8)
    parser.add_argument("--spa-patchsize", type=int, default=8)
    parser.add_argument("--recur-times", type=int, default=0)
    parser.add_argument("--tod-bins", type=int, default=168)
    parser.add_argument("--dow-bins", type=int, default=7)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ttc-groups", type=int, default=4)
    parser.add_argument("--ttc-lr", type=float, default=1e-4)
    parser.add_argument("--ttc-queue-len", type=int, default=4)
    parser.add_argument("--use-ttc", dest="use_ttc", action="store_true")
    parser.add_argument("--no-use-ttc", dest="use_ttc", action="store_false")
    parser.set_defaults(use_ttc=True)
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

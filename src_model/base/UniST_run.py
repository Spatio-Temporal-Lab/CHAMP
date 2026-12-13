from __future__ import annotations

import argparse
import math
import sys
import time
import types
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "UniST-main"
SRC_DIR = BASELINE_DIR / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC_DIR))


def _install_timm_stub() -> None:
    if "timm.models.layers" in sys.modules:
        return

    timm = types.ModuleType("timm")
    timm_models = types.ModuleType("timm.models")
    timm_layers = types.ModuleType("timm.models.layers")
    timm_vit = types.ModuleType("timm.models.vision_transformer")

    def to_2tuple(value):
        return value if isinstance(value, tuple) else (value, value)

    class DropPath(nn.Identity):
        def __init__(self, drop_prob: float = 0.0) -> None:
            super().__init__()

    class Mlp(nn.Module):
        def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
            super().__init__()
            hidden_features = hidden_features or in_features
            out_features = out_features or in_features
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = act_layer()
            self.drop1 = nn.Dropout(drop)
            self.fc2 = nn.Linear(hidden_features, out_features)
            self.drop2 = nn.Dropout(drop)

        def forward(self, x):
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop1(x)
            x = self.fc2(x)
            return self.drop2(x)

    timm_layers.to_2tuple = to_2tuple
    timm_vit.DropPath = DropPath
    timm_vit.Mlp = Mlp
    sys.modules["timm"] = timm
    sys.modules["timm.models"] = timm_models
    sys.modules["timm.models.layers"] = timm_layers
    sys.modules["timm.models.vision_transformer"] = timm_vit


_install_timm_stub()

from src_model.common.baseline_common import (
    add_common_args,
    checkpoint_path,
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
from model import UniST


def _make_unist_args(args: argparse.Namespace, hist_len: int, horizon: int) -> SimpleNamespace:
    return SimpleNamespace(
        dataset="PedHeadache",
        his_len=hist_len,
        pred_len=horizon,
        patch_size=args.patch_size,
        t_patch_size=args.t_patch_size,
        pos_emb="SinCos",
        no_qkv_bias=0,
        prompt_ST=0,
        num_memory_spatial=16,
        num_memory_temporal=16,
        conv_num=1,
        prompt_content="s_p_c",
        mode="training",
    )


class ProjectUniST(nn.Module):
    def __init__(self, args: argparse.Namespace, hist_len: int, horizon: int) -> None:
        super().__init__()
        self.args = _make_unist_args(args, hist_len, horizon)
        self.model = UniST(
            embed_dim=args.embed_dim,
            depth=args.depth,
            decoder_embed_dim=args.decoder_embed_dim,
            decoder_depth=args.decoder_depth,
            num_heads=args.num_heads,
            decoder_num_heads=args.decoder_num_heads,
            mlp_ratio=args.mlp_ratio,
            t_patch_size=self.args.t_patch_size,
            patch_size=self.args.patch_size,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            pos_emb=self.args.pos_emb,
            no_qkv_bias=bool(self.args.no_qkv_bias),
            args=self.args,
        )
        total_patches = (hist_len + horizon) // self.args.t_patch_size
        prediction_patches = horizon // self.args.t_patch_size
        self.mask_ratio = math.nextafter(
            prediction_patches / total_patches,
            0.0,
        )

    def forward_outputs(
        self, seq: torch.Tensor, marks: torch.Tensor, period: torch.Tensor, mode: str = "backward"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss1, loss2, pred, target, _mask = self.model(
            [seq, marks, period],
            mask_ratio=self.mask_ratio,
            mask_strategy="temporal",
            data="PedHeadache",
            mode=mode,
        )
        pred_grid = self.model.unpatchify(pred)[:, -self.args.pred_len :, :, :]
        target_grid = self.model.unpatchify(target)[:, -self.args.pred_len :, :, :]
        return loss1 + 0.1 * loss2, pred_grid, target_grid

    def forward(self, seq: torch.Tensor, marks: torch.Tensor, period: torch.Tensor, mode: str = "backward") -> torch.Tensor:
        loss, _pred_grid, _target_grid = self.forward_outputs(seq, marks, period, mode=mode)
        return loss


def run(args: argparse.Namespace) -> dict:
    if args.patch_size < 1 or args.t_patch_size < 1:
        raise ValueError("--patch-size and --t-patch-size must be at least 1")
    if args.hist_len % args.t_patch_size or args.horizon % args.t_patch_size:
        raise ValueError(
            "--hist-len and --horizon must each be divisible by --t-patch-size"
        )
    set_seed(args.seed)
    device = resolve_device(args.device)
    data = load_project_data(args, spatial_multiple=args.patch_size)

    model = ProjectUniST(args, data.hist_len, data.horizon).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_path = checkpoint_path(args, "UniST", invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline="UniST",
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
        for _x, _y, seq, marks, period, _target_time in data.train_loader:
            loss = model(seq.to(device), marks.to(device), period.to(device), mode="backward")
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
                baseline="UniST",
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
        for _x, y, seq, marks, period, _target_time in data.val_loader:
            loss, pred_grid, _target_grid = model.forward_outputs(
                seq.to(device), marks.to(device), period.to(device), mode="forward"
            )
            val_losses.append(float(loss.cpu()))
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
        "UniST",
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
        "baseline": "UniST",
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
    parser = add_common_args(argparse.ArgumentParser(description="UniST project-data runner"))
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--decoder-embed-dim", type=int, default=32)
    parser.add_argument("--decoder-depth", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--decoder-num-heads", type=int, default=4)
    parser.add_argument("--mlp-ratio", type=float, default=2.0)
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--t-patch-size", type=int, default=1)
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

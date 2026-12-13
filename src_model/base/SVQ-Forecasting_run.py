from __future__ import annotations

import argparse
import sys
import types
import time
from pathlib import Path

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "SVQ-Forecasting"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASELINE_DIR))


def _install_vector_quantize_stub() -> None:
    if "vector_quantize_pytorch" in sys.modules:
        return

    module = types.ModuleType("vector_quantize_pytorch")

    class _DummyQuantizer(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()

        def forward(self, x, *args, **kwargs):
            if x.dim() == 3:
                batch, length, _ = x.shape
            else:
                batch, length = x.shape[0], x.shape[1]
            indices = torch.zeros((batch, length), device=x.device, dtype=torch.long)
            loss = torch.tensor([0.0], device=x.device)
            return x, indices, loss

    for name in [
        "VectorQuantize",
        "ResidualVQ",
        "GroupedResidualVQ",
        "FSQ",
        "LFQ",
        "RandomProjectionQuantizer",
        "ResidualFSQ",
        "ResidualLFQ",
    ]:
        setattr(module, name, _DummyQuantizer)
    sys.modules["vector_quantize_pytorch"] = module


def _install_timm_stub() -> None:
    if "timm.models.layers" in sys.modules:
        return

    timm = types.ModuleType("timm")
    timm_models = types.ModuleType("timm.models")
    timm_layers = types.ModuleType("timm.models.layers")
    timm_convnext = types.ModuleType("timm.models.convnext")
    timm_mlp = types.ModuleType("timm.models.mlp_mixer")
    timm_swin = types.ModuleType("timm.models.swin_transformer")
    timm_vit = types.ModuleType("timm.models.vision_transformer")

    class DropPath(nn.Identity):
        def __init__(self, drop_prob: float = 0.0) -> None:
            super().__init__()

    def trunc_normal_(tensor, std: float = 0.02):
        with torch.no_grad():
            return tensor.normal_(0.0, std)

    class _IdentityBlock(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()

        def forward(self, x, *args, **kwargs):
            return x

    timm_layers.DropPath = DropPath
    timm_layers.trunc_normal_ = trunc_normal_
    timm_convnext.ConvNeXtBlock = _IdentityBlock
    timm_mlp.MixerBlock = _IdentityBlock
    timm_swin.SwinTransformerBlock = _IdentityBlock
    timm_swin.window_partition = lambda x, *args, **kwargs: x
    timm_swin.window_reverse = lambda x, *args, **kwargs: x
    timm_vit.Block = _IdentityBlock

    sys.modules["timm"] = timm
    sys.modules["timm.models"] = timm_models
    sys.modules["timm.models.layers"] = timm_layers
    sys.modules["timm.models.convnext"] = timm_convnext
    sys.modules["timm.models.mlp_mixer"] = timm_mlp
    sys.modules["timm.models.swin_transformer"] = timm_swin
    sys.modules["timm.models.vision_transformer"] = timm_vit


_install_vector_quantize_stub()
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
from openstl.models.simvpvq_model import SimVPVQ_Model
from src_model.base.adapter_utils import shifted_grid_target


class ProjectSVQForecasting(nn.Module):
    def __init__(self, args: argparse.Namespace, height: int, width: int) -> None:
        super().__init__()
        self.hist_len = int(args.hist_len)
        self.height = height
        self.width = width
        self.model = SimVPVQ_Model(
            in_shape=(self.hist_len, 1, height, width),
            hid_S=args.hid_s,
            hid_T=args.hid_t,
            N_S=args.n_s,
            N_T=args.n_t,
            model_type=args.model_type,
            mlp_ratio=args.mlp_ratio,
            drop=args.dropout,
            drop_path=args.drop_path,
            post_vq=args.post_vq,
            vq_type="svq",
            vq_kwargs={
                "input_dim": args.hid_s,
                "codebook_size": args.vq_codebook_size,
                "freeze_codebook": args.vq_freeze_codebook,
                "nonlinear": not args.vq_linear,
                "middim": args.vq_hidden_dim,
            },
            noise=args.noise,
        )

    def forward_sequence(self, history_grid: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pred, auxilary_loss, _perplexity, _continuous, _quantize, _code_weight, _codebook = self.model(
            history_grid.unsqueeze(2)
        )
        return pred.squeeze(2), auxilary_loss


def _rollout_predictions(model: ProjectSVQForecasting, history_grid: torch.Tensor, horizon: int) -> torch.Tensor:
    current = history_grid
    predictions = []
    for _step in range(horizon):
        pred_seq, _aux = model.forward_sequence(current)
        next_frame = pred_seq[:, -1]
        predictions.append(next_frame)
        current = torch.cat([current[:, 1:], next_frame.unsqueeze(1)], dim=1)
    return torch.stack(predictions, dim=1)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    data = load_project_data(args, spatial_multiple=4)

    model = ProjectSVQForecasting(args, data.height, data.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    data.meta = dict(data.meta)
    data.meta["adapter"] = {
        "baseline_dir": str(BASELINE_DIR),
        "input_source": "primary_grid_only",
        "model_type": args.model_type,
        "vq_codebook_size": args.vq_codebook_size,
        "post_vq": bool(args.post_vq),
    }

    ckpt_path = checkpoint_path(args, "SVQ-Forecasting", invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline="SVQ-Forecasting",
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
        for x, _y, seq, _marks, _period, _target_time in data.train_loader:
            history_grid = x[..., 0].to(device)
            target_grid = shifted_grid_target(seq.to(device), data.hist_len)
            pred_grid, aux_losses = model.forward_sequence(history_grid)
            loss = masked_mse(pred_grid, target_grid, data.active_mask)
            for aux_loss in aux_losses.values():
                loss = loss + aux_loss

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
                baseline="SVQ-Forecasting",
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
            pred_grid = _rollout_predictions(model, history_grid, data.horizon)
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
        "SVQ-Forecasting",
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
        "baseline": "SVQ-Forecasting",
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
    parser = add_common_args(argparse.ArgumentParser(description="SVQ-Forecasting project-data runner"))
    parser.add_argument("--hid-s", type=int, default=8)
    parser.add_argument("--hid-t", type=int, default=32)
    parser.add_argument("--n-s", type=int, default=4)
    parser.add_argument("--n-t", type=int, default=2)
    parser.add_argument("--model-type", default="gSTA")
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--drop-path", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--post-vq", action="store_true")
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--vq-codebook-size", type=int, default=64)
    parser.add_argument("--vq-hidden-dim", type=int, default=32)
    parser.add_argument("--vq-freeze-codebook", action="store_true")
    parser.add_argument("--vq-linear", action="store_true")
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

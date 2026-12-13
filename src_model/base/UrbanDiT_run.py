from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "UrbanDiT" / "src"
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


def _install_timm_stub() -> None:
    if "timm.models.vision_transformer" in sys.modules:
        return

    timm = types.ModuleType("timm")
    timm_models = types.ModuleType("timm.models")
    timm_vit = types.ModuleType("timm.models.vision_transformer")

    class PatchEmbed(nn.Module):
        def __init__(self, img_size=32, patch_size=2, in_chans=1, embed_dim=16, bias=True):
            super().__init__()
            self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.proj(x)
            return x.flatten(2).transpose(1, 2)

    class Attention(nn.Module):
        def __init__(self, dim, num_heads=1, qkv_bias=True, attn_drop=0.0, proj_drop=0.0, **kwargs):
            super().__init__()
            self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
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

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    timm_vit.PatchEmbed = PatchEmbed
    timm_vit.Attention = Attention
    timm_vit.Mlp = Mlp
    sys.modules["timm"] = timm
    sys.modules["timm.models"] = timm_models
    sys.modules["timm.models.vision_transformer"] = timm_vit


def _install_torch_geometric_stub() -> None:
    if "torch_geometric.nn.conv" in sys.modules:
        return

    tg = types.ModuleType("torch_geometric")
    tg_nn = types.ModuleType("torch_geometric.nn")
    tg_conv = types.ModuleType("torch_geometric.nn.conv")

    class GCNConv(nn.Module):
        def __init__(self, in_channels: int, out_channels: int) -> None:
            super().__init__()
            self.linear = nn.Linear(in_channels, out_channels)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_att: torch.Tensor | None = None) -> torch.Tensor:
            return self.linear(x)

    tg_conv.GCNConv = GCNConv
    sys.modules["torch_geometric"] = tg
    sys.modules["torch_geometric.nn"] = tg_nn
    sys.modules["torch_geometric.nn.conv"] = tg_conv


def _load_patched_urbandit_models():
    module_name = "_urbandit_models_patched"
    if module_name in sys.modules:
        return sys.modules[module_name]

    _install_timm_stub()
    _install_torch_geometric_stub()

    source_path = BASELINE_DIR / "models.py"
    source = source_path.read_text(encoding="utf-8")
    broken = """        for block in self.blocks:\n            x = block(x, c, num_frames=None)      , pt=prompt['pt'], ps=prompt['ps'], pf = prompt['pf'], pms=prompt['pms'],pmt=prompt['pmt'])                      # (N, T, D)\n"""
    fixed = """        for block in self.blocks:\n            x = block(\n                x,\n                c,\n                num_frames=None,\n                pt=prompt['pt'],\n                ps=prompt['ps'],\n                pf=prompt['pf'],\n                pms=prompt['pms'],\n                pmt=prompt['pmt'],\n            )  # (N, T, D)\n"""
    if broken not in source:
        raise RuntimeError("UrbanDiT source patch target not found; upstream file layout changed.")
    source = source.replace(broken, fixed)

    module = types.ModuleType(module_name)
    module.__file__ = str(source_path)
    sys.modules[module_name] = module
    exec(compile(source, str(source_path), "exec"), module.__dict__)
    return module


def _future_mask(
    batch_size: int,
    hist_len: int,
    horizon: int,
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.zeros((batch_size, hist_len + horizon, height, width), device=device)
    mask[:, hist_len:] = 1.0
    return mask


class ProjectUrbanDiT(nn.Module):
    def __init__(self, args: argparse.Namespace, height: int, width: int) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.hist_len = int(args.hist_len)
        self.horizon = int(args.horizon)
        self.diffusion_steps = max(1, int(args.diffusion_steps))
        self.inference_steps = max(1, int(args.inference_steps))
        self.inference_noise = float(args.inference_noise)
        self.hour_num = str(args.hour_num)
        self.data_name = f"Grid_{self.hour_num}"

        urbandit_module = _load_patched_urbandit_models()
        model_args = SimpleNamespace(
            time_patch=1,
            t_patch_len=int(args.t_patch_len),
            stride=int(args.stride),
            pred_len=self.horizon,
            his_len=self.hist_len,
            is_spatial=int(args.is_spatial),
            num_memory=int(args.num_memory),
            fft=int(args.fft_mode),
            fft_thred=int(args.fft_threshold_mode),
            prompt_content=str(args.prompt_content),
            is_prompt=int(args.is_prompt),
        )
        self.model = urbandit_module.UrbanDiT_models[args.model_name](
            input_size=height,
            in_channels=1,
            learn_sigma=False,
            args=model_args,
        )

    def _timestamps(self, marks: torch.Tensor) -> torch.Tensor:
        return marks[..., :2].long()

    def training_step(self, seq: torch.Tensor, marks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        clean = seq[:, 0].unsqueeze(2)
        batch_size = clean.shape[0]
        device = clean.device
        future_mask = _future_mask(batch_size, self.hist_len, self.horizon, self.height, self.width, device)
        timesteps = torch.randint(0, self.diffusion_steps, (batch_size,), device=device, dtype=torch.long)
        sigma = (timesteps.float() + 1.0) / float(self.diffusion_steps)
        sigma = sigma.view(batch_size, 1, 1, 1, 1)
        noise = torch.randn_like(clean)
        noisy = clean * (1.0 - future_mask.unsqueeze(2)) + (clean * (1.0 - sigma) + noise * sigma) * future_mask.unsqueeze(2)
        pred = self.model(
            noisy,
            timesteps,
            self._timestamps(marks).to(device),
            self.hour_num,
            mask=future_mask,
            data_name=self.data_name,
        )
        return pred[:, self.hist_len :, 0], clean[:, self.hist_len :, 0]

    def predict(self, history_grid: torch.Tensor, marks: torch.Tensor) -> torch.Tensor:
        batch_size = history_grid.shape[0]
        device = history_grid.device
        seq = torch.zeros((batch_size, self.hist_len + self.horizon, 1, self.height, self.width), device=device)
        seq[:, : self.hist_len, 0] = history_grid
        future_mask = _future_mask(batch_size, self.hist_len, self.horizon, self.height, self.width, device)
        seq[:, self.hist_len :, 0] = torch.randn_like(seq[:, self.hist_len :, 0]) * self.inference_noise

        if self.inference_steps == 1:
            time_index_list = [self.diffusion_steps - 1]
        else:
            time_index_list = []
            for step in range(self.inference_steps):
                ratio = 1.0 - step / max(self.inference_steps - 1, 1)
                time_index_list.append(int(round(ratio * (self.diffusion_steps - 1))))

        for step_index in time_index_list:
            timesteps = torch.full((batch_size,), step_index, device=device, dtype=torch.long)
            pred = self.model(
                seq,
                timesteps,
                self._timestamps(marks).to(device),
                self.hour_num,
                mask=future_mask,
                data_name=self.data_name,
            )
            seq = seq * (1.0 - future_mask.unsqueeze(2)) + pred * future_mask.unsqueeze(2)
        return seq[:, self.hist_len :, 0]


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    data = load_project_data(args, spatial_multiple=2)

    model = ProjectUrbanDiT(args, data.height, data.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    data.meta = dict(data.meta)
    data.meta["adapter"] = {
        "baseline_dir": str(BASELINE_DIR),
        "input_source": "primary_grid_only",
        "model_name": args.model_name,
        "diffusion_steps": model.diffusion_steps,
        "inference_steps": model.inference_steps,
        "patched_source_import": True,
        "timm_backend": "local_stub",
        "torch_geometric_backend": "local_stub",
        "training_objective": "masked_future_denoising",
    }

    ckpt_path = checkpoint_path(args, "UrbanDiT", invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline="UrbanDiT",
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
        for _x, y, seq, marks, _period, _target_time in data.train_loader:
            pred_future, target_future = model.training_step(seq.to(device), marks.to(device))
            loss = masked_mse(pred_future, target_future, data.active_mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            last_train = float(loss.detach().cpu())
            epoch_loss += last_train * y.size(0)
            seen += y.size(0)

        last_train = epoch_loss / max(seen, 1)
        train_losses.append(last_train)
        if (epoch + 1) % checkpoint_every == 0 or (epoch + 1) == args.epochs:
            save_checkpoint(
                ckpt_path,
                baseline="UrbanDiT",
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
        for x, y, _seq, marks, _period, _target_time in data.val_loader:
            pred_grid = model.predict(x[..., 0].to(device), marks.to(device))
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
        "UrbanDiT",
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
        "baseline": "UrbanDiT",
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
    parser = add_common_args(argparse.ArgumentParser(description="UrbanDiT project-data runner"))
    parser.add_argument("--model-name", default="UrbanDiT-S/1", choices=["UrbanDiT-S/1", "UrbanDiT-S/2", "UrbanDiT-S/3"])
    parser.add_argument("--diffusion-steps", type=int, default=8)
    parser.add_argument("--inference-steps", type=int, default=4)
    parser.add_argument("--inference-noise", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hour-num", default="24")
    parser.add_argument("--t-patch-len", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--is-spatial", type=int, default=1)
    parser.add_argument("--num-memory", type=int, default=32)
    parser.add_argument("--fft-mode", type=int, default=1)
    parser.add_argument("--fft-threshold-mode", type=int, default=0)
    parser.add_argument("--is-prompt", type=int, default=0)
    parser.add_argument("--prompt-content", default="")
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

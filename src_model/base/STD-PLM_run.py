from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "STD-PLM-master" / "code" / "STD-PLM" / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASELINE_DIR))


def _install_dependency_stubs() -> None:
    if "torchcde" not in sys.modules:
        sys.modules["torchcde"] = types.ModuleType("torchcde")


_install_dependency_stubs()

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
from model.model import STALLM


@contextlib.contextmanager
def _redirect_cuda(default_device: torch.device):
    tensor_cuda = torch.Tensor.cuda
    module_cuda = torch.nn.Module.cuda

    def _tensor_to_device(self, device=None, non_blocking=False, memory_format=None):
        target = default_device if device is None else torch.device(device)
        return self.to(target, non_blocking=non_blocking)

    def _module_to_device(self, device=None):
        target = default_device if device is None else torch.device(device)
        return self.to(target)

    torch.Tensor.cuda = _tensor_to_device
    torch.nn.Module.cuda = _module_to_device
    try:
        yield
    finally:
        torch.Tensor.cuda = tensor_cuda
        torch.nn.Module.cuda = module_cuda


def _sinusoidal_table(length: int, dim: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / max(dim, 1))
    )
    table = torch.zeros(length, dim, dtype=torch.float32)
    table[:, 0::2] = torch.sin(position * div_term)
    table[:, 1::2] = torch.cos(position * div_term[: dim // 2])
    return table


class LocalTransformerBackbone(nn.Module):
    def __init__(
        self,
        *,
        emb_dim: int,
        num_layers: int,
        num_heads: int,
        ff_hidden_dim: int,
        dropout: float,
        max_tokens: int,
    ) -> None:
        super().__init__()
        if emb_dim % num_heads != 0:
            raise ValueError(f"embed_dim={emb_dim} must be divisible by num_heads={num_heads}")

        self.emb_dim = emb_dim
        layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=num_heads,
            dim_feedforward=ff_hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.input_norm = nn.LayerNorm(emb_dim)
        self.output_norm = nn.LayerNorm(emb_dim)
        self.register_buffer("position_table", _sinusoidal_table(max_tokens, emb_dim), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token_count = x.shape[1]
        if token_count > self.position_table.shape[0]:
            position_table = _sinusoidal_table(token_count, self.emb_dim).to(x.device)
        else:
            position_table = self.position_table[:token_count].to(x.device)
        hidden = self.input_norm(x + position_table.unsqueeze(0))
        hidden = self.encoder(hidden)
        return self.output_norm(hidden)

    def getembedding(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("LocalTransformerBackbone does not support prompt-prefix embeddings")

    def gettokenizer(self):
        raise RuntimeError("LocalTransformerBackbone does not support tokenization")


def _marks_to_timestamp(marks: torch.Tensor) -> torch.Tensor:
    if marks.shape[-1] >= 5:
        return marks[..., :5].long()
    marks = marks.long()
    batch, steps, _ = marks.shape
    month = torch.ones((batch, steps, 1), dtype=torch.long, device=marks.device)
    day = torch.ones((batch, steps, 1), dtype=torch.long, device=marks.device)
    weekday = marks[..., :1] % 7
    hour = marks[..., 1:2] % 24
    minute = torch.zeros((batch, steps, 1), dtype=torch.long, device=marks.device)
    return torch.cat([month, day, weekday, hour, minute], dim=-1)


def _build_active_grid_graph(
    active_mask: np.ndarray,
    *,
    include_diagonals: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    flat_active = np.flatnonzero(active_mask.reshape(-1) > 0)
    if flat_active.size == 0:
        flat_active = np.arange(active_mask.size, dtype=np.int64)

    height, width = active_mask.shape
    coords = np.column_stack(np.unravel_index(flat_active, (height, width))).astype(np.int64)
    lookup = {int(flat_idx): node_idx for node_idx, flat_idx in enumerate(flat_active.tolist())}

    adj = np.eye(flat_active.size, dtype=np.float32)
    dist = np.zeros((flat_active.size, flat_active.size), dtype=np.float32)
    neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if include_diagonals:
        neighbors += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    for node_idx, (row, col) in enumerate(coords.tolist()):
        for d_row, d_col in neighbors:
            n_row = row + d_row
            n_col = col + d_col
            if not (0 <= n_row < height and 0 <= n_col < width):
                continue
            neighbor_flat = n_row * width + n_col
            neighbor_idx = lookup.get(int(neighbor_flat))
            if neighbor_idx is None:
                continue
            adj[node_idx, neighbor_idx] = 1.0
            dist[node_idx, neighbor_idx] = float(math.hypot(d_row, d_col))

    return flat_active.astype(np.int64), coords, adj, dist


def _sum_aux_losses(aux_losses: list[torch.Tensor]) -> torch.Tensor:
    if not aux_losses:
        return torch.tensor(0.0)
    total = aux_losses[0]
    for loss in aux_losses[1:]:
        total = total + loss
    return total


class PatchedSTALLM(STALLM):
    def forward(self, x: torch.Tensor, timestamp: torch.Tensor, prompt_prefix, mask: torch.Tensor):
        other_loss = []

        timestamp = timestamp[:, : self.sample_len, :]
        batch, node_count, _ = x.shape
        te = self.timeembedding(timestamp)
        ne = self.node_embd_layer() if self.use_node_embedding else None

        spatial_token = self.spatialTokenizer(x, te, ne, mask)
        if self.topological_sort_node:
            spatial_token = spatial_token[:, self.node_order, :]

        st_embedding = spatial_token
        s_num = node_count
        if self.use_sandglassAttn:
            s_num = self.sag_tokens
            st_embedding, attn_weights = self.sandglassAttn.encode(st_embedding)
            if not self.wo_conloss:
                scale = attn_weights.sum(dim=1)
                sag_score = torch.einsum("bmn,bhn->bhm", self.adj_mx[None, :, :], attn_weights)
                other_loss.append(-((sag_score * attn_weights - attn_weights * attn_weights)).sum(dim=2).mean() * 10)
                dirichlet = torch.distributions.dirichlet.Dirichlet(self.alpha)
                other_loss.append(-dirichlet.log_prob(torch.softmax(scale, dim=-1)).sum())

        if self.use_timetoken:
            time_tokens = self.timeTokenizer(x, te, mask)
            time_tokens_idx = st_embedding.shape[1]
            st_embedding = torch.cat([time_tokens, st_embedding], dim=1)
        else:
            time_tokens = None
            time_tokens_idx = 0

        if prompt_prefix is not None:
            prompt_len, _ = prompt_prefix.shape
            prompt_embedding = self.basemodel.getembedding(prompt_prefix).view(1, prompt_len, -1)
            prompt_embedding = prompt_embedding.repeat(batch, 1, 1)
            st_embedding = torch.cat([prompt_embedding, st_embedding], dim=1)

        hidden_state = self.basemodel(st_embedding)
        s_state = hidden_state[:, -s_num:, :]

        if self.use_sandglassAttn:
            s_state = self.sandglassAttn.decode(s_state, spatial_token)
        s_state = s_state + spatial_token

        if self.topological_sort_node:
            s_state = s_state[:, self.node_order_rev, :]

        if self.use_timetoken and time_tokens is not None:
            t_state = hidden_state[:, -time_tokens_idx - 1 : -time_tokens_idx, :]
            t_state = t_state + time_tokens[:, -1:, :]
            s_state = s_state + t_state

        s_state = self.layer_norm(s_state)
        out = self.out_mlp(s_state)
        return out, other_loss


class ProjectSTDPLM(nn.Module):
    def __init__(self, args: argparse.Namespace, active_mask: torch.Tensor, in_channels: int, device: torch.device) -> None:
        super().__init__()
        height = int(active_mask.shape[-2])
        width = int(active_mask.shape[-1])
        flat_active, coords, adj_mx, dist_mx = _build_active_grid_graph(
            to_numpy(active_mask), include_diagonals=args.graph_diagonals
        )
        node_count = int(flat_active.size)
        trunc_k = max(1, min(int(args.trunc_k), node_count))
        sag_tokens = max(1, min(int(args.sag_tokens), node_count))
        max_tokens = node_count + 2 + (int(args.prompt_prefix_tokens) if args.prompt_prefix_tokens > 0 else 0)

        self.height = height
        self.width = width
        self.in_channels = in_channels
        self.horizon = int(args.horizon)
        self.node_count = node_count
        self.graph_edge_count = int(np.count_nonzero(adj_mx) - node_count)
        self.register_buffer("active_indices", torch.tensor(flat_active, dtype=torch.long))
        self.register_buffer("active_coords", torch.tensor(coords, dtype=torch.long))

        backbone = LocalTransformerBackbone(
            emb_dim=args.embed_dim,
            num_layers=args.llm_layers,
            num_heads=args.num_heads,
            ff_hidden_dim=args.ff_hidden_dim,
            dropout=args.dropout,
            max_tokens=max_tokens,
        )

        with _redirect_cuda(device):
            self.model = PatchedSTALLM(
                basemodel=backbone,
                sample_len=args.hist_len,
                output_len=args.horizon,
                input_dim=in_channels,
                output_dim=1,
                node_emb_dim=args.node_emb_dim,
                sag_dim=args.sag_dim,
                sag_tokens=sag_tokens,
                adj_mx=adj_mx,
                dis_mx=dist_mx,
                use_node_embedding=not args.no_node_embedding,
                use_timetoken=not args.no_time_token,
                use_sandglassAttn=not args.no_sandglass_attn,
                dropout=args.dropout,
                trunc_k=trunc_k,
                t_dim=args.t_dim,
                wo_conloss=args.wo_conloss,
            )

    def forward(self, x: torch.Tensor, marks: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        batch, steps, height, width, channels = x.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected in_channels={self.in_channels}, got {channels}")
        if (height, width) != (self.height, self.width):
            raise ValueError(f"Expected grid {(self.height, self.width)}, got {(height, width)}")

        flat = x.reshape(batch, steps, height * width, channels)
        node_hist = flat.index_select(dim=2, index=self.active_indices)
        cond_mask = torch.ones_like(node_hist)
        timestamp = _marks_to_timestamp(marks)
        model_input = node_hist.permute(0, 2, 1, 3).contiguous().view(batch, self.node_count, steps * channels)
        pred_flat, aux_losses = self.model(model_input, timestamp, None, cond_mask)
        pred_nodes = pred_flat.view(batch, self.node_count, self.horizon, 1).permute(0, 2, 1, 3).contiguous()

        pred_grid = x.new_zeros((batch, self.horizon, height * width))
        pred_grid[:, :, self.active_indices] = pred_nodes.squeeze(-1)
        return pred_grid.view(batch, self.horizon, height, width), aux_losses


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    data = load_project_data(args, spatial_multiple=2)

    model = ProjectSTDPLM(args, data.active_mask, data.in_channels, device).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    data.meta = dict(data.meta)
    data.meta["adapter"] = {
        "baseline_dir": str(BASELINE_DIR),
        "node_count": model.node_count,
        "graph_edge_count": model.graph_edge_count,
        "graph_diagonals": bool(args.graph_diagonals),
        "input_channels": data.in_channels,
        "llm_backbone": "local_transformer",
    }

    ckpt_path = checkpoint_path(args, "STD-PLM", invalidate_metrics=True)
    start_epoch = 0
    train_losses: list[float] = []
    training_time_offset = 0.0
    resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, train_losses, training_time_offset = load_checkpoint(
                ckpt_path,
                baseline="STD-PLM",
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
        for x, y, _seq, marks, _period, _target_time in data.train_loader:
            x = x.to(device)
            y = y.to(device)
            marks = marks.to(device)

            pred, aux_losses = model(x, marks)
            loss_main = masked_mse(pred, y, data.active_mask)
            loss = loss_main + _sum_aux_losses(aux_losses).to(loss_main.device)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            last_train = float(loss_main.detach().cpu())
            epoch_loss += last_train * x.size(0)
            seen += x.size(0)

        last_train = epoch_loss / max(seen, 1)
        train_losses.append(last_train)
        if (epoch + 1) % checkpoint_every == 0 or (epoch + 1) == args.epochs:
            save_checkpoint(
                ckpt_path,
                baseline="STD-PLM",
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
        for x, y, _seq, marks, _period, _target_time in data.val_loader:
            pred, _aux_losses = model(x.to(device), marks.to(device))
            pred_shape = list(pred.shape)
            target = y.to(device)
            val_losses.append(float(masked_mse(pred, target, data.active_mask).cpu()))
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
        "STD-PLM",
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
        "baseline": "STD-PLM",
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
    parser = add_common_args(argparse.ArgumentParser(description="STD-PLM project-data runner"))
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--llm-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ff-hidden-dim", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--t-dim", type=int, default=32)
    parser.add_argument("--node-emb-dim", type=int, default=64)
    parser.add_argument("--trunc-k", type=int, default=16)
    parser.add_argument("--sag-dim", type=int, default=128)
    parser.add_argument("--sag-tokens", type=int, default=64)
    parser.add_argument("--wo-conloss", action="store_true")
    parser.add_argument("--graph-diagonals", action="store_true")
    parser.add_argument("--no-node-embedding", action="store_true")
    parser.add_argument("--no-time-token", action="store_true")
    parser.add_argument("--no-sandglass-attn", action="store_true")
    parser.add_argument(
        "--prompt-prefix-tokens",
        type=int,
        default=0,
        help="Reserved token budget for future prompt-prefix support when sizing the local transformer.",
    )
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

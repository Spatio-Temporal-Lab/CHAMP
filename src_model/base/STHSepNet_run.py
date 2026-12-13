from __future__ import annotations

import argparse
import contextlib
import sys
import types
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "src" / "base" / "STHSepNet-main"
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
from src_model.base.adapter_utils import (
    active_node_indices,
    active_nodes_to_grid,
    grid_to_active_nodes,
    marks_to_calendar,
    shifted_grid_target,
)


def _install_transformers_stub(hidden_size: int) -> None:
    if "transformers" in sys.modules:
        return

    transformers = types.ModuleType("transformers")

    class _Logging:
        @staticmethod
        def set_verbosity_error() -> None:
            return None

    class _Config:
        def __init__(self, *, hidden_size_value: int) -> None:
            self.hidden_size = hidden_size_value
            self.num_hidden_layers = 2
            self.output_attentions = True
            self.output_hidden_states = True

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls(hidden_size_value=hidden_size)

    class _TokenizerOutput:
        def __init__(self, input_ids: torch.Tensor) -> None:
            self.input_ids = input_ids

    class _Tokenizer:
        eos_token = "[EOS]"
        pad_token = "[PAD]"

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def add_special_tokens(self, *args, **kwargs) -> int:
            return 0

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=2048):
            if isinstance(texts, str):
                texts = [texts]
            token_count = max(4, min(max_length, max(len(text.split()) for text in texts)))
            input_ids = torch.zeros((len(texts), token_count), dtype=torch.long)
            return _TokenizerOutput(input_ids)

    class _FFBlock(nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.ff = nn.Sequential(
                nn.Linear(hidden, hidden * 2),
                nn.GELU(),
                nn.Linear(hidden * 2, hidden),
            )
            self.norm = nn.LayerNorm(hidden)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.norm(x + self.ff(x))

    class _Model(nn.Module):
        def __init__(self, config: _Config | None = None, torch_dtype=None, *args, **kwargs) -> None:
            super().__init__()
            self.config = config or _Config(hidden_size_value=hidden_size)
            self.embeddings = nn.Embedding(4096, self.config.hidden_size)
            self.layers = nn.ModuleList([_FFBlock(self.config.hidden_size) for _ in range(self.config.num_hidden_layers)])
            if torch_dtype is not None and torch_dtype in (torch.float16, torch.bfloat16):
                self.to(torch.float32)

        @classmethod
        def from_pretrained(cls, *args, config=None, torch_dtype=None, **kwargs):
            return cls(config=config, torch_dtype=torch_dtype)

        def get_input_embeddings(self):
            return self.embeddings

        def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
            if inputs_embeds is None:
                inputs_embeds = self.embeddings(input_ids)
            hidden = inputs_embeds
            for layer in self.layers:
                hidden = layer(hidden)
            return SimpleNamespace(last_hidden_state=hidden, hidden_states=[hidden], attentions=None)

    for name in ["LlamaConfig", "GPT2Config", "BertConfig", "AutoConfig"]:
        setattr(transformers, name, _Config)
    for name in ["LlamaModel", "GPT2Model", "BertModel", "AutoModel", "AutoModelForCausalLM", "Qwen2ForCausalLM"]:
        setattr(transformers, name, _Model)
    for name in ["LlamaTokenizer", "GPT2Tokenizer", "BertTokenizer", "AutoTokenizer"]:
        setattr(transformers, name, _Tokenizer)
    transformers.logging = _Logging()
    sys.modules["transformers"] = transformers


def _install_layers_alias() -> None:
    if "layers" in sys.modules:
        return
    layers_pkg = types.ModuleType("layers")
    layers_pkg.__path__ = [str(BASELINE_DIR / "layer")]
    sys.modules["layers"] = layers_pkg


@contextlib.contextmanager
def _patched_sthsepnet_runtime(default_device: torch.device):
    tensor_to = torch.Tensor.to
    module_to = torch.nn.Module.to
    cuda_available = torch.cuda.is_available

    def _map_device(device_arg):
        if device_arg is None:
            return None
        if isinstance(device_arg, str) and device_arg.startswith("cuda"):
            return default_device
        if isinstance(device_arg, torch.device) and device_arg.type == "cuda":
            return default_device
        return device_arg

    def _map_dtype(dtype_arg):
        if dtype_arg in (torch.float16, torch.bfloat16):
            return torch.float32
        return dtype_arg

    def _patched_tensor_to(self, *args, **kwargs):
        args = list(args)
        if args:
            if isinstance(args[0], (str, torch.device)):
                args[0] = _map_device(args[0])
            else:
                args[0] = _map_dtype(args[0])
        if "device" in kwargs:
            kwargs["device"] = _map_device(kwargs["device"])
        if "dtype" in kwargs:
            kwargs["dtype"] = _map_dtype(kwargs["dtype"])
        return tensor_to(self, *args, **kwargs)

    def _patched_module_to(self, *args, **kwargs):
        args = list(args)
        if args:
            if isinstance(args[0], (str, torch.device)):
                args[0] = _map_device(args[0])
            else:
                args[0] = _map_dtype(args[0])
        if "device" in kwargs:
            kwargs["device"] = _map_device(kwargs["device"])
        if "dtype" in kwargs:
            kwargs["dtype"] = _map_dtype(kwargs["dtype"])
        return module_to(self, *args, **kwargs)

    torch.Tensor.to = _patched_tensor_to
    torch.nn.Module.to = _patched_module_to
    if default_device.type != "cuda":
        torch.cuda.is_available = lambda: False
    try:
        yield
    finally:
        torch.Tensor.to = tensor_to
        torch.nn.Module.to = module_to
        torch.cuda.is_available = cuda_available


def _build_grid_adjacency(coords: np.ndarray, include_diagonals: bool) -> np.ndarray:
    node_count = int(coords.shape[0])
    adj = np.eye(node_count, dtype=np.float32)
    lookup = {tuple(coord.tolist()): index for index, coord in enumerate(coords)}
    neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if include_diagonals:
        neighbors += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for node_index, (row, col) in enumerate(coords.tolist()):
        for d_row, d_col in neighbors:
            target = lookup.get((row + d_row, col + d_col))
            if target is not None:
                adj[node_index, target] = 1.0
    return adj


def _write_adjacency_csv(path: Path, adjacency: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = np.zeros((1, adjacency.shape[1]), dtype=np.float32)
    payload = np.vstack([header, adjacency.astype(np.float32)])
    pd.DataFrame(payload).to_csv(path, index=False, header=False)


class ProjectSTHSepNet(nn.Module):
    def __init__(self, args: argparse.Namespace, data, device: torch.device) -> None:
        super().__init__()
        active_indices_np, coords = active_node_indices(data.active_mask)
        adjacency = _build_grid_adjacency(coords, include_diagonals=args.graph_diagonals)
        cache_dir = ROOT / "results" / "cache" / "sthsepnet_adapter"
        adj_file = cache_dir / (
            f"{args.time_scale}_{args.space_scale}m_hist{args.hist_len}_"
            f"crop{data.meta['crop']['row_start']}_{data.meta['crop']['col_start']}_"
            f"nodes{adjacency.shape[0]}.csv"
        )
        _write_adjacency_csv(adj_file, adjacency)

        self.height = int(data.active_mask.shape[-2])
        self.width = int(data.active_mask.shape[-1])
        self.hist_len = int(args.hist_len)
        self.node_count = int(active_indices_np.size)
        self.register_buffer("active_indices", torch.tensor(active_indices_np, dtype=torch.long))

        cfg = SimpleNamespace(
            task_name="long_term_forecast",
            pred_len=self.hist_len,
            seq_len=self.hist_len,
            d_ff=args.d_ff,
            min_values=np.zeros(self.node_count, dtype=np.float32),
            max_values=np.ones(self.node_count, dtype=np.float32),
            llm_dim=args.llm_dim,
            patch_len=min(int(args.patch_len), self.hist_len),
            stride=max(1, min(int(args.stride), self.hist_len)),
            root_path=str(adj_file.parent),
            adjacency_path=adj_file.name,
            gcn_true=True,
            hgcn_true=False,
            hgat_true=True,
            adaptive_hyperhgnn=args.adaptive_hyperhgnn,
            temporl_true=True,
            static=False,
            scale_hyperedges=max(1, min(int(args.scale_hyperedges), self.node_count)),
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            theta=args.theta,
            node_num=self.node_count,
            fusion_gate=args.fusion_gate,
            llm_model="BERT",
            llm_layers=args.llm_layers,
            prompt_domain=0,
            data="PedHeadache",
            dropout=args.dropout,
            d_model=args.d_model,
            n_heads=args.n_heads,
            enc_in=self.node_count,
            embed="learned",
        )

        from models.ST_SepNet import Model as RawSTHSepNet

        self.model = RawSTHSepNet(cfg).to(device)
        self.model.top_k = min(getattr(self.model, "top_k", self.hist_len), self.hist_len)
        if hasattr(self.model, "sthgnn"):
            if hasattr(self.model.sthgnn, "gc"):
                self.model.sthgnn.gc.k = min(getattr(self.model.sthgnn.gc, "k", self.node_count), self.node_count)
            if hasattr(self.model.sthgnn, "hgc") and hasattr(self.model.sthgnn.hgc, "scale_hyperedges"):
                self.model.sthgnn.hgc.scale_hyperedges = min(
                    int(self.model.sthgnn.hgc.scale_hyperedges), self.node_count
                )

    def forward_nodes(
        self,
        node_history: torch.Tensor,
        marks_enc: torch.Tensor,
        marks_dec: torch.Tensor,
        *,
        enc_offset: int = 0,
        dec_offset: int = 1,
    ) -> torch.Tensor:
        x_mark_enc = marks_to_calendar(marks_enc, start_offset=enc_offset).to(node_history.device).float()
        x_mark_dec = marks_to_calendar(marks_dec, start_offset=dec_offset).to(node_history.device).float()
        dec_stub = torch.zeros_like(node_history)
        return self.model(node_history, x_mark_enc, dec_stub, x_mark_dec)

    def forward_sequence(self, history_grid: torch.Tensor, marks_enc: torch.Tensor, marks_dec: torch.Tensor) -> torch.Tensor:
        node_history = grid_to_active_nodes(history_grid, self.active_indices)
        return self.forward_nodes(node_history, marks_enc, marks_dec)


def _rollout_predictions(
    model: ProjectSTHSepNet,
    history_grid: torch.Tensor,
    marks_full: torch.Tensor,
    horizon: int,
) -> torch.Tensor:
    current_nodes = grid_to_active_nodes(history_grid, model.active_indices)
    predictions = []
    for step in range(horizon):
        marks_enc = marks_full[:, step : step + model.hist_len]
        marks_dec = marks_full[:, step + 1 : step + 1 + model.hist_len]
        pred_nodes = model.forward_nodes(
            current_nodes,
            marks_enc,
            marks_dec,
            enc_offset=step,
            dec_offset=step + 1,
        )
        next_nodes = pred_nodes[:, -1]
        predictions.append(next_nodes)
        current_nodes = torch.cat([current_nodes[:, 1:], next_nodes.unsqueeze(1)], dim=1)
    return torch.stack(predictions, dim=1)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    data = load_project_data(args, spatial_multiple=2)

    _install_layers_alias()
    _install_transformers_stub(args.llm_dim)

    with _patched_sthsepnet_runtime(device):
        model = ProjectSTHSepNet(args, data, device).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        data.meta = dict(data.meta)
        data.meta["adapter"] = {
            "baseline_dir": str(BASELINE_DIR),
            "input_source": "primary_grid_only",
            "active_node_count": model.node_count,
            "llm_backend": "local_stub",
            "fusion_gate": args.fusion_gate,
        }

        ckpt_path = checkpoint_path(args, "STHSepNet", invalidate_metrics=True)
        start_epoch = 0
        train_losses: list[float] = []
        training_time_offset = 0.0
        resumed = False
        if args.resume and ckpt_path.exists():
            try:
                start_epoch, train_losses, training_time_offset = load_checkpoint(
                    ckpt_path,
                    baseline="STHSepNet",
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
                pred_nodes = model.forward_sequence(
                    history_grid,
                    marks[:, : data.hist_len].to(device),
                    marks[:, 1 : data.hist_len + 1].to(device),
                )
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
                    baseline="STHSepNet",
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
                history_grid = x[..., 0].to(device)
                pred_nodes = _rollout_predictions(model, history_grid, marks.to(device), data.horizon)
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
        "STHSepNet",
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
        "baseline": "STHSepNet",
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
    parser = add_common_args(argparse.ArgumentParser(description="STHSepNet project-data runner"))
    parser.add_argument("--llm-dim", type=int, default=128)
    parser.add_argument("--llm-layers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=16)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--patch-len", type=int, default=2)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--fusion-gate", default="adaptive", choices=["adaptive", "attentiongate", "lstmgate", "hyperstgnn"])
    parser.add_argument("--adaptive-hyperhgnn", default="hgat", choices=["hgcn", "hgat", "hsage"])
    parser.add_argument("--scale-hyperedges", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--theta", type=float, default=0.2)
    parser.add_argument("--graph-diagonals", action="store_true")
    args = parser.parse_args()
    result_json(run(args))


if __name__ == "__main__":
    main()

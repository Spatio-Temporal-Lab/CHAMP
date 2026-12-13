from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple, cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
HEADACHE_DIR = ROOT / "data" / "chongqing" / "headache"
POI_DIR = ROOT / "data" / "chongqing" / "POI"
PREPROCESS_CACHE_ROOT = ROOT / "results" / "cache" / "baseline_preprocessed"
PREPROCESS_CACHE_VERSION = 2
SUPPORTED_TIME_SCALES = ["year", "quarter", "month", "week", "day"]
DATA_TIME_SCALE_MAP: dict[str, str] = {
    "month": "month",  # Use natural month data instead of month4w
}
TIME_SCALE_STEP_HOURS = {
    "day": 24,
    "week": 24 * 7,
    "month": 24 * 30,
    "quarter": 24 * 91,
    "year": 24 * 365,
}


@dataclass
class ProjectData:
    train_loader: DataLoader
    val_loader: DataLoader
    mask: torch.Tensor
    active_mask: torch.Tensor
    meta: Dict[str, object]
    in_channels: int
    height: int
    width: int
    hist_len: int
    horizon: int
    value_min: float
    value_max: float


class SlidingWindowDataset(Dataset):
    def __init__(
        self,
        grid: np.ndarray,
        poi: np.ndarray,
        *,
        start: int,
        count: int,
        hist_len: int,
        horizon: int,
        time_scale: str,
    ) -> None:
        self.grid = torch.from_numpy(grid)
        self.poi = torch.from_numpy(poi)
        self.start = int(start)
        self.count = int(count)
        self.hist_len = int(hist_len)
        self.horizon = int(horizon)
        self.time_scale = time_scale

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        if index < 0:
            index += self.count
        if index < 0 or index >= self.count:
            raise IndexError(index)

        window_start = self.start + index
        window_length = self.hist_len + self.horizon
        window = self.grid[window_start : window_start + window_length]
        history = window[: self.hist_len]
        future = window[self.hist_len :]
        poi_history = self.poi.unsqueeze(0).expand(self.hist_len, -1, -1, -1)
        x = torch.cat([history.unsqueeze(-1), poi_history], dim=-1)
        seq = window.unsqueeze(0)
        marks = torch.from_numpy(
            _time_marks(window_start, window_length, self.time_scale)
        )
        periods = window.unsqueeze(0).expand(3, -1, -1, -1)
        target_time = torch.from_numpy(
            _target_time_features(window_start + self.hist_len, self.grid.shape[0])
        )
        return x, future, seq, marks, periods, target_time


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--time-scale", default="week", choices=SUPPORTED_TIME_SCALES)
    parser.add_argument("--space-scale", default="4000")
    parser.add_argument("--hist-len", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=6,
        help="Maximum sliding windows to use. Set 0 or a negative value to use all available windows.",
    )
    parser.add_argument(
        "--spatial-size",
        type=int,
        default=8,
        help="Crop size for the spatial region. Set 0 or a negative value to use the largest valid crop.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", default="results/baselines")
    parser.add_argument("--experiment-name", default="")
    parser.add_argument(
        "--headache-dir",
        default=None,
        help="Override the headache grid directory. Defaults to data/chongqing/headache.",
    )
    parser.add_argument(
        "--poi-dir",
        default=None,
        help="Override the POI grid directory. Defaults to data/chongqing/POI.",
    )
    parser.add_argument("--skip-save-model", action="store_true")
    parser.add_argument("--skip-save-predictions", action="store_true")
    parser.add_argument("--no-preprocess-cache", action="store_true")
    parser.add_argument("--resume", dest="resume", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument(
        "--event-pred-threshold",
        type=float,
        default=0.5,
        help="Raw predicted value threshold used to convert predictions to event/no-event labels.",
    )
    parser.add_argument(
        "--event-target-threshold",
        type=float,
        default=0.0,
        help="Raw target value threshold used to convert true values to event/no-event labels.",
    )
    parser.add_argument(
        "--event-target-min-count",
        type=float,
        default=None,
        help=(
            "Optional inclusive minimum true count for an event. When provided, "
            "this clearer >= rule takes precedence over --event-target-threshold."
        ),
    )
    parser.add_argument(
        "--event-top-k",
        default="",
        help=(
            "Optional comma-separated alert budgets (for example 1,5,10) used "
            "to report per-step Precision/Recall/HitRate@K."
        ),
    )
    parser.add_argument(
        "--active-mask-scope", default="full", choices=["full", "loaded"]
    )
    parser.set_defaults(resume=True)
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def read_meta(path: Path) -> Tuple[int, ...]:
    with path.open("r", encoding="utf-8") as f:
        return tuple(int(float(x)) for x in f.readline().strip().split(",") if x != "")


def _load_grid_prefix(
    path: Path, max_steps: int | None
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing grid file: {path}")
    steps, rows, cols = read_meta(path)
    if max_steps is None:
        steps_to_read = steps
    else:
        steps_to_read = min(int(max_steps), steps)
    if steps_to_read <= 0:
        raise ValueError(f"No usable time steps in {path}")
    values = pd.read_csv(
        path, skiprows=1, header=None, nrows=steps_to_read * rows
    ).to_numpy(dtype=np.float32)
    expected = steps_to_read * rows * cols
    if values.size < expected:
        raise ValueError(
            f"Grid shape mismatch for {path}: got {values.size}, expected at least {expected}"
        )
    return values.reshape(-1)[:expected].reshape(steps_to_read, rows, cols), (
        steps,
        rows,
        cols,
    )


def _load_active_mask(
    path: Path, rows: int, cols: int, loaded_grid: np.ndarray, scope: str
) -> np.ndarray:
    if scope == "loaded":
        return np.any(loaded_grid != 0, axis=0)

    active = np.zeros((rows, cols), dtype=bool)
    for chunk in pd.read_csv(path, skiprows=1, header=None, chunksize=rows):
        values = chunk.to_numpy(dtype=np.float32)
        if values.shape[1] != cols:
            values = values.reshape(-1, cols)
        active[: values.shape[0]] |= values != 0
    return active


def _load_mask(path: Path, expected_rows: int, expected_cols: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing mask file: {path}")
    rows, cols = read_meta(path)
    if (rows, cols) != (expected_rows, expected_cols):
        raise ValueError(
            f"Mask shape mismatch: {(rows, cols)} vs {(expected_rows, expected_cols)}"
        )
    values = pd.read_csv(path, skiprows=1, header=None).to_numpy(dtype=np.float32)
    if values.size != rows * cols:
        raise ValueError(f"Mask size mismatch for {path}")
    return values.reshape(rows, cols)


def _load_poi(
    space_scale: str,
    expected_rows: int,
    expected_cols: int,
    poi_dir: Path | None = None,
) -> np.ndarray:
    path = (poi_dir or POI_DIR) / f"poi_grid_{space_scale}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing POI file: {path}")
    meta = read_meta(path)
    if len(meta) >= 3:
        rows, cols, feat = meta[:3]
    else:
        rows, cols = meta[:2]
        raw_width = pd.read_csv(path, skiprows=1, header=None, nrows=1).shape[1]
        feat = raw_width // (rows * cols)
    if (rows, cols) != (expected_rows, expected_cols):
        raise ValueError(
            f"POI shape mismatch: {(rows, cols)} vs {(expected_rows, expected_cols)}"
        )
    values = pd.read_csv(path, skiprows=1, header=None).to_numpy(dtype=np.float32)
    if values.size != rows * cols * feat:
        raise ValueError(f"POI size mismatch for {path}")
    return values.reshape(rows, cols, feat)


def _multiple_limited_size(size: int, limit: int, multiple: int) -> int:
    out = min(size, limit)
    if multiple > 1:
        out = out - (out % multiple)
    if out <= 0:
        out = min(size, limit)
    return max(1, out)


def _best_crop(
    mask: np.ndarray, spatial_size: int, multiple: int = 2
) -> Tuple[slice, slice]:
    rows, cols = mask.shape
    crop_rows = _multiple_limited_size(spatial_size, rows, multiple)
    crop_cols = _multiple_limited_size(spatial_size, cols, multiple)
    if crop_rows > rows or crop_cols > cols:
        raise ValueError(f"Crop {crop_rows}x{crop_cols} exceeds mask {rows}x{cols}")

    integ = (
        np.pad(mask, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    )
    sums = (
        integ[crop_rows:, crop_cols:]
        - integ[:-crop_rows, crop_cols:]
        - integ[crop_rows:, :-crop_cols]
        + integ[:-crop_rows, :-crop_cols]
    )
    r, c = np.unravel_index(int(np.argmax(sums)), sums.shape)
    return slice(r, r + crop_rows), slice(c, c + crop_cols)


def _fit_minmax(
    values: np.ndarray, valid_mask: np.ndarray | None = None
) -> Tuple[np.ndarray, float, float]:
    values = values.astype(np.float32, copy=False)
    if valid_mask is not None and valid_mask.any():
        selected = values[..., valid_mask.astype(bool)]
    else:
        selected = values.reshape(-1)
    v_min = float(np.nanmin(selected))
    v_max = float(np.nanmax(selected))
    if not np.isfinite(v_min) or not np.isfinite(v_max) or abs(v_max - v_min) < 1e-8:
        return np.zeros_like(values, dtype=np.float32), v_min, v_max
    return ((values - v_min) / (v_max - v_min)).astype(np.float32), v_min, v_max


def inverse_minmax(
    values: np.ndarray, value_min: float, value_max: float
) -> np.ndarray:
    if abs(value_max - value_min) < 1e-8:
        return np.zeros_like(values, dtype=np.float32) + value_min
    return values.astype(np.float32) * (value_max - value_min) + value_min


def _normalize_poi(poi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(poi, dtype=np.float32)
    for i in range(poi.shape[-1]):
        channel = poi[..., i]
        c_min = float(np.nanmin(channel))
        c_max = float(np.nanmax(channel))
        if abs(c_max - c_min) >= 1e-8:
            out[..., i] = (channel - c_min) / (c_max - c_min)
    return out


def resolve_data_time_scale(time_scale: str) -> str:
    return DATA_TIME_SCALE_MAP.get(time_scale, time_scale)


def _resolve_input_dir(path_text: str | None, default: Path) -> Path:
    raw = str(path_text or "").strip()
    if not raw:
        return default
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _dataset_token(*values: str | None) -> str:
    digest = hashlib.sha1(
        "||".join(str(value or "") for value in values).encode("utf-8")
    ).hexdigest()
    return digest[:10]


def _preprocess_cache_key(
    args: argparse.Namespace, spatial_multiple: int, data_time_scale: str
) -> str:
    return (
        f"v{PREPROCESS_CACHE_VERSION}_"
        f"dataset-{_dataset_token(getattr(args, 'headache_dir', None), getattr(args, 'poi_dir', None))}_"
        f"{args.time_scale}_data-{data_time_scale}_"
        f"{args.space_scale}m_hist{args.hist_len}_hor{args.horizon}_"
        f"samples{args.max_samples}_spatial{args.spatial_size}_"
        f"mask-{args.active_mask_scope}_mult{spatial_multiple}"
    )


def _source_signature(*paths: Path) -> dict[str, dict[str, object]]:
    signature: dict[str, dict[str, object]] = {}
    for path in paths:
        stat = path.stat()
        signature[str(path)] = {
            "mtime_ns": int(stat.st_mtime_ns),
            "size": int(stat.st_size),
        }
    return signature


def _preprocess_cache_paths(
    args: argparse.Namespace, spatial_multiple: int, data_time_scale: str
) -> tuple[Path, Path, Path]:
    cache_dir = _resolved_child(
        PREPROCESS_CACHE_ROOT,
        _slug(_preprocess_cache_key(args, spatial_multiple, data_time_scale)),
    )
    return cache_dir, cache_dir / "dataset.npz", cache_dir / "meta.json"


def _build_project_data(
    args: argparse.Namespace,
    grid: np.ndarray,
    poi: np.ndarray,
    mask: np.ndarray,
    active_mask: np.ndarray,
    meta: dict[str, object],
    train_count: int,
    value_min: float,
    value_max: float,
) -> ProjectData:
    sample_count_value = meta["samples"]
    if not isinstance(sample_count_value, (int, np.integer)):
        raise ValueError(
            f"Invalid sample count in project metadata: {sample_count_value!r}"
        )
    sample_count = int(sample_count_value)
    data_time_scale = str(meta["data_time_scale"])
    train_ds = SlidingWindowDataset(
        grid,
        poi,
        start=0,
        count=train_count,
        hist_len=args.hist_len,
        horizon=args.horizon,
        time_scale=data_time_scale,
    )
    val_ds = SlidingWindowDataset(
        grid,
        poi,
        start=train_count,
        count=sample_count - train_count,
        hist_len=args.hist_len,
        horizon=args.horizon,
        time_scale=data_time_scale,
    )

    return ProjectData(
        train_loader=DataLoader(train_ds, batch_size=args.batch_size, shuffle=True),
        val_loader=DataLoader(val_ds, batch_size=args.batch_size, shuffle=False),
        mask=torch.tensor(mask, dtype=torch.float32),
        active_mask=torch.tensor(active_mask, dtype=torch.float32),
        meta=meta,
        in_channels=1 + int(poi.shape[-1]),
        height=int(grid.shape[1]),
        width=int(grid.shape[2]),
        hist_len=args.hist_len,
        horizon=args.horizon,
        value_min=value_min,
        value_max=value_max,
    )


def _load_preprocessed_cache(
    args: argparse.Namespace,
    cache_data_path: Path,
    cache_meta_path: Path,
    expected_config: dict[str, object],
    expected_signature: dict[str, dict[str, object]],
) -> ProjectData | None:
    if not cache_data_path.exists() or not cache_meta_path.exists():
        return None

    payload = json.loads(cache_meta_path.read_text(encoding="utf-8"))
    if payload.get("cache_version") != PREPROCESS_CACHE_VERSION:
        return None
    if payload.get("cache_config") != expected_config:
        return None
    if payload.get("source_signature") != expected_signature:
        return None

    with np.load(cache_data_path, allow_pickle=False) as cache_npz:
        grid = cache_npz["grid"]
        poi = cache_npz["poi"]
        mask = cache_npz["mask"]
        active_mask = cache_npz["active_mask"]

    meta = dict(payload["project_meta"])
    meta["preprocess_cache"] = {
        "enabled": True,
        "cache_hit": True,
        "path": str(cache_data_path),
    }
    return _build_project_data(
        args,
        grid,
        poi,
        mask,
        active_mask,
        meta,
        int(payload["train_count"]),
        float(payload["value_min"]),
        float(payload["value_max"]),
    )


def _save_preprocessed_cache(
    cache_data_path: Path,
    cache_meta_path: Path,
    cache_config: dict[str, object],
    source_signature: dict[str, dict[str, object]],
    grid: np.ndarray,
    poi: np.ndarray,
    mask: np.ndarray,
    active_mask: np.ndarray,
    project_meta: dict[str, object],
    train_count: int,
    value_min: float,
    value_max: float,
) -> None:
    cache_data_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache_path = cache_data_path.with_name(cache_data_path.name + ".tmp")
    with tmp_cache_path.open("wb") as f:
        np.savez_compressed(
            f,
            grid=grid,
            poi=poi,
            mask=mask.astype(np.float32, copy=False),
            active_mask=active_mask.astype(np.float32, copy=False),
        )
    _replace_file(tmp_cache_path, cache_data_path)
    write_json(
        cache_meta_path,
        {
            "cache_version": PREPROCESS_CACHE_VERSION,
            "cache_config": cache_config,
            "source_signature": source_signature,
            "project_meta": project_meta,
            "train_count": train_count,
            "value_min": value_min,
            "value_max": value_max,
        },
    )


def _time_marks(start: int, length: int, time_scale: str) -> np.ndarray:
    step_hours = TIME_SCALE_STEP_HOURS[time_scale]
    marks = []
    for offset in range(length):
        absolute_hours = (start + offset) * step_hours
        weekday = (absolute_hours // 24) % 7
        hour_slot = absolute_hours % 24
        marks.append([weekday, hour_slot])
    return np.asarray(marks, dtype=np.int64)


def _target_time_features(target_index: int, total_steps: int) -> np.ndarray:
    phase = 2.0 * np.pi * target_index / max(total_steps, 1)
    return np.asarray(
        [
            np.sin(phase),
            np.cos(phase),
            target_index / max(total_steps - 1, 1),
            1.0,
        ],
        dtype=np.float32,
    )


def load_project_data(
    args: argparse.Namespace, spatial_multiple: int = 2
) -> ProjectData:
    if args.hist_len < 1:
        raise ValueError("--hist-len must be at least 1")
    if args.horizon < 1:
        raise ValueError("--horizon must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if spatial_multiple < 1:
        raise ValueError("spatial_multiple must be at least 1")

    needed_steps = (
        None
        if args.max_samples <= 0
        else args.hist_len + args.horizon + args.max_samples - 1
    )
    data_time_scale = resolve_data_time_scale(args.time_scale)
    headache_dir = _resolve_input_dir(getattr(args, "headache_dir", None), HEADACHE_DIR)
    poi_dir = _resolve_input_dir(getattr(args, "poi_dir", None), POI_DIR)
    grid_path = headache_dir / f"{data_time_scale}-{args.space_scale}m.csv"
    mask_path = headache_dir / f"{data_time_scale}-{args.space_scale}m-mask.csv"
    poi_path = poi_dir / f"poi_grid_{args.space_scale}.csv"
    cache_dir, cache_data_path, cache_meta_path = _preprocess_cache_paths(
        args, spatial_multiple, data_time_scale
    )
    cache_config = {
        "time_scale": args.time_scale,
        "data_time_scale": data_time_scale,
        "space_scale": args.space_scale,
        "headache_dir": str(headache_dir),
        "poi_dir": str(poi_dir),
        "hist_len": args.hist_len,
        "horizon": args.horizon,
        "max_samples": args.max_samples,
        "spatial_size": args.spatial_size,
        "active_mask_scope": args.active_mask_scope,
        "spatial_multiple": spatial_multiple,
    }
    source_signature = _source_signature(grid_path, mask_path, poi_path)

    if not args.no_preprocess_cache:
        try:
            cached = _load_preprocessed_cache(
                args, cache_data_path, cache_meta_path, cache_config, source_signature
            )
        except Exception:
            cached = None
        if cached is not None:
            return cached

    grid, full_shape = _load_grid_prefix(grid_path, needed_steps)
    _, rows, cols = full_shape
    mask = _load_mask(mask_path, rows, cols)
    poi = _load_poi(args.space_scale, rows, cols, poi_dir=poi_dir)
    full_active_mask = _load_active_mask(
        grid_path, rows, cols, grid, args.active_mask_scope
    )

    crop_priority = mask * full_active_mask.astype(np.float32)
    crop_size = args.spatial_size if args.spatial_size > 0 else max(rows, cols)
    if np.any(crop_priority > 0):
        row_slice, col_slice = _best_crop(
            crop_priority, crop_size, multiple=spatial_multiple
        )
    else:
        row_slice, col_slice = _best_crop(mask, crop_size, multiple=spatial_multiple)
    grid = grid[:, row_slice, col_slice]
    mask = mask[row_slice, col_slice]
    active_mask = full_active_mask[row_slice, col_slice].astype(np.float32) * mask
    poi = poi[row_slice, col_slice, :]
    if not np.any(active_mask > 0):
        active_mask = np.any(grid != 0, axis=0).astype(np.float32) * mask
    if not np.any(active_mask > 0):
        active_mask = mask.copy()

    grid, value_min, value_max = _fit_minmax(grid, active_mask)
    poi = _normalize_poi(poi)

    samples = grid.shape[0] - args.hist_len - args.horizon + 1
    if args.max_samples > 0:
        samples = min(samples, args.max_samples)
    if samples < 2:
        raise ValueError(
            f"Need at least 2 windows for train/val, got {samples}. "
            f"Try a shorter --hist-len or a denser time scale."
        )

    train_count = max(1, int(samples * 0.67))
    if train_count >= samples:
        train_count = samples - 1

    meta = {
        "time_scale": args.time_scale,
        "data_time_scale": data_time_scale,
        "space_scale": args.space_scale,
        "full_shape": {"time": full_shape[0], "rows": rows, "cols": cols},
        "source_files": {
            "grid": str(grid_path),
            "mask": str(mask_path),
            "poi": str(poi_path),
        },
        "data_dirs": {
            "headache": str(headache_dir),
            "poi": str(poi_dir),
        },
        "crop": {
            "row_start": row_slice.start,
            "row_stop": row_slice.stop,
            "col_start": col_slice.start,
            "col_stop": col_slice.stop,
        },
        "samples": samples,
        "train_samples": train_count,
        "val_samples": samples - train_count,
        "mask_valid_ratio": float(mask.mean()),
        "active_mask_scope": args.active_mask_scope,
        "active_grid_count": int(active_mask.sum()),
        "active_valid_ratio": float(active_mask.mean()),
        "value_min": value_min,
        "value_max": value_max,
        "preprocess_cache": {
            "enabled": not args.no_preprocess_cache,
            "cache_hit": False,
            "path": str(cache_data_path) if not args.no_preprocess_cache else "",
        },
    }

    if not args.no_preprocess_cache:
        _save_preprocessed_cache(
            cache_data_path,
            cache_meta_path,
            cache_config,
            source_signature,
            grid,
            poi,
            mask,
            active_mask,
            meta,
            train_count,
            value_min,
            value_max,
        )

    return _build_project_data(
        args, grid, poi, mask, active_mask, meta, train_count, value_min, value_max
    )


def masked_mse(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)
    mask = mask.to(pred.device).view(1, 1, mask.shape[-2], mask.shape[-1])
    sq_error = (pred - target.to(pred.device)) ** 2
    weighted = sq_error * mask
    denom = mask.sum() * pred.shape[0] * pred.shape[1]
    if float(denom.detach().cpu()) <= 0:
        raise ValueError("No valid active grids for masked MSE")
    return weighted.sum() / denom


def _grid_metric_arrays(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pred.ndim == 3:
        pred = pred[:, np.newaxis, ...]
    if target.ndim == 3:
        target = target[:, np.newaxis, ...]
    if pred.shape != target.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: pred={pred.shape}, target={target.shape}"
        )
    metric_mask = mask.astype(bool)
    if metric_mask.shape != pred.shape[-2:]:
        raise ValueError(
            f"Metric mask shape {metric_mask.shape} does not match grid {pred.shape[-2:]}"
        )
    return pred, target, metric_mask


def masked_grid_metrics(
    pred: np.ndarray, target: np.ndarray, mask: np.ndarray, eps: float = 1e-8
) -> Dict[str, object]:
    pred, target, metric_mask = _grid_metric_arrays(pred, target, mask)
    valid_pred = pred[:, :, metric_mask].reshape(-1)
    valid_target = target[:, :, metric_mask].reshape(-1)
    if valid_target.size == 0:
        raise ValueError("No valid active grids for metric calculation")
    error = valid_pred - valid_target
    abs_error = np.abs(error)
    mse = float(np.mean(error**2))
    mae = float(np.mean(abs_error))
    denom = float(np.mean(np.abs(valid_target)))
    if denom < eps:
        rmae = 0.0 if mae < eps else float(mae / eps)
    else:
        rmae = float(mae / denom)
    target_total = float(np.abs(valid_target).sum())
    error_total = float(abs_error.sum())
    if target_total < eps:
        wape: float | None = 0.0 if error_total < eps else None
    else:
        wape = float(error_total / target_total)
    positive_target = valid_target > 0.0
    positive_support = int(positive_target.sum())
    if positive_support:
        positive_error = error[positive_target]
        positive_abs_target = np.abs(valid_target[positive_target])
        mape_positive: float | None = float(
            np.mean(np.abs(positive_error) / np.maximum(positive_abs_target, eps))
        )
        positive_mae: float | None = float(np.mean(np.abs(positive_error)))
        positive_rmse: float | None = float(np.sqrt(np.mean(positive_error**2)))
        relative_accuracy_positive: float | None = float(
            np.clip(1.0 - mape_positive, 0.0, 1.0)
        )
    else:
        mape_positive = None
        positive_mae = None
        positive_rmse = None
        relative_accuracy_positive = None
    smape_denominator = np.abs(valid_pred) + np.abs(valid_target)
    smape_terms = np.divide(
        2.0 * abs_error,
        smape_denominator,
        out=np.zeros_like(abs_error, dtype=np.float64),
        where=smape_denominator >= eps,
    )
    smape = float(np.mean(smape_terms))
    tolerance_20 = np.maximum(1.0, 0.2 * np.abs(valid_target))
    tolerance_accuracy_20 = float(np.mean(abs_error <= tolerance_20))
    pred_count = np.clip(np.rint(valid_pred), a_min=0.0, a_max=None).astype(np.int64)
    target_count = np.clip(np.rint(valid_target), a_min=0.0, a_max=None).astype(
        np.int64
    )
    exact_accuracy = float(np.mean(pred_count == target_count))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": mae,
        "rmae": rmae,
        "wape": wape,
        "wape_defined": bool(target_total >= eps or error_total < eps),
        "mape_positive": mape_positive,
        "smape": smape,
        "relative_accuracy_positive": relative_accuracy_positive,
        "tolerance_accuracy_20": tolerance_accuracy_20,
        "accuracy": exact_accuracy,
        "rounded_exact_accuracy": exact_accuracy,
        "positive_target_mae": positive_mae,
        "positive_target_rmse": positive_rmse,
        "positive_target_support": positive_support,
        "valid_points": int(valid_target.size),
        "active_grid_count": int(metric_mask.sum()),
    }


def event_target_labels(
    target: np.ndarray,
    *,
    target_threshold: float = 0.0,
    target_min_count: float | None = None,
) -> np.ndarray:
    if target_min_count is not None:
        return target >= target_min_count
    return target > target_threshold


def parse_event_top_k(value: str | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(value, tuple):
        values = value
    else:
        if not value.strip():
            return ()
        try:
            values = tuple(int(part.strip()) for part in value.split(","))
        except ValueError as exc:
            raise ValueError(
                "--event-top-k must contain comma-separated integers"
            ) from exc
    if any(item < 1 for item in values):
        raise ValueError("--event-top-k values must be positive integers")
    return tuple(sorted(set(values)))


def _average_precision(
    target_event: np.ndarray,
    prediction_score: np.ndarray,
) -> float | None:
    target_event = target_event.astype(bool).reshape(-1)
    prediction_score = prediction_score.reshape(-1)
    positive_support = int(target_event.sum())
    if positive_support == 0:
        return None
    order = np.argsort(-prediction_score, kind="stable")
    sorted_target = target_event[order]
    sorted_score = prediction_score[order]
    threshold_indices = np.r_[
        np.flatnonzero(np.diff(sorted_score)),
        sorted_score.size - 1,
    ]
    true_positives = np.cumsum(sorted_target, dtype=np.int64)[threshold_indices]
    precision = true_positives / (threshold_indices + 1)
    recall = true_positives / positive_support
    recall_step = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_step * precision))


def _top_k_event_metrics(
    pred: np.ndarray,
    target_event: np.ndarray,
    metric_mask: np.ndarray,
    top_k: tuple[int, ...],
) -> Dict[str, object]:
    step_pred = pred[:, :, metric_mask].reshape(-1, int(metric_mask.sum()))
    step_target = target_event[:, :, metric_mask].reshape(-1, int(metric_mask.sum()))
    positive_per_step = step_target.sum(axis=1)
    eligible = positive_per_step > 0
    metrics: Dict[str, object] = {
        "event_steps": int(step_pred.shape[0]),
        "event_positive_steps": int(eligible.sum()),
    }
    for requested_k in sorted(set(top_k)):
        if requested_k < 1:
            continue
        effective_k = min(int(requested_k), step_pred.shape[1])
        top_indices = np.argsort(-step_pred, axis=1, kind="stable")[:, :effective_k]
        hits = np.take_along_axis(step_target, top_indices, axis=1).sum(axis=1)
        metrics[f"event_effective_k_{requested_k}"] = effective_k
        metrics[f"event_precision_at_{requested_k}"] = float(
            np.mean(hits / effective_k)
        )
        metrics[f"event_false_alarms_per_step_at_{requested_k}"] = float(
            np.mean(effective_k - hits)
        )
        if np.any(eligible):
            metrics[f"event_recall_at_{requested_k}"] = float(
                np.mean(hits[eligible] / positive_per_step[eligible])
            )
            metrics[f"event_hit_rate_at_{requested_k}"] = float(
                np.mean(hits[eligible] > 0)
            )
        else:
            metrics[f"event_recall_at_{requested_k}"] = None
            metrics[f"event_hit_rate_at_{requested_k}"] = None
    return metrics


def event_grid_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    pred_threshold: float = 0.5,
    target_threshold: float = 0.0,
    target_min_count: float | None = None,
    top_k: tuple[int, ...] = (),
) -> Dict[str, object]:
    pred, target, metric_mask = _grid_metric_arrays(pred, target, mask)
    valid_pred = pred[:, :, metric_mask].reshape(-1)
    valid_target = target[:, :, metric_mask].reshape(-1)
    if valid_target.size == 0:
        raise ValueError("No valid active grids for event metric calculation")

    pred_event = valid_pred > pred_threshold
    target_event = event_target_labels(
        valid_target,
        target_threshold=target_threshold,
        target_min_count=target_min_count,
    )
    target_event_grid = event_target_labels(
        target,
        target_threshold=target_threshold,
        target_min_count=target_min_count,
    )
    tp = int(np.logical_and(pred_event, target_event).sum())
    fp = int(np.logical_and(pred_event, ~target_event).sum())
    fn = int(np.logical_and(~pred_event, target_event).sum())
    tn = int(np.logical_and(~pred_event, ~target_event).sum())

    precision = float(tp / (tp + fp)) if tp + fp > 0 else 0.0
    recall = float(tp / (tp + fn)) if tp + fn > 0 else 0.0
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if precision + recall > 0
        else 0.0
    )
    f2 = (
        float(5 * precision * recall / (4 * precision + recall))
        if 4 * precision + recall > 0
        else 0.0
    )
    iou = float(tp / (tp + fp + fn)) if tp + fp + fn > 0 else 0.0
    specificity = float(tn / (tn + fp)) if tn + fp > 0 else None
    false_positive_rate = float(fp / (tn + fp)) if tn + fp > 0 else None
    balanced_accuracy = (
        float((recall + specificity) / 2)
        if tp + fn > 0 and specificity is not None
        else None
    )
    mcc_denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = (
        float((tp * tn - fp * fn) / np.sqrt(mcc_denominator))
        if mcc_denominator > 0
        else None
    )
    pred_float = pred_event.astype(np.float32)
    target_float = target_event.astype(np.float32)
    event_mse = float(np.mean((pred_float - target_float) ** 2))
    event_mae = float(np.mean(np.abs(pred_float - target_float)))
    positive_support = int(target_event.sum())
    negative_support = int((~target_event).sum())
    predicted_positive_support = int(pred_event.sum())
    step_count = int(pred.shape[0] * pred.shape[1])
    prevalence = float(target_event.mean())

    metrics: Dict[str, object] = {
        "event_mse": event_mse,
        "event_rmse": float(np.sqrt(event_mse)),
        "event_mae": event_mae,
        "event_accuracy": float((tp + tn) / valid_target.size),
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "event_f2": f2,
        "event_iou": iou,
        "event_csi": iou,
        "event_specificity": specificity,
        "event_false_positive_rate": false_positive_rate,
        "event_fpr": false_positive_rate,
        "event_balanced_accuracy": balanced_accuracy,
        "event_mcc": mcc,
        "event_average_precision": _average_precision(target_event, valid_pred),
        "event_average_precision_no_skill": prevalence,
        "event_tp": tp,
        "event_fp": fp,
        "event_fn": fn,
        "event_tn": tn,
        "event_positive_support": positive_support,
        "event_negative_support": negative_support,
        "event_predicted_positive_support": predicted_positive_support,
        "event_f1_defined": bool(
            positive_support > 0 and predicted_positive_support > 0
        ),
        "event_valid_points": int(valid_target.size),
        "event_pred_positive_rate": float(pred_event.mean()),
        "event_true_positive_rate": prevalence,
        "event_prevalence": prevalence,
        "event_no_event_baseline_accuracy": float(1.0 - prevalence),
        "event_alerts_per_step": float(predicted_positive_support / step_count),
        "event_true_events_per_step": float(positive_support / step_count),
        "event_false_alarms_per_step": float(fp / step_count),
        "event_misses_per_step": float(fn / step_count),
        "event_pred_threshold": float(pred_threshold),
        "event_target_threshold": float(target_threshold),
        "event_target_min_count": (
            float(target_min_count) if target_min_count is not None else None
        ),
        "event_target_operator": ">=" if target_min_count is not None else ">",
    }
    metrics.update(_top_k_event_metrics(pred, target_event_grid, metric_mask, top_k))
    return metrics


def forecast_grid_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    *,
    pred_threshold: float = 0.5,
    target_threshold: float = 0.0,
    target_min_count: float | None = None,
    top_k: tuple[int, ...] | str = (),
    count_target: np.ndarray | None = None,
    metric_scale: str = "actual_count",
    target_value_source: str = "target_raw",
) -> Dict[str, object]:
    pred, target, metric_mask = _grid_metric_arrays(pred, target, mask)
    top_k = parse_event_top_k(top_k)
    count_target = target if count_target is None else count_target
    count_target = _grid_metric_arrays(pred, count_target, mask)[1]
    metrics = masked_grid_metrics(pred, count_target, metric_mask)
    metrics.update(
        event_grid_metrics(
            pred,
            target,
            metric_mask,
            pred_threshold=pred_threshold,
            target_threshold=target_threshold,
            target_min_count=target_min_count,
            top_k=top_k,
        )
    )
    metrics["metric_scale"] = metric_scale
    metrics["target_value_source"] = target_value_source
    metrics["metrics_schema_version"] = 2
    metrics["accuracy_definition"] = (
        "rounded_nonnegative_exact_count_match"
        if metric_scale == "actual_count"
        else "rounded_nonnegative_exact_binary_event_match"
    )
    metrics["wape_definition"] = "sum_absolute_error_over_sum_absolute_target"
    if metric_scale == "actual_count":
        metrics.update(
            {
                "count_mse": metrics["mse"],
                "count_rmse": metrics["rmse"],
                "count_mae": metrics["mae"],
                "count_wape": metrics["wape"],
                "count_mape_positive": metrics["mape_positive"],
                "count_smape": metrics["smape"],
                "count_relative_accuracy_positive": metrics[
                    "relative_accuracy_positive"
                ],
                "count_tolerance_accuracy_20": metrics["tolerance_accuracy_20"],
                "count_exact_accuracy": metrics["accuracy"],
                "count_positive_mae": metrics["positive_target_mae"],
                "count_positive_rmse": metrics["positive_target_rmse"],
                "count_positive_support": metrics["positive_target_support"],
            }
        )
    else:
        metrics.update(
            {
                "count_mse": None,
                "count_rmse": None,
                "count_mae": None,
                "count_wape": None,
                "count_mape_positive": None,
                "count_smape": None,
                "count_relative_accuracy_positive": None,
                "count_tolerance_accuracy_20": None,
                "count_exact_accuracy": None,
                "count_positive_mae": None,
                "count_positive_rmse": None,
                "count_positive_support": None,
                "binary_mse": metrics["mse"],
                "binary_rmse": metrics["rmse"],
                "binary_mae": metrics["mae"],
                "binary_exact_accuracy": metrics["accuracy"],
            }
        )

    per_horizon: Dict[str, Dict[str, object]] = {}
    for horizon_index in range(pred.shape[1]):
        horizon_count = masked_grid_metrics(
            pred[:, horizon_index : horizon_index + 1],
            count_target[:, horizon_index : horizon_index + 1],
            metric_mask,
        )
        horizon_event = event_grid_metrics(
            pred[:, horizon_index : horizon_index + 1],
            target[:, horizon_index : horizon_index + 1],
            metric_mask,
            pred_threshold=pred_threshold,
            target_threshold=target_threshold,
            target_min_count=target_min_count,
            top_k=top_k,
        )
        per_horizon[str(horizon_index + 1)] = {
            **horizon_count,
            **horizon_event,
        }
    metrics["per_horizon"] = per_horizon

    macro_fields = (
        "mae",
        "rmse",
        "wape",
        "mape_positive",
        "smape",
        "relative_accuracy_positive",
        "tolerance_accuracy_20",
        "positive_target_mae",
        "event_average_precision",
        "event_precision",
        "event_recall",
        "event_f1",
        "event_f2",
        "event_iou",
        "event_balanced_accuracy",
        "event_mcc",
    )
    for field in macro_fields:
        values: list[float] = []
        for horizon_metrics in per_horizon.values():
            value = horizon_metrics.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(float(value))
        metrics[f"horizon_macro_{field}"] = float(np.mean(values)) if values else None
    if metric_scale == "actual_count":
        metrics.update(
            {
                "horizon_macro_count_mae": metrics["horizon_macro_mae"],
                "horizon_macro_count_rmse": metrics["horizon_macro_rmse"],
                "horizon_macro_count_wape": metrics["horizon_macro_wape"],
                "horizon_macro_count_mape_positive": metrics[
                    "horizon_macro_mape_positive"
                ],
                "horizon_macro_count_smape": metrics["horizon_macro_smape"],
                "horizon_macro_count_relative_accuracy_positive": metrics[
                    "horizon_macro_relative_accuracy_positive"
                ],
                "horizon_macro_count_tolerance_accuracy_20": metrics[
                    "horizon_macro_tolerance_accuracy_20"
                ],
                "horizon_macro_count_positive_mae": metrics[
                    "horizon_macro_positive_target_mae"
                ],
            }
        )
    else:
        metrics.update(
            {
                "horizon_macro_binary_mae": metrics["horizon_macro_mae"],
                "horizon_macro_binary_rmse": metrics["horizon_macro_rmse"],
            }
        )
    return metrics


def confidence_interval_metrics(
    pred_quantiles: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    lower_quantile: float,
    upper_quantile: float,
) -> Dict[str, float]:
    lower = pred_quantiles[:, 0]
    median = pred_quantiles[:, 1]
    upper = pred_quantiles[:, 2]
    if target.ndim == 3:
        target = target[:, np.newaxis, ...]

    metric_mask = mask.astype(bool)
    raw_lower = lower[:, :, metric_mask].reshape(-1)
    valid_median = median[:, :, metric_mask].reshape(-1)
    raw_upper = upper[:, :, metric_mask].reshape(-1)
    valid_target = target[:, :, metric_mask].reshape(-1)
    if valid_target.size == 0:
        raise ValueError("No valid active grids for confidence metric calculation")

    crossing = raw_lower > raw_upper
    valid_lower = np.minimum(raw_lower, raw_upper)
    valid_upper = np.maximum(raw_lower, raw_upper)
    width = np.maximum(valid_upper - valid_lower, 0.0)
    covered = np.logical_and(valid_target >= valid_lower, valid_target <= valid_upper)
    below = valid_target < valid_lower
    above = valid_target > valid_upper
    confidence_level = float(upper_quantile - lower_quantile)
    alpha = max(1e-6, 1.0 - confidence_level)
    interval_score = width + (2.0 / alpha) * np.maximum(valid_lower - valid_target, 0.0)
    interval_score += (2.0 / alpha) * np.maximum(valid_target - valid_upper, 0.0)
    lower_error = valid_target - raw_lower
    median_error = valid_target - valid_median
    upper_error = valid_target - raw_upper
    lower_pinball = np.maximum(
        lower_quantile * lower_error,
        (lower_quantile - 1.0) * lower_error,
    )
    median_pinball = np.maximum(0.5 * median_error, -0.5 * median_error)
    upper_pinball = np.maximum(
        upper_quantile * upper_error,
        (upper_quantile - 1.0) * upper_error,
    )
    return {
        "confidence_level": confidence_level,
        "confidence_alpha": float(alpha),
        "lower_quantile": float(lower_quantile),
        "upper_quantile": float(upper_quantile),
        "confidence_coverage": float(covered.mean()),
        "confidence_under_rate": float(below.mean()),
        "confidence_over_rate": float(above.mean()),
        "confidence_interval_width": float(width.mean()),
        "confidence_interval_median_width": float(np.median(width)),
        "confidence_mis": float(interval_score.mean()),
        "confidence_median_mae": float(np.mean(np.abs(valid_median - valid_target))),
        "confidence_quantile_crossing_rate": float(crossing.mean()),
        "confidence_median_outside_interval_rate": float(
            np.logical_or(valid_median < valid_lower, valid_median > valid_upper).mean()
        ),
        "confidence_lower_pinball": float(lower_pinball.mean()),
        "confidence_median_pinball": float(median_pinball.mean()),
        "confidence_upper_pinball": float(upper_pinball.mean()),
        "confidence_mean_pinball": float(
            np.mean([lower_pinball.mean(), median_pinball.mean(), upper_pinball.mean()])
        ),
    }


def plain_metrics(
    pred: np.ndarray, target: np.ndarray, eps: float = 1e-8
) -> Dict[str, float]:
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    mse = float(np.mean((pred - target) ** 2))
    mae = float(np.mean(np.abs(pred - target)))
    denom = float(np.mean(np.abs(target)))
    if denom < eps:
        rmae = 0.0 if mae < eps else float(mae / eps)
    else:
        rmae = float(mae / denom)
    pred_count = np.clip(np.rint(pred), a_min=0.0, a_max=None).astype(np.int64)
    target_count = np.clip(np.rint(target), a_min=0.0, a_max=None).astype(np.int64)
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": mae,
        "rmae": rmae,
        "accuracy": float(np.mean(pred_count == target_count)),
        "valid_points": int(target.size),
    }


def to_numpy(value: object) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _slug(value: str) -> str:
    value = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", value.strip())
    value = value.strip("_").rstrip(" .")
    if not value or value in {".", ".."}:
        return "run"
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if value.split(".", 1)[0].upper() in reserved:
        value = f"_{value}"
    return value


def _resolved_child(root: Path, *parts: str) -> Path:
    root = root.resolve()
    path = root.joinpath(*parts).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Output path escapes its root: {path}") from exc
    return path


def experiment_dir(args: argparse.Namespace, baseline: str) -> Path:
    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root = output_root.resolve()
    name = args.experiment_name or (
        f"{args.time_scale}_{args.space_scale}m_"
        f"hist{args.hist_len}_horizon{args.horizon}_"
        f"samples{args.max_samples}_spatial{args.spatial_size}_seed{args.seed}"
    )
    path = _resolved_child(output_root, _slug(baseline), _slug(name))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _replace_file(source: Path, destination: Path) -> None:
    for attempt in range(8):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.25 * (attempt + 1))


def _json_default(obj: object) -> object:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(
            payload,
            f,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=_json_default,
        )
    _replace_file(tmp_path, path)


def checkpoint_path(
    args: argparse.Namespace,
    baseline: str,
    *,
    invalidate_metrics: bool = False,
) -> Path:
    out_dir = experiment_dir(args, baseline)
    if invalidate_metrics:
        (out_dir / "metrics.json").unlink(missing_ok=True)
    return out_dir / "checkpoint_last.pth"


def _optimizer_to_device(
    optimizer: torch.optim.Optimizer, device: torch.device
) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


_CHECKPOINT_RUNTIME_ARGS = {
    "checkpoint_every",
    "device",
    "epochs",
    "event_pred_threshold",
    "event_target_min_count",
    "event_target_threshold",
    "event_top_k",
    "experiment_name",
    "headache_dir",
    "no_preprocess_cache",
    "output_dir",
    "poi_dir",
    "resume",
    "skip_save_model",
    "skip_save_predictions",
    "visualizations",
}


def _checkpoint_compatibility(
    baseline: str,
    args: argparse.Namespace | Mapping[str, object],
    meta: Mapping[str, object],
) -> dict[str, object]:
    raw_args = vars(args) if isinstance(args, argparse.Namespace) else dict(args)
    effective_args = {
        key: value
        for key, value in raw_args.items()
        if key not in _CHECKPOINT_RUNTIME_ARGS
    }
    stable_meta = {
        key: value for key, value in meta.items() if key != "preprocess_cache"
    }
    source_files = stable_meta.get("source_files", {})
    source_signature: dict[str, dict[str, object]] = {}
    if isinstance(source_files, Mapping):
        paths = [Path(str(value)) for value in source_files.values()]
        if paths and all(path.is_file() for path in paths):
            source_signature = _source_signature(*paths)
    return json.loads(
        json.dumps(
            {
                "version": 1,
                "baseline": baseline,
                "args": effective_args,
                "meta": stable_meta,
                "source_signature": source_signature,
            },
            sort_keys=True,
            default=_json_default,
        )
    )


def save_checkpoint(
    path: Path,
    *,
    baseline: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_losses: list[float],
    training_time: float,
    args: argparse.Namespace,
    meta: Mapping[str, object],
) -> None:
    numpy_rng_state = cast(
        tuple[Any, Any, Any, Any, Any], np.random.get_state(legacy=True)
    )
    payload = {
        "baseline": baseline,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_losses": list(train_losses),
        "training_time": float(training_time),
        "args": vars(args),
        "meta": dict(meta),
        "compatibility": _checkpoint_compatibility(baseline, args, meta),
        "rng_state": {
            "python": random.getstate(),
            "numpy": {
                "bit_generator": numpy_rng_state[0],
                "state": torch.from_numpy(numpy_rng_state[1].copy()),
                "position": int(numpy_rng_state[2]),
                "has_gauss": int(numpy_rng_state[3]),
                "cached_gaussian": float(numpy_rng_state[4]),
            },
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    _replace_file(tmp_path, path)


def load_checkpoint(
    path: Path,
    *,
    baseline: str,
    args: argparse.Namespace,
    meta: Mapping[str, object],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, list[float], float]:
    checkpoint: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    saved_compatibility = checkpoint.get("compatibility")
    if not isinstance(saved_compatibility, dict):
        saved_compatibility = _checkpoint_compatibility(
            str(checkpoint.get("baseline", "")),
            checkpoint.get("args", {}),
            checkpoint.get("meta", {}),
        )
    current_compatibility = _checkpoint_compatibility(baseline, args, meta)
    if saved_compatibility != current_compatibility:
        raise RuntimeError(
            "Checkpoint baseline, training arguments, data, or source files do not "
            "match the current run"
        )
    checkpoint_epoch = int(checkpoint.get("epoch", 0))
    if checkpoint_epoch > args.epochs:
        raise RuntimeError(
            f"Checkpoint epoch {checkpoint_epoch} exceeds requested epochs {args.epochs}"
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    _optimizer_to_device(optimizer, device)
    rng_state = checkpoint.get("rng_state")
    if isinstance(rng_state, dict):
        if rng_state.get("python") is not None:
            random.setstate(rng_state["python"])
        numpy_state = rng_state.get("numpy")
        if isinstance(numpy_state, dict):
            state_tensor = numpy_state.get("state")
            if torch.is_tensor(state_tensor):
                np.random.set_state(
                    (
                        str(numpy_state["bit_generator"]),
                        state_tensor.cpu().numpy().astype(np.uint32, copy=False),
                        int(numpy_state["position"]),
                        int(numpy_state["has_gauss"]),
                        float(numpy_state["cached_gaussian"]),
                    )
                )
        if rng_state.get("torch") is not None:
            torch.set_rng_state(rng_state["torch"].cpu())
        cuda_states = rng_state.get("cuda")
        if cuda_states and torch.cuda.is_available():
            visible_states = list(cuda_states)[: torch.cuda.device_count()]
            torch.cuda.set_rng_state_all([state.cpu() for state in visible_states])
    return (
        checkpoint_epoch,
        [float(value) for value in checkpoint.get("train_losses", [])],
        float(checkpoint.get("training_time", 0.0)),
    )


def save_run_outputs(
    args: argparse.Namespace,
    baseline: str,
    model: torch.nn.Module,
    data: ProjectData,
    arrays: Mapping[str, object],
    metrics: Mapping[str, object],
) -> Path:
    out_dir = experiment_dir(args, baseline)
    if isinstance(metrics, dict):
        metrics.setdefault("metrics_schema_version", 2)
        metrics.setdefault("metric_scale", "actual_count")
        metrics.setdefault("target_value_source", "target_raw")
    predictions_path = out_dir / "predictions.npz"
    model_path = out_dir / "model.pth"
    metrics_path = out_dir / "metrics.json"
    metrics_path.unlink(missing_ok=True)

    saved_predictions = not args.skip_save_predictions
    if saved_predictions:
        np_arrays = {key: to_numpy(value) for key, value in arrays.items()}
        np_arrays["mask"] = to_numpy(data.mask)
        np_arrays["active_mask"] = to_numpy(data.active_mask)
        tmp_predictions_path = predictions_path.with_name(
            predictions_path.name + ".tmp"
        )
        with tmp_predictions_path.open("wb") as f:
            np.savez_compressed(f, **np_arrays)
        _replace_file(tmp_predictions_path, predictions_path)

    saved_model = not args.skip_save_model
    if saved_model:
        tmp_model_path = model_path.with_name(model_path.name + ".tmp")
        torch.save(
            {
                "baseline": baseline,
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "meta": data.meta,
                "metrics": dict(metrics),
            },
            tmp_model_path,
        )
        _replace_file(tmp_model_path, model_path)

    payload = {
        "baseline": baseline,
        "args": vars(args),
        "metrics": dict(metrics),
        "meta": data.meta,
        "files": {
            "predictions": str(predictions_path) if saved_predictions else "",
            "model": str(model_path) if saved_model else "",
            "metrics": str(metrics_path),
        },
    }
    write_json(
        out_dir / "meta.json",
        {"baseline": baseline, "args": vars(args), "meta": data.meta},
    )
    write_json(metrics_path, payload)
    return out_dir


def result_json(payload: Dict[str, object]) -> None:
    print(
        "RESULT_JSON: "
        + json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            default=_json_default,
        )
    )

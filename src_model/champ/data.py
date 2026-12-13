"""Multi-source data wrapper for the local CHAMP reproduction.

This module deliberately builds on
:func:`src_model.common.baseline_common.load_project_data`.
The clinical crop, train/validation split, active mask, normalization, and POI
features therefore remain identical to the baseline runners.  Weather is a
regional daily mean broadcast over the selected crop; it is not IDW
interpolation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from src_model.common.baseline_common import (
    ProjectData,
    SlidingWindowDataset,
    load_project_data,
)

ROOT = Path(__file__).resolve().parents[2]
CHONGQING_WEATHER_DIR = ROOT / "data" / "chongqing" / "weather" / "chongqing"
SICHUAN_WEATHER_FILE = (
    ROOT / "data" / "sichuan" / "weather_fast" / "sichuan_aggregated_daily_aligned.csv"
)

WEATHER_FEATURE_NAMES = (
    "temperature_max",
    "temperature_min",
    "temperature_avg",
    "temperature_range",
    "rain",
    "wind",
)
WEATHER_ALIGNMENT = "regional_mean_broadcast_not_idw"
IMPLEMENTATION_ORIGIN = "independent_from_paper"

_DEFAULT_START_DATES = {
    "chongqing": "2014-10-27",
    "sichuan": "2024-11-04",
}
_TIME_PERIOD_FREQUENCIES = {
    "month": "M",
    "quarter": "Q",
    "year": "Y",
}
_NUMBER_PATTERN = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)")
_RAIN_PATTERN = re.compile(
    r"雨|雪|雷|rain|shower|storm|drizzle|snow|sleet",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedWeather:
    """Daily features parsed from one weather file."""

    values: pd.DataFrame
    observed: pd.DataFrame


@dataclass
class ChampProjectData:
    """Project data with dictionary-based three-source batches."""

    train_loader: DataLoader
    val_loader: DataLoader
    mask: torch.Tensor
    active_mask: torch.Tensor
    meta: dict[str, object]
    clinical_channels: int
    poi_channels: int
    weather_channels: int
    in_channels: int
    height: int
    width: int
    hist_len: int
    horizon: int
    value_min: float
    value_max: float
    base_data: ProjectData


class ChampMultiSourceDataset(Dataset):
    """Wrap one baseline split without changing its indices or tensors."""

    def __init__(
        self,
        base_dataset: SlidingWindowDataset,
        weather: np.ndarray,
        weather_observed: np.ndarray,
        *,
        value_min: float,
        value_max: float,
        event_target_threshold: float = 0.0,
        event_target_min_count: float | None = None,
    ) -> None:
        if weather.ndim != 2 or weather.shape[1] != len(WEATHER_FEATURE_NAMES):
            raise ValueError(
                "weather must have shape [time, 6], " f"got {tuple(weather.shape)}"
            )
        if weather_observed.shape != weather.shape:
            raise ValueError(
                "weather_observed must match weather shape, "
                f"got {tuple(weather_observed.shape)} vs {tuple(weather.shape)}"
            )
        if int(base_dataset.grid.shape[0]) != int(weather.shape[0]):
            raise ValueError(
                "Weather and clinical time lengths differ: "
                f"{weather.shape[0]} vs {base_dataset.grid.shape[0]}"
            )

        self.base_dataset = base_dataset
        self.weather = torch.from_numpy(weather.astype(np.float32, copy=False))
        self.weather_observed = torch.from_numpy(
            weather_observed.astype(bool, copy=False)
        )
        self.value_min = float(value_min)
        self.value_max = float(value_max)
        self.event_target_threshold = float(event_target_threshold)
        self.event_target_min_count = (
            None if event_target_min_count is None else float(event_target_min_count)
        )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        base_item = self.base_dataset[index]
        inputs = base_item[0]
        target_norm = base_item[1]
        if inputs.ndim != 4 or inputs.shape[-1] < 1:
            raise ValueError(
                "Baseline inputs must have shape [history, height, width, channels]"
            )

        window_start = int(self.base_dataset.start) + int(index)
        hist_len = int(self.base_dataset.hist_len)
        weather_history = self.weather[window_start : window_start + hist_len]
        observed_history = self.weather_observed[window_start : window_start + hist_len]
        height, width = int(inputs.shape[1]), int(inputs.shape[2])
        weather_grid = weather_history[:, None, None, :].expand(-1, height, width, -1)
        observed_grid = observed_history[:, None, None, :].expand(-1, height, width, -1)

        value_range = self.value_max - self.value_min
        target_raw = target_norm.to(torch.float32) * value_range + self.value_min
        if self.event_target_min_count is not None:
            target_event = target_raw >= self.event_target_min_count
        else:
            target_event = target_raw > self.event_target_threshold

        return {
            "clinical": inputs[..., :1],
            "poi": inputs[..., 1:],
            "weather": weather_grid,
            "weather_observed_mask": observed_grid,
            "target_norm": target_norm,
            "target_raw": target_raw,
            "target_event": target_event.to(torch.float32),
            "sample_index": torch.tensor(window_start, dtype=torch.long),
        }


def add_champ_data_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add optional data arguments used by :func:`load_champ_project_data`."""

    parser.add_argument(
        "--weather-dir",
        default=None,
        help=(
            "Weather CSV file or directory. Defaults to the Chongqing regional "
            "weather directory, or Sichuan's aligned regional-mean CSV."
        ),
    )
    parser.add_argument(
        "--dataset",
        default=None,
        choices=["chongqing", "sichuan"],
        help="Dataset identity; otherwise inferred from --headache-dir.",
    )
    parser.add_argument(
        "--data-start-date",
        default=None,
        help="Date represented by clinical time index zero (YYYY-MM-DD).",
    )
    return parser


def _normalized_column_name(value: object) -> str:
    return re.sub(r"[\s_\-:/]+", "", str(value).strip().lower())


def _find_column(
    frame: pd.DataFrame,
    aliases: Sequence[str],
    *,
    required: bool = False,
) -> object | None:
    by_name = {_normalized_column_name(column): column for column in frame.columns}
    for alias in aliases:
        match = by_name.get(_normalized_column_name(alias))
        if match is not None:
            return match
    if required:
        raise ValueError(
            f"Missing required column; expected one of {list(aliases)!r}, "
            f"got {list(frame.columns)!r}"
        )
    return None


def _read_weather_csv(path: Path) -> pd.DataFrame:
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Could not read weather file: {path}")


def _extract_number(series: pd.Series) -> pd.Series:
    extracted = series.astype("string").str.extract(
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))", expand=False
    )
    return pd.to_numeric(extracted, errors="coerce")


def _wind_value(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    numbers = [float(item) for item in _NUMBER_PATTERN.findall(str(value))]
    if not numbers:
        return float("nan")
    return float(np.mean(numbers))


def _rain_values(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    text = series.astype("string")
    observed = text.notna() & text.str.strip().ne("")
    numeric = _extract_number(series)
    rain = pd.Series(
        np.where(
            numeric.notna(),
            (numeric > 0).astype(np.float32),
            text.fillna("").str.contains(_RAIN_PATTERN).astype(np.float32),
        ),
        index=series.index,
        dtype=np.float32,
    )
    rain.loc[~observed] = np.nan
    return rain, observed


def read_weather_daily(path: str | Path) -> ParsedWeather:
    """Parse one local weather CSV into the six canonical daily features."""

    weather_path = Path(path)
    frame = _read_weather_csv(weather_path)
    date_column = _find_column(
        frame,
        ("日期", "date", "datetime", "time"),
        required=True,
    )
    assert date_column is not None
    date_text = (
        frame[date_column]
        .astype("string")
        .str.replace("年", "-", regex=False)
        .str.replace("月", "-", regex=False)
        .str.replace("日", "", regex=False)
    )
    dates = pd.to_datetime(date_text, errors="coerce").dt.normalize()

    high_column = _find_column(
        frame,
        ("最高温度", "最高温", "temperature_max", "max_temp", "temp_max"),
    )
    low_column = _find_column(
        frame,
        ("最低温度", "最低温", "temperature_min", "min_temp", "temp_min"),
    )
    high = (
        _extract_number(frame[high_column])
        if high_column is not None
        else pd.Series(np.nan, index=frame.index)
    )
    low = (
        _extract_number(frame[low_column])
        if low_column is not None
        else pd.Series(np.nan, index=frame.index)
    )
    both_temperatures = high.notna() & low.notna()
    average = (high + low) / 2.0
    temperature_range = high - low
    average.loc[~both_temperatures] = np.nan
    temperature_range.loc[~both_temperatures] = np.nan

    rain_column = _find_column(
        frame,
        ("rain", "rainfall", "precipitation", "降水", "降雨"),
    )
    if rain_column is None:
        rain_column = _find_column(
            frame,
            ("天气状况", "天气", "weather", "condition"),
        )
    if rain_column is None:
        rain = pd.Series(np.nan, index=frame.index)
        rain_observed = pd.Series(False, index=frame.index)
    else:
        rain, rain_observed = _rain_values(frame[rain_column])

    wind_column = _find_column(
        frame,
        ("风向风力", "风力", "wind", "wind_force", "wind_speed"),
    )
    if wind_column is None:
        wind = pd.Series(np.nan, index=frame.index)
    else:
        wind = frame[wind_column].map(_wind_value)

    values = pd.DataFrame(
        {
            "temperature_max": high,
            "temperature_min": low,
            "temperature_avg": average,
            "temperature_range": temperature_range,
            "rain": rain,
            "wind": wind,
        },
        dtype=np.float64,
    )
    observed = pd.DataFrame(
        {
            "temperature_max": high.notna(),
            "temperature_min": low.notna(),
            "temperature_avg": both_temperatures,
            "temperature_range": both_temperatures,
            "rain": rain_observed,
            "wind": wind.notna(),
        },
        dtype=bool,
    )
    values.index = pd.DatetimeIndex(dates)
    observed.index = pd.DatetimeIndex(dates)

    valid_date = values.index.notna()
    values = values.loc[valid_date]
    observed = observed.loc[valid_date]
    if values.empty:
        empty_values = pd.DataFrame(columns=WEATHER_FEATURE_NAMES, dtype=np.float64)
        empty_observed = pd.DataFrame(columns=WEATHER_FEATURE_NAMES, dtype=bool)
        return ParsedWeather(empty_values, empty_observed)

    # Some source files contain duplicate dates.  Collapse within a region
    # before taking the cross-region mean so duplicated rows do not add weight.
    values = values.groupby(level=0, sort=True).mean()
    observed = observed.groupby(level=0, sort=True).max().astype(bool)
    return ParsedWeather(
        values.loc[:, WEATHER_FEATURE_NAMES],
        observed.loc[:, WEATHER_FEATURE_NAMES],
    )


def _regional_daily_mean(paths: Sequence[Path]) -> ParsedWeather:
    parsed = [read_weather_daily(path) for path in paths]
    parsed = [item for item in parsed if not item.values.empty]
    if not parsed:
        return ParsedWeather(
            pd.DataFrame(columns=WEATHER_FEATURE_NAMES, dtype=np.float64),
            pd.DataFrame(columns=WEATHER_FEATURE_NAMES, dtype=bool),
        )

    values = pd.concat([item.values for item in parsed], axis=0)
    observed = pd.concat([item.observed for item in parsed], axis=0)
    return ParsedWeather(
        values.groupby(level=0, sort=True).mean(),
        observed.groupby(level=0, sort=True).max().astype(bool),
    )


def _aggregate_weather(
    daily: ParsedWeather,
    *,
    time_scale: str,
    start_date: str | pd.Timestamp,
    period_count: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if period_count < 1:
        raise ValueError("period_count must be positive")
    start = pd.Timestamp(start_date).normalize()
    values = daily.values.copy()
    observed = daily.observed.copy()
    values.index = pd.DatetimeIndex(values.index).normalize()
    observed.index = pd.DatetimeIndex(observed.index).normalize()

    if time_scale == "day":
        expected = pd.date_range(start, periods=period_count, freq="D")
        aligned_values = values.reindex(expected)
        aligned_observed = observed.reindex(expected, fill_value=False)
        labels = [str(item.date()) for item in expected]
    elif time_scale == "week":
        day_offsets = (values.index - start).days.to_numpy()
        step_indices = np.floor_divide(day_offsets, 7)
        valid = np.logical_and(step_indices >= 0, step_indices < period_count)
        expected_steps = pd.Index(range(period_count), name="step")
        aligned_values = (
            values.loc[valid]
            .groupby(step_indices[valid], sort=True)
            .mean()
            .reindex(expected_steps)
        )
        aligned_observed = (
            observed.loc[valid]
            .groupby(step_indices[valid], sort=True)
            .max()
            .reindex(expected_steps, fill_value=False)
            .astype(bool)
        )
        labels = [
            f"{(start + pd.Timedelta(days=7 * step)).date()}"
            for step in range(period_count)
        ]
    elif time_scale in _TIME_PERIOD_FREQUENCIES:
        frequency = _TIME_PERIOD_FREQUENCIES[time_scale]
        expected_periods = pd.period_range(
            pd.Period(start, freq=frequency),
            periods=period_count,
            freq=frequency,
        )
        period_keys = values.index.to_period(frequency)
        aligned_values = (
            values.groupby(period_keys, sort=True).mean().reindex(expected_periods)
        )
        aligned_observed = (
            observed.groupby(period_keys, sort=True)
            .max()
            .reindex(expected_periods, fill_value=False)
            .astype(bool)
        )
        labels = [str(item) for item in expected_periods]
    else:
        raise ValueError(f"Unsupported time scale: {time_scale!r}")

    aligned_values = aligned_values.loc[:, WEATHER_FEATURE_NAMES]
    aligned_observed = aligned_observed.loc[:, WEATHER_FEATURE_NAMES]
    value_array = aligned_values.to_numpy(dtype=np.float64)
    observed_array = aligned_observed.to_numpy(dtype=bool)
    observed_array &= np.isfinite(value_array)
    return value_array, observed_array, labels


def _training_weather_steps(
    dataset: SlidingWindowDataset,
    total_steps: int,
) -> np.ndarray:
    selected = np.zeros(total_steps, dtype=bool)
    first = int(dataset.start)
    # The last training window begins at start + count - 1 and consumes
    # hist_len time steps.  Targets are intentionally excluded from fitting.
    stop = first + int(dataset.count) + int(dataset.hist_len) - 1
    selected[max(0, first) : min(total_steps, stop)] = True
    return selected


def _normalize_weather(
    values: np.ndarray,
    observed: np.ndarray,
    train_steps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    if values.shape != observed.shape:
        raise ValueError("Weather values and observed mask must have equal shape")
    if train_steps.shape != (values.shape[0],):
        raise ValueError("train_steps must have one entry per weather time step")

    means = np.zeros(values.shape[1], dtype=np.float64)
    standard_deviations = np.ones(values.shape[1], dtype=np.float64)
    support: list[int] = []
    for feature_index in range(values.shape[1]):
        valid = (
            train_steps
            & observed[:, feature_index]
            & np.isfinite(values[:, feature_index])
        )
        feature_values = values[valid, feature_index]
        support.append(int(feature_values.size))
        if feature_values.size == 0:
            continue
        means[feature_index] = float(feature_values.mean())
        feature_std = float(feature_values.std(ddof=0))
        if np.isfinite(feature_std) and feature_std >= 1e-8:
            standard_deviations[feature_index] = feature_std

    normalized = (values - means[None, :]) / standard_deviations[None, :]
    normalized[~np.isfinite(normalized)] = 0.0
    normalized[~observed] = 0.0
    return (
        normalized.astype(np.float32),
        means.astype(np.float32),
        standard_deviations.astype(np.float32),
        support,
    )


def _dataset_name(args: argparse.Namespace, base_meta: Mapping[str, object]) -> str:
    explicit = str(getattr(args, "dataset", "") or "").strip().lower()
    aliases = {
        "cq": "chongqing",
        "chongqing": "chongqing",
        "重庆": "chongqing",
        "sc": "sichuan",
        "sichuan": "sichuan",
        "四川": "sichuan",
    }
    if explicit:
        if explicit not in aliases:
            raise ValueError(f"Unknown dataset: {explicit!r}")
        return aliases[explicit]

    data_dirs_value = base_meta.get("data_dirs", {})
    data_dirs = data_dirs_value if isinstance(data_dirs_value, Mapping) else {}
    candidates = [
        str(getattr(args, "headache_dir", "") or ""),
        str(data_dirs.get("headache", "")),
    ]
    combined = " ".join(candidates).lower()
    if "sichuan" in combined or "四川" in combined:
        return "sichuan"
    return "chongqing"


def _resolved_path(value: object) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _weather_files(args: argparse.Namespace, dataset_name: str) -> list[Path]:
    override = getattr(args, "weather_dir", None) or getattr(args, "weather_path", None)
    if override:
        source = _resolved_path(override)
    elif dataset_name == "sichuan":
        source = SICHUAN_WEATHER_FILE.resolve()
    else:
        source = CHONGQING_WEATHER_DIR.resolve()

    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Missing weather source: {source}")

    if dataset_name == "sichuan":
        aligned = source / "sichuan_aggregated_daily_aligned.csv"
        if aligned.is_file():
            return [aligned.resolve()]
    paths = [
        path.resolve()
        for path in source.rglob("*.csv")
        if "mapping" not in path.name.lower() and "_grid_" not in path.name.lower()
    ]
    if not paths:
        raise FileNotFoundError(f"No weather CSV files under {source}")
    return sorted(paths, key=lambda item: str(item))


@lru_cache(maxsize=256)
def _cached_sha256(path_text: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns
    digest = hashlib.sha256()
    with Path(path_text).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_file_metadata(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": _cached_sha256(
            str(resolved),
            int(stat.st_size),
            int(stat.st_mtime_ns),
        ),
    }


def _source_metadata(
    base_meta: Mapping[str, object],
    weather_paths: Sequence[Path],
) -> dict[str, object]:
    result: dict[str, object] = {}
    source_files = base_meta.get("source_files", {})
    if isinstance(source_files, Mapping):
        for role, value in source_files.items():
            path = Path(str(value))
            if path.is_file():
                result[str(role)] = _source_file_metadata(path)
    result["weather"] = [_source_file_metadata(path) for path in weather_paths]
    return result


def _source_checksums(source_metadata: Mapping[str, object]) -> dict[str, object]:
    checksums: dict[str, object] = {}
    for role, value in source_metadata.items():
        if isinstance(value, Mapping):
            checksums[role] = value.get("sha256")
        elif isinstance(value, list):
            checksums[role] = {
                str(item.get("path")): item.get("sha256")
                for item in value
                if isinstance(item, Mapping)
            }
    return checksums


def _sliding_dataset(loader: DataLoader, split: str) -> SlidingWindowDataset:
    dataset = loader.dataset
    if not isinstance(dataset, SlidingWindowDataset):
        raise TypeError(
            f"Expected SlidingWindowDataset for {split}, got "
            f"{type(dataset).__name__}"
        )
    return dataset


def _wrapped_loader(
    original: DataLoader,
    dataset: ChampMultiSourceDataset,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=original.batch_size or 1,
        shuffle=isinstance(original.sampler, RandomSampler),
        drop_last=original.drop_last,
        num_workers=original.num_workers,
        pin_memory=original.pin_memory,
    )


def load_champ_project_data(
    args: argparse.Namespace,
    spatial_multiple: int = 2,
) -> ChampProjectData:
    """Load baseline-comparable data and add three-source dictionary batches."""

    base = load_project_data(args, spatial_multiple=spatial_multiple)
    train_base = _sliding_dataset(base.train_loader, "train")
    val_base = _sliding_dataset(base.val_loader, "validation")
    total_steps = int(train_base.grid.shape[0])
    if int(val_base.grid.shape[0]) != total_steps:
        raise ValueError("Train and validation datasets do not share a time axis")

    dataset_name = _dataset_name(args, base.meta)
    start_date = str(
        getattr(args, "data_start_date", None)
        or getattr(args, "clinical_start_date", None)
        or _DEFAULT_START_DATES[dataset_name]
    )
    weather_paths = _weather_files(args, dataset_name)
    daily_weather = _regional_daily_mean(weather_paths)
    weather_coverage = {
        "first_date": (
            str(daily_weather.values.index.min().date())
            if not daily_weather.values.empty
            else None
        ),
        "last_date": (
            str(daily_weather.values.index.max().date())
            if not daily_weather.values.empty
            else None
        ),
        "daily_steps": int(len(daily_weather.values)),
    }
    weather_values, weather_observed, period_labels = _aggregate_weather(
        daily_weather,
        time_scale=str(args.time_scale),
        start_date=start_date,
        period_count=total_steps,
    )
    training_steps = _training_weather_steps(train_base, total_steps)
    weather_normalized, weather_mean, weather_std, weather_support = _normalize_weather(
        weather_values,
        weather_observed,
        training_steps,
    )

    target_threshold = float(getattr(args, "event_target_threshold", 0.0))
    target_min_count_value = getattr(args, "event_target_min_count", None)
    target_min_count = (
        None if target_min_count_value is None else float(target_min_count_value)
    )
    train_dataset = ChampMultiSourceDataset(
        train_base,
        weather_normalized,
        weather_observed,
        value_min=base.value_min,
        value_max=base.value_max,
        event_target_threshold=target_threshold,
        event_target_min_count=target_min_count,
    )
    val_dataset = ChampMultiSourceDataset(
        val_base,
        weather_normalized,
        weather_observed,
        value_min=base.value_min,
        value_max=base.value_max,
        event_target_threshold=target_threshold,
        event_target_min_count=target_min_count,
    )

    source_metadata = _source_metadata(base.meta, weather_paths)
    meta = copy.deepcopy(base.meta)
    meta.update(
        {
            "dataset": dataset_name,
            "implementation_origin": IMPLEMENTATION_ORIGIN,
            "weather_alignment": WEATHER_ALIGNMENT,
            "weather_feature_names": list(WEATHER_FEATURE_NAMES),
            "weather_feature_semantics": {
                "temperature_max": "parsed daily maximum temperature",
                "temperature_min": "parsed daily minimum temperature",
                "temperature_avg": "mean of parsed daily maximum and minimum",
                "temperature_range": "daily maximum minus minimum",
                "rain": (
                    "binary occurrence inferred from condition text when no "
                    "numeric precipitation amount is available"
                ),
                "wind": "mean numeric wind-force level parsed from text",
            },
            "weather_source_files": [str(path) for path in weather_paths],
            "weather_start_date": start_date,
            "weather_source_coverage": weather_coverage,
            "weather_period_labels": period_labels,
            "weather_temporal_aggregation": "mean_of_daily_regional_means",
            "weather_observed_points": weather_observed.sum(axis=0)
            .astype(int)
            .tolist(),
            "weather_normalization": {
                "fit_scope": "training_history_steps_only",
                "training_step_indices": np.flatnonzero(training_steps)
                .astype(int)
                .tolist(),
                "mean": weather_mean.astype(float).tolist(),
                "std": weather_std.astype(float).tolist(),
                "support": weather_support,
            },
            "source_metadata": source_metadata,
            "source_checksums": _source_checksums(source_metadata),
        }
    )

    poi_channels = max(0, int(base.in_channels) - 1)
    return ChampProjectData(
        train_loader=_wrapped_loader(base.train_loader, train_dataset),
        val_loader=_wrapped_loader(base.val_loader, val_dataset),
        mask=base.mask,
        active_mask=base.active_mask,
        meta=meta,
        clinical_channels=1,
        poi_channels=poi_channels,
        weather_channels=len(WEATHER_FEATURE_NAMES),
        in_channels=1 + poi_channels + len(WEATHER_FEATURE_NAMES),
        height=base.height,
        width=base.width,
        hist_len=base.hist_len,
        horizon=base.horizon,
        value_min=base.value_min,
        value_max=base.value_max,
        base_data=base,
    )


def load_champ_data(
    args: argparse.Namespace,
    spatial_multiple: int = 2,
) -> ChampProjectData:
    """Short alias retained for model runners."""

    return load_champ_project_data(args, spatial_multiple=spatial_multiple)


__all__ = [
    "ChampMultiSourceDataset",
    "ChampProjectData",
    "IMPLEMENTATION_ORIGIN",
    "ParsedWeather",
    "WEATHER_ALIGNMENT",
    "WEATHER_FEATURE_NAMES",
    "add_champ_data_args",
    "load_champ_data",
    "load_champ_project_data",
    "read_weather_daily",
]

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _array(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()  # type: ignore[union-attr]
    return np.asarray(value)


def _event_panel_map(name: str, value: object) -> np.ndarray:
    """Select one complete spatial map from a saved diagnostic tensor."""
    array = _array(value)
    if name == "event_mask" and array.ndim == 5:
        return array[0, -1, ..., 0]
    while array.ndim > 2:
        array = array[0]
    return array


def _finish_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _shared_limits(
    values: Sequence[np.ndarray],
    *,
    include_zero: bool = False,
    symmetric: bool = False,
) -> tuple[float, float]:
    finite = [
        value[np.isfinite(value)].reshape(-1)
        for value in values
        if np.isfinite(value).any()
    ]
    if not finite:
        return 0.0, 1.0
    merged = np.concatenate(finite)
    if symmetric:
        limit = max(float(np.max(np.abs(merged))), 1e-12)
        return -limit, limit
    lower = float(merged.min())
    upper = float(merged.max())
    if include_zero:
        lower = min(lower, 0.0)
        upper = max(upper, 0.0)
    if abs(upper - lower) < 1e-12:
        upper = lower + 1.0
    return lower, upper


def save_loss_history(
    output_dir: Path,
    rows: Sequence[Mapping[str, float]],
) -> dict[str, str]:
    """Persist scalar loss components and a compact training curve."""
    if not rows:
        return {}
    frame = pd.DataFrame(rows)
    csv_path = output_dir / "loss_components.csv"
    png_path = output_dir / "loss_components.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = frame["epoch"] if "epoch" in frame else np.arange(1, len(frame) + 1)
    for column in frame:
        if column == "epoch":
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().any():
            ax.plot(x, values, marker="o", markersize=3, label=column)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("CHAMP training objectives")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    _finish_figure(fig, png_path)
    return {
        "loss_components_csv": str(csv_path),
        "loss_components_png": str(png_path),
    }


def save_source_attention(
    output_dir: Path,
    attention: object,
    source_names: Sequence[str] = ("clinical", "weather", "poi"),
) -> dict[str, str]:
    """Save source weights. Expected shape is [sample, history, source]."""
    values = _array(attention).astype(np.float64, copy=False)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[-1] != len(source_names):
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "source_attention.csv"
    png_path = output_dir / "source_attention.png"
    records = []
    for sample in range(values.shape[0]):
        for step in range(values.shape[1]):
            record: dict[str, float | int] = {
                "sample": sample,
                "history_step": step,
            }
            record.update(
                {
                    name: float(values[sample, step, index])
                    for index, name in enumerate(source_names)
                }
            )
            records.append(record)
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8-sig")

    mean_values = values.mean(axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for index, name in enumerate(source_names):
        ax.plot(
            np.arange(mean_values.shape[0]),
            mean_values[:, index],
            marker="o",
            label=name,
        )
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("History step")
    ax.set_ylabel("Mean attention")
    ax.set_title("Cross-source adaptive fusion")
    ax.grid(alpha=0.25)
    ax.legend()
    _finish_figure(fig, png_path)
    return {
        "source_attention_csv": str(csv_path),
        "source_attention_png": str(png_path),
    }


def save_drm_weights(
    output_dir: Path,
    weights: object | None,
    expert_names: Sequence[str],
    delta_weight: float,
) -> dict[str, str]:
    """Save the DRM selector trajectory and its adjacent-step variation."""
    if weights is None:
        return {}
    values = _array(weights).astype(np.float64, copy=False)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[-1] != len(expert_names):
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "drm_weights.csv"
    png_path = output_dir / "drm_weights.png"
    records = []
    for sample in range(values.shape[0]):
        previous: np.ndarray | None = None
        for step in range(values.shape[1]):
            current = values[sample, step]
            change = (
                0.0 if previous is None else float(np.linalg.norm(current - previous))
            )
            record: dict[str, float | int] = {
                "sample": sample,
                "history_step": step,
                "adjacent_l2_change": change,
                "delta_weight": float(delta_weight),
            }
            record.update(
                {name: float(current[index]) for index, name in enumerate(expert_names)}
            )
            records.append(record)
            previous = current
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8-sig")

    mean_values = values.mean(axis=0)
    fig, (weight_ax, change_ax) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for index, name in enumerate(expert_names):
        weight_ax.plot(mean_values[:, index], label=name)
    weight_ax.set_ylabel("Mean weight")
    weight_ax.set_title("DRM dynamic expert weights")
    weight_ax.grid(alpha=0.25)
    weight_ax.legend(ncol=5, fontsize=7)
    if mean_values.shape[0] > 1:
        changes = np.linalg.norm(np.diff(mean_values, axis=0), axis=-1)
        change_ax.plot(
            np.arange(1, mean_values.shape[0]),
            changes,
            marker="o",
            label="observed",
        )
    change_ax.axhline(
        float(delta_weight),
        color="tab:red",
        linestyle="--",
        label="delta threshold",
    )
    change_ax.set_xlabel("History step")
    change_ax.set_ylabel("Adjacent L2")
    change_ax.grid(alpha=0.25)
    change_ax.legend()
    _finish_figure(fig, png_path)
    return {"drm_weights_csv": str(csv_path), "drm_weights_png": str(png_path)}


def save_event_maps(
    output_dir: Path,
    *,
    history: object,
    event_mask: object,
    event_probability: object,
    count_intensity: object,
    prediction: object,
    target: object,
) -> dict[str, str]:
    """Save numeric sidecars and a diagnostic panel for sample zero."""
    arrays = {
        "history": _array(history),
        "event_mask": _array(event_mask),
        "event_probability": _array(event_probability),
        "count_intensity": _array(count_intensity),
        "prediction": _array(prediction),
        "target": _array(target),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "event_maps.npz"
    png_path = output_dir / "event_maps.png"
    np.savez_compressed(npz_path, **arrays)

    history_array = arrays["history"]
    if history_array.ndim >= 5:
        history_map = history_array[0, -1, ..., 0]
    elif history_array.ndim == 4:
        history_map = history_array[0, -1]
    else:
        history_map = np.squeeze(history_array)

    def first_map(name: str) -> np.ndarray:
        return _event_panel_map(name, arrays[name])

    event_mask_map = first_map("event_mask")
    probability_map = first_map("event_probability")
    intensity_map = first_map("count_intensity")
    prediction_map = first_map("prediction")
    target_map = first_map("target")
    count_limits = _shared_limits(
        [intensity_map, prediction_map, target_map],
        include_zero=True,
    )
    maps = [
        ("Last clinical history", history_map, (0.0, 1.0)),
        ("Event-aware mask", event_mask_map, (0.0, 1.0)),
        ("Event probability", probability_map, (0.0, 1.0)),
        ("Ungated count intensity", intensity_map, count_limits),
        ("Gated prediction", prediction_map, count_limits),
        ("Ground truth", target_map, count_limits),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (title, values, limits) in zip(axes.flat, maps):
        image = ax.imshow(
            values,
            cmap="viridis",
            vmin=limits[0],
            vmax=limits[1],
        )
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _finish_figure(fig, png_path)
    return {"event_maps_npz": str(npz_path), "event_maps_png": str(png_path)}


def save_consistency_maps(
    output_dir: Path,
    *,
    coarse_prediction: object,
    aggregated_fine_prediction: object,
    coarse_target: object,
) -> dict[str, str]:
    """Save coarse/fine reconciliation arrays and their exact residual map."""
    coarse = _array(coarse_prediction)
    aggregate = _array(aggregated_fine_prediction)
    target = _array(coarse_target)
    residual = coarse - aggregate
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "consistency.npz"
    png_path = output_dir / "consistency.png"
    np.savez_compressed(
        npz_path,
        coarse_prediction=coarse,
        aggregated_fine_prediction=aggregate,
        coarse_target=target,
        difference=residual,
    )

    def first_map(values: np.ndarray) -> np.ndarray:
        while values.ndim > 2:
            values = values[0]
        return values

    coarse_map = first_map(coarse)
    aggregate_map = first_map(aggregate)
    target_map = first_map(target)
    residual_map = first_map(residual)
    panels = [
        ("Coarse prediction", coarse_map),
        ("Sum of fine prediction", aggregate_map),
        ("Coarse target", target_map),
        ("Consistency difference", residual_map),
    ]
    count_min, count_max = _shared_limits(
        [coarse_map, aggregate_map, target_map],
        include_zero=True,
    )
    residual_min, residual_max = _shared_limits(
        [residual_map],
        symmetric=True,
    )

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for index, (ax, (title, values)) in enumerate(zip(axes, panels)):
        if index == len(panels) - 1:
            image = ax.imshow(
                values,
                cmap="coolwarm",
                vmin=residual_min,
                vmax=residual_max,
            )
        else:
            image = ax.imshow(
                values,
                cmap="viridis",
                vmin=count_min,
                vmax=count_max,
            )
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _finish_figure(fig, png_path)
    return {"consistency_npz": str(npz_path), "consistency_png": str(png_path)}

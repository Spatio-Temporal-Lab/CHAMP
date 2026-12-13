from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
CHAMP_RUNNER = Path(__file__).resolve().with_name("run_champ.py")
ABLATIONS = (
    "full",
    "no_weather",
    "no_poi",
    "no_external",
    "no_fusion",
    "no_hierarchy",
    "no_regression_pool",
    "no_epm",
)
LOWER_IS_BETTER = {
    "count_mse",
    "count_rmse",
    "count_mae",
    "count_wape",
    "count_mape_positive",
    "count_smape",
    "mse",
    "rmse",
    "mae",
}
DEFAULT_METRICS = (
    "count_mse",
    "count_mae",
    "count_rmse",
    "count_tolerance_accuracy_20",
    "event_average_precision",
    "event_f1",
)
RESERVED_EXTRA_FLAGS = {
    "--ablation",
    "--active-mask-scope",
    "--batch-size",
    "--device",
    "--epochs",
    "--event-pred-threshold",
    "--event-target-min-count",
    "--event-target-threshold",
    "--event-top-k",
    "--experiment-name",
    "--experiment-prefix",
    "--hist-len",
    "--horizon",
    "--lr",
    "--max-samples",
    "--output-dir",
    "--seed",
    "--space-scale",
    "--spatial-size",
    "--time-scale",
    "--weight-decay",
}


def _csv_items(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _pairs(value: str) -> list[tuple[str, str]]:
    result = []
    for item in _csv_items(value):
        if ":" not in item:
            raise ValueError(f"Invalid pair {item!r}; expected time:space")
        time_scale, space_scale = (part.strip() for part in item.split(":", 1))
        result.append((time_scale, space_scale))
    if not result:
        raise ValueError("At least one --pairs item is required")
    return result


def _validated_extra_args(value: str) -> list[str]:
    tokens = shlex.split(value)
    for token in tokens:
        flag = token.split("=", 1)[0]
        if flag in RESERVED_EXTRA_FLAGS:
            raise ValueError(
                f"{flag} has a dedicated ablation-runner option and cannot "
                "be repeated in --extra-args"
            )
    return tokens


def _parse_result(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if line.startswith("RESULT_JSON: "):
            value = json.loads(line[len("RESULT_JSON: ") :])
            if isinstance(value, dict):
                return value
    raise RuntimeError("CHAMP subprocess did not emit RESULT_JSON")


def _command(
    args: argparse.Namespace,
    *,
    ablation: str,
    time_scale: str,
    space_scale: str,
    seed: int,
    run_root: Path,
) -> list[str]:
    experiment_name = f"ablation_{ablation}_{time_scale}_{space_scale}m_seed{seed}"
    command = [
        sys.executable,
        str(CHAMP_RUNNER),
        "--ablation",
        ablation,
        "--pairs",
        f"{time_scale}:{space_scale}",
        "--run-name",
        experiment_name,
        "--experiment-prefix",
        experiment_name,
        "--seed",
        str(seed),
        "--epochs",
        str(args.epochs),
        "--hist-len",
        str(args.hist_len),
        "--horizon",
        str(args.horizon),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--max-samples",
        str(args.max_samples),
        "--spatial-size",
        str(args.spatial_size),
        "--device",
        args.device,
        "--output-dir",
        str(run_root),
        "--event-target-min-count",
        str(args.event_target_min_count),
        "--event-pred-threshold",
        str(args.event_pred_threshold),
        "--event-target-threshold",
        str(args.event_target_threshold),
        "--event-top-k",
        str(args.event_top_k),
        "--active-mask-scope",
        str(args.active_mask_scope),
    ]
    if args.skip_save_model:
        command.append("--skip-save-model")
    if args.skip_save_predictions:
        command.append("--skip-save-predictions")
    if args.no_visualizations:
        command.append("--no-visualizations")
    if args.no_resume:
        command.append("--no-resume")
    command.extend(_validated_extra_args(args.extra_args))
    return command


def _flatten_result(
    result: dict[str, Any],
    *,
    ablation: str,
    time_scale: str,
    space_scale: str,
    seed: int,
    command: list[str],
) -> dict[str, Any]:
    metrics = result.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    row: dict[str, Any] = {
        "ablation": ablation,
        "time_scale": time_scale,
        "space_scale": space_scale,
        "seed": seed,
        "status": result.get("status", "unknown"),
        "output_dir": result.get("output_dir", ""),
        "command": subprocess.list2cmdline(command),
    }
    row.update(metrics)
    return row


def _signed_degradation(metric: str, variant: float, full: float) -> float:
    """Positive means that removing the component made the result worse."""
    if metric in LOWER_IS_BETTER:
        return variant - full
    return full - variant


def _percent_degradation(metric: str, variant: float, full: float) -> float | None:
    if abs(full) < 1e-12:
        return None
    return 100.0 * _signed_degradation(metric, variant, full) / abs(full)


def paired_deltas(frame: pd.DataFrame, metrics: Iterable[str]) -> pd.DataFrame:
    full = frame[frame["ablation"] == "full"].copy()
    full = full.set_index(["time_scale", "space_scale", "seed"], drop=False)
    rows: list[dict[str, Any]] = []
    for _, variant in frame[frame["ablation"] != "full"].iterrows():
        key = (
            str(variant["time_scale"]),
            str(variant["space_scale"]),
            int(variant["seed"]),
        )
        if key not in full.index:
            continue
        control = full.loc[key]
        if isinstance(control, pd.DataFrame):
            control = control.iloc[0]
        for metric in metrics:
            if metric not in frame:
                continue
            variant_value = pd.to_numeric(
                pd.Series([variant.get(metric)]), errors="coerce"
            ).iloc[0]
            full_value = pd.to_numeric(
                pd.Series([control.get(metric)]), errors="coerce"
            ).iloc[0]
            if pd.isna(variant_value) or pd.isna(full_value):
                continue
            variant_float = float(variant_value)
            full_float = float(full_value)
            rows.append(
                {
                    "ablation": variant["ablation"],
                    "time_scale": key[0],
                    "space_scale": key[1],
                    "seed": key[2],
                    "metric": metric,
                    "full_value": full_float,
                    "variant_value": variant_float,
                    "signed_degradation": _signed_degradation(
                        metric, variant_float, full_float
                    ),
                    "degradation_percent": _percent_degradation(
                        metric, variant_float, full_float
                    ),
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_interval(values: np.ndarray, seed: int = 2026) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(4000, values.size), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def aggregate_evidence(
    deltas: pd.DataFrame,
    *,
    group_by_pair: bool = True,
) -> pd.DataFrame:
    if deltas.empty:
        return pd.DataFrame()
    group_columns = ["ablation", "metric"]
    scope = "pooled_exploratory"
    if group_by_pair:
        group_columns = [
            "ablation",
            "time_scale",
            "space_scale",
            "metric",
        ]
        scope = "pair"
    rows: list[dict[str, Any]] = []
    for group_key, group in deltas.groupby(group_columns, sort=False):
        key_values = group_key if isinstance(group_key, tuple) else (group_key,)
        key = dict(zip(group_columns, key_values))
        values = (
            pd.to_numeric(group["signed_degradation"], errors="coerce")
            .dropna()
            .to_numpy()
        )
        percentages = (
            pd.to_numeric(group["degradation_percent"], errors="coerce")
            .dropna()
            .to_numpy()
        )
        low, high = _bootstrap_interval(values)
        n = int(values.size)
        if n < 3:
            evidence = "insufficient_repeats"
        elif low > 0:
            evidence = "supported"
        elif high < 0:
            evidence = "contradicted"
        else:
            evidence = "mixed"
        row: dict[str, Any] = {
            **key,
            "scope": scope,
            "paired_runs": n,
            "mean_signed_degradation": float(values.mean()) if n else None,
            "mean_degradation_percent": (
                float(percentages.mean()) if percentages.size else None
            ),
            "positive_fraction": float((values > 0).mean()) if n else None,
            "ci95_low": low,
            "ci95_high": high,
            "evidence": evidence,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_evidence(aggregate: pd.DataFrame, path: Path) -> None:
    if aggregate.empty:
        return
    plot = aggregate.copy()
    plot["mean_degradation_percent"] = pd.to_numeric(
        plot["mean_degradation_percent"],
        errors="coerce",
    )
    finite_values = plot["mean_degradation_percent"].dropna().to_numpy(dtype=float)
    if finite_values.size == 0:
        return

    if {"time_scale", "space_scale"}.issubset(plot):
        pair_columns = ["time_scale", "space_scale"]
        pairs = plot[pair_columns].drop_duplicates().to_dict(orient="records")
    else:
        pair_columns = []
        pairs = [{}]
    metrics = list(dict.fromkeys(plot["metric"].astype(str)))
    ablations = list(dict.fromkeys(plot["ablation"].astype(str)))
    maximum = max(float(np.max(np.abs(finite_values))), 1e-6)
    linear_threshold = min(1.0, maximum / 10.0)
    norm = matplotlib.colors.SymLogNorm(
        linthresh=linear_threshold,
        vmin=-maximum,
        vmax=maximum,
        base=10,
    )
    color_map = matplotlib.colors.LinearSegmentedColormap.from_list(
        "ablation_degradation",
        ("#c62828", "#ffffff", "#2ca02c"),
    )
    color_map.set_bad("#eeeeee")
    column_count = min(2, len(pairs))
    row_count = (len(pairs) + column_count - 1) // column_count
    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(6.0 * column_count, max(4.5, 0.52 * len(ablations) + 1.8) * row_count),
        squeeze=False,
        constrained_layout=True,
    )
    image = None
    for axis, pair in zip(axes.flat, pairs):
        subset = plot
        for column in pair_columns:
            subset = subset[subset[column].astype(str) == str(pair[column])]
        matrix = (
            subset.pivot(
                index="ablation",
                columns="metric",
                values="mean_degradation_percent",
            )
            .reindex(index=ablations, columns=metrics)
            .to_numpy(dtype=float)
        )
        evidence = (
            subset.pivot(index="ablation", columns="metric", values="evidence")
            .reindex(index=ablations, columns=metrics)
            .to_numpy(dtype=object)
        )
        image = axis.imshow(
            matrix,
            cmap=color_map,
            norm=norm,
            aspect="auto",
        )
        axis.set_xticks(np.arange(len(metrics)), metrics, rotation=35, ha="right")
        axis.set_yticks(np.arange(len(ablations)), ablations)
        title = (
            f"{pair['time_scale']}:{pair['space_scale']}"
            if pair_columns
            else "All requested runs"
        )
        axis.set_title(title)
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix[row_index, column_index]
                if not np.isfinite(value):
                    axis.text(
                        column_index,
                        row_index,
                        "n/a",
                        ha="center",
                        va="center",
                        color="#666666",
                        fontsize=8,
                    )
                    continue
                marker = {
                    "supported": " ✓",
                    "contradicted": " ×",
                    "mixed": " ~",
                }.get(str(evidence[row_index, column_index]), "")
                label = (
                    f"{value:+.1f}{marker}"
                    if abs(value) < 100
                    else f"{value:+.0f}{marker}"
                )
                red, green, blue, _ = color_map(norm(value))
                luminance = 0.299 * red + 0.587 * green + 0.114 * blue
                axis.text(
                    column_index,
                    row_index,
                    label,
                    ha="center",
                    va="center",
                    color="black" if luminance > 0.58 else "white",
                    fontsize=8,
                )

    for axis in axes.flat[len(pairs) :]:
        axis.set_visible(False)
    if image is not None:
        color_bar = fig.colorbar(
            image,
            ax=[axis for axis in axes.flat if axis.get_visible()],
            shrink=0.8,
        )
        color_bar.set_label("Mean degradation after removal (%)")
    fig.suptitle(
        "CHAMP ablation evidence: positive values favor the full model",
        fontsize=14,
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_report(
    path: Path,
    plan: dict[str, Any],
    aggregate_by_pair: pd.DataFrame,
    aggregate_pooled: pd.DataFrame,
) -> None:
    lines = [
        "# CHAMP ablation report",
        "",
        "A positive degradation means that removing the component worsened the metric.",
        "A component is marked `supported` only when at least three paired runs are",
        "available and the bootstrap 95% interval is entirely above zero.",
        "",
        "## Protocol",
        "",
        "```json",
        json.dumps(plan, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Pair-stratified evidence",
        "",
    ]

    def append_table(frame: pd.DataFrame) -> None:
        if frame.empty:
            lines.append("No complete full-versus-ablation pairs were available.")
            return
        display = frame.copy()
        for column in display.select_dtypes(include=[np.number]).columns:
            display[column] = display[column].round(6)
        columns = [str(column) for column in display.columns]
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("| " + " | ".join("---" for _ in columns) + " |")
        for _, row in display.iterrows():
            values = [
                "" if pd.isna(row[column]) else str(row[column]).replace("|", "\\|")
                for column in display.columns
            ]
            lines.append("| " + " | ".join(values) + " |")

    append_table(aggregate_by_pair)
    lines.extend(
        [
            "",
            "## Cross-pair pooled summary (exploratory)",
            "",
            "This table mixes scale pairs and must not override a contradictory",
            "pair-specific result.",
            "",
        ]
    )
    append_table(aggregate_pooled)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired, multi-seed CHAMP component ablations."
    )
    parser.add_argument("--pairs", default="month:4000")
    parser.add_argument("--ablations", default=",".join(ABLATIONS))
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    parser.add_argument("--result-root", default="results/champ_ablation")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hist-len", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--spatial-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--active-mask-scope",
        default="full",
        choices=["full", "loaded"],
    )
    parser.add_argument("--event-pred-threshold", type=float, default=0.5)
    parser.add_argument("--event-target-threshold", type=float, default=0.0)
    parser.add_argument("--event-target-min-count", type=float, default=1.0)
    parser.add_argument("--event-top-k", default="")
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--skip-save-model", action="store_true")
    parser.add_argument("--skip-save-predictions", action="store_true")
    parser.add_argument("--no-visualizations", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _validated_extra_args(args.extra_args)
    selected_pairs = _pairs(args.pairs)
    selected_ablations = _csv_items(args.ablations)
    unknown = sorted(set(selected_ablations) - set(ABLATIONS))
    if unknown:
        raise ValueError(f"Unknown ablations: {', '.join(unknown)}")
    if len(selected_ablations) != len(set(selected_ablations)):
        raise ValueError("--ablations must not contain duplicates")
    if "full" not in selected_ablations:
        selected_ablations.insert(0, "full")
    seeds = [int(value) for value in _csv_items(args.seeds)]
    metrics = _csv_items(args.metrics)
    if not seeds:
        raise ValueError("At least one --seeds value is required")
    if len(seeds) != len(set(seeds)):
        raise ValueError("--seeds must not contain duplicates")
    if not metrics:
        raise ValueError("At least one --metrics value is required")
    if args.hist_len < 1 or args.horizon != 1:
        raise ValueError("CHAMP ablations require hist-len >= 1 and horizon == 1")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive")

    result_root = Path(args.result_root)
    if not result_root.is_absolute():
        result_root = ROOT / result_root
    result_root.mkdir(parents=True, exist_ok=True)
    run_root = result_root / "runs"
    plan = {
        "implementation_origin": "independent_from_paper",
        "pairs": [f"{time}:{space}" for time, space in selected_pairs],
        "ablations": selected_ablations,
        "seeds": seeds,
        "metrics": metrics,
        "epochs": args.epochs,
        "hist_len": args.hist_len,
        "horizon": args.horizon,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_samples": args.max_samples,
        "spatial_size": args.spatial_size,
        "event_target_min_count": args.event_target_min_count,
        "event_pred_threshold": args.event_pred_threshold,
        "event_target_threshold": args.event_target_threshold,
        "event_top_k": args.event_top_k,
        "active_mask_scope": args.active_mask_scope,
        "device": args.device,
        "extra_args": args.extra_args,
        "runner": str(CHAMP_RUNNER),
    }
    (result_root / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    rows: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []
    for ablation in selected_ablations:
        for time_scale, space_scale in selected_pairs:
            for seed in seeds:
                command = _command(
                    args,
                    ablation=ablation,
                    time_scale=time_scale,
                    space_scale=space_scale,
                    seed=seed,
                    run_root=run_root,
                )
                print(
                    f"[CHAMP] {ablation} {time_scale}:{space_scale} seed={seed}",
                    flush=True,
                )
                process = subprocess.run(
                    command,
                    cwd=ROOT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    check=False,
                )
                if process.returncode != 0:
                    print(process.stdout)
                    print(process.stderr, file=sys.stderr)
                    if args.fail_fast:
                        return process.returncode
                    rows.append(
                        {
                            "ablation": ablation,
                            "time_scale": time_scale,
                            "space_scale": space_scale,
                            "seed": seed,
                            "status": "failed",
                            "command": subprocess.list2cmdline(command),
                        }
                    )
                    continue
                result = _parse_result(process.stdout)
                raw_results.append(result)
                rows.append(
                    _flatten_result(
                        result,
                        ablation=ablation,
                        time_scale=time_scale,
                        space_scale=space_scale,
                        seed=seed,
                        command=command,
                    )
                )

    runs = pd.DataFrame(rows)
    runs.to_csv(result_root / "runs.csv", index=False, encoding="utf-8-sig")
    with (result_root / "raw_results.json").open("w", encoding="utf-8") as file:
        json.dump(raw_results, file, ensure_ascii=False, indent=2, allow_nan=False)
    successful = runs[runs["status"].astype(str).str.lower().isin({"ok", "success"})]
    deltas = paired_deltas(successful, metrics)
    aggregate_by_pair = aggregate_evidence(deltas, group_by_pair=True)
    aggregate_pooled = aggregate_evidence(deltas, group_by_pair=False)
    deltas.to_csv(result_root / "paired_deltas.csv", index=False, encoding="utf-8-sig")
    aggregate_by_pair.to_csv(
        result_root / "aggregate_by_pair.csv",
        index=False,
        encoding="utf-8-sig",
    )
    aggregate_pooled.to_csv(
        result_root / "aggregate_pooled.csv",
        index=False,
        encoding="utf-8-sig",
    )
    _plot_evidence(aggregate_by_pair, result_root / "ablation.png")
    _write_report(
        result_root / "report.md",
        plan,
        aggregate_by_pair,
        aggregate_pooled,
    )
    print(f"Ablation report: {result_root / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

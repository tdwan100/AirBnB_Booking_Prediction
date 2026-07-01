"""Generate review-ready tables and plots from persisted evaluation evidence."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "airbnb-country-matplotlib"),
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _scalar_rows(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": record["name"],
                "family": record["family"],
                "features": record["feature_scope"],
                "selected": bool(record.get("selected", record.get("selected_on_tuning", False))),
                "duration_seconds": record["duration_seconds"],
                "best_iteration": record.get("best_iteration"),
                **record.get("metrics", record.get("rolling", {}).get("mean", {})),
            }
            for record in records
        ]
    )


def _experiment_plot(experiments: pd.DataFrame, destination: Path) -> None:
    ordered = experiments.sort_values("ndcg_at_5")
    colors = ["#ff385c" if selected else "#a6a6a6" for selected in ordered["selected"]]
    figure, axis = plt.subplots(figsize=(10, 5.8))
    axis.barh(ordered["model"], ordered["ndcg_at_5"], color=colors)
    axis.set(
        title="May model-selection performance",
        xlabel="NDCG@5",
        ylabel="",
        xlim=(
            max(0, float(ordered["ndcg_at_5"].min()) - 0.05),
            min(1, float(ordered["ndcg_at_5"].max()) + 0.03),
        ),
    )
    axis.grid(axis="x", alpha=0.25)
    for index, value in enumerate(ordered["ndcg_at_5"]):
        axis.text(value + 0.004, index, f"{value:.3f}", va="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(destination / "experiment_ndcg.png", dpi=160)
    plt.close(figure)


def _holdout_plot(holdout: pd.DataFrame, destination: Path) -> None:
    models = holdout["model"].tolist()
    positions = np.arange(len(models))
    width = 0.36
    figure, axis = plt.subplots(figsize=(9, 4.8))
    axis.bar(
        positions - width / 2,
        holdout["ndcg_at_5"],
        width,
        label="NDCG@5",
        color="#ff385c",
    )
    axis.bar(
        positions + width / 2,
        holdout["top_1_accuracy"],
        width,
        label="Top-1 accuracy",
        color="#008489",
    )
    axis.set(
        title="June holdout comparison",
        ylabel="Score",
        ylim=(0.55, 0.9),
        xticks=positions,
        xticklabels=models,
    )
    axis.tick_params(axis="x", rotation=15)
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / "holdout_comparison.png", dpi=160)
    plt.close(figure)


def _class_plots(
    metrics: dict[str, Any],
    destination: Path,
    *,
    prefix: str = "",
    title: str = "June outcome",
) -> pd.DataFrame:
    classes = metrics["classes"]
    matrix = np.asarray(metrics["confusion_matrix"], dtype=float)
    denominators = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        denominators,
        out=np.zeros_like(matrix),
        where=denominators != 0,
    )

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(normalized, cmap="Reds", vmin=0, vmax=1)
    axis.set(
        title=f"{title} normalized confusion matrix",
        xlabel="Predicted",
        ylabel="Actual",
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
    )
    axis.tick_params(axis="x", rotation=45)
    figure.colorbar(image, ax=axis, label="Row share")
    figure.tight_layout()
    figure.savefig(destination / f"{prefix}confusion_matrix.png", dpi=160)
    plt.close(figure)

    per_class = (
        pd.DataFrame.from_dict(metrics["per_class"], orient="index")
        .rename_axis("country")
        .reset_index()
    )
    ordered = per_class.sort_values("recall")
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.barh(ordered["country"], ordered["recall"], color="#008489")
    axis.set(title=f"{title} recall by class", xlabel="Recall", ylabel="", xlim=(0, 1))
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / f"{prefix}per_class_recall.png", dpi=160)
    plt.close(figure)
    return per_class


def _booking_plot(metrics: dict[str, Any], destination: Path) -> pd.DataFrame:
    rows = pd.DataFrame.from_dict(metrics, orient="index").rename_axis("model").reset_index()
    measures = ["roc_auc", "average_precision", "accuracy_at_0_5"]
    positions = np.arange(len(measures))
    width = 0.36
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for offset, (_, row) in zip((-width / 2, width / 2), rows.iterrows(), strict=True):
        axis.bar(
            positions + offset,
            [row[measure] for measure in measures],
            width,
            label=row["model"],
        )
    axis.set(
        title="June booking-propensity holdout",
        ylabel="Score",
        ylim=(0, 1),
        xticks=positions,
        xticklabels=["ROC-AUC", "Average precision", "Accuracy @ 0.5"],
    )
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / "booking_holdout.png", dpi=160)
    plt.close(figure)
    return rows


def _calibration_assets(metrics: dict[str, Any], destination: Path) -> None:
    primary = pd.DataFrame(metrics["calibration"]["primary_top_label"])
    booking = pd.DataFrame(metrics["calibration"]["booking"])
    primary.to_csv(destination / "primary_calibration.csv", index=False)
    booking.to_csv(destination / "booking_calibration.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, frame, title in (
        (axes[0], primary, "Primary outcome"),
        (axes[1], booking, "Booking propensity"),
    ):
        axis.plot([0, 1], [0, 1], linestyle="--", color="#777777")
        axis.plot(
            frame["mean_probability"],
            frame["observed_rate"],
            marker="o",
            color="#ff385c",
        )
        axis.set(
            title=title,
            xlabel="Mean predicted probability",
            ylabel="Observed rate",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / "calibration.png", dpi=160)
    plt.close(figure)


def _subgroup_table(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for dimension, groups in metrics["subgroup_metrics"].items():
        if dimension == "note":
            continue
        for group, evidence in groups.items():
            rows.append(
                {
                    "dimension": dimension,
                    "group": group,
                    "support": evidence["support"],
                    **{
                        f"outcome_{key}": value
                        for key, value in evidence["outcome"].items()
                    },
                    **{
                        f"booking_{key}": value
                        for key, value in evidence["booking"].items()
                        if key != "support"
                    },
                }
            )
    return pd.DataFrame(rows)


def generate_report_assets(metrics_path: str | Path, output_dir: str | Path) -> None:
    """Persist tabular and visual evidence from a metrics artifact."""

    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    experiments = _scalar_rows(metrics["experiments"])
    holdout = _scalar_rows(metrics["holdout_comparisons"])
    experiments.to_csv(destination / "experiment_table.csv", index=False)
    holdout.to_csv(destination / "holdout_table.csv", index=False)
    per_class = _class_plots(
        metrics["selected_holdout_metrics"],
        destination,
        title="June primary outcome",
    )
    per_class.to_csv(destination / "per_class_metrics.csv", index=False)
    booking = _booking_plot(metrics["booking_holdout"], destination)
    booking.to_csv(destination / "booking_holdout.csv", index=False)
    _experiment_plot(experiments, destination)
    _holdout_plot(holdout, destination)
    conditional = metrics["conditional_country"]["holdout"]
    scalar_names = (
        "ndcg_at_5",
        "top_5_recall",
        "top_1_accuracy",
        "macro_f1",
        "log_loss",
        "multiclass_brier",
        "top_label_ece",
    )
    conditional_table = pd.DataFrame(
        [
            {
                "model": name,
                **{key: compact[key] for key in scalar_names},
            }
            for name, compact in (
                ("frequency", conditional["frequency"]),
                ("catboost", conditional["catboost"]),
            )
        ]
    )
    conditional_table.to_csv(destination / "conditional_country_holdout.csv", index=False)
    conditional_per_class = _class_plots(
        conditional["catboost"],
        destination,
        prefix="conditional_",
        title="June conditional country",
    )
    conditional_per_class.to_csv(
        destination / "conditional_per_class_metrics.csv",
        index=False,
    )
    _calibration_assets(metrics, destination)
    _subgroup_table(metrics).to_csv(destination / "subgroup_metrics.csv", index=False)
    pd.DataFrame(metrics["seed_sensitivity"]["records"]).to_json(
        destination / "seed_sensitivity.json",
        orient="records",
        indent=2,
    )
    interval_rows = []
    for task, intervals in (
        ("primary", metrics["selected_holdout_intervals"]),
        ("booking", metrics["booking_holdout_intervals"]),
        (
            "conditional_country",
            metrics["conditional_country"]["holdout_intervals"],
        ),
    ):
        for metric, bounds in intervals.items():
            interval_rows.append({"task": task, "metric": metric, **bounds})
    pd.DataFrame(interval_rows).to_csv(
        destination / "confidence_intervals.csv",
        index=False,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="Persisted metrics JSON")
    parser.add_argument("--output", type=Path, required=True, help="Report assets directory")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generate_report_assets(args.metrics, args.output)
    print(f"Wrote report assets to {args.output}")


if __name__ == "__main__":
    main()

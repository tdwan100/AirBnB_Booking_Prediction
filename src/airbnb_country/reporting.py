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
                **record["metrics"],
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


def _class_plots(metrics: dict[str, Any], destination: Path) -> pd.DataFrame:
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
        title="June normalized confusion matrix",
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
    figure.savefig(destination / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    per_class = (
        pd.DataFrame.from_dict(metrics["per_class"], orient="index")
        .rename_axis("country")
        .reset_index()
    )
    ordered = per_class.sort_values("recall")
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.barh(ordered["country"], ordered["recall"], color="#008489")
    axis.set(title="June recall by destination", xlabel="Recall", ylabel="", xlim=(0, 1))
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / "per_class_recall.png", dpi=160)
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


def generate_report_assets(metrics_path: str | Path, output_dir: str | Path) -> None:
    """Persist tabular and visual evidence from a metrics artifact."""

    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    experiments = _scalar_rows(metrics["experiments"])
    holdout = _scalar_rows(metrics["holdout_comparisons"])
    experiments.to_csv(destination / "experiment_table.csv", index=False)
    holdout.to_csv(destination / "holdout_table.csv", index=False)
    per_class = _class_plots(metrics["selected_holdout_metrics"], destination)
    per_class.to_csv(destination / "per_class_metrics.csv", index=False)
    booking = _booking_plot(metrics["booking_holdout"], destination)
    booking.to_csv(destination / "booking_holdout.csv", index=False)
    _experiment_plot(experiments, destination)
    _holdout_plot(holdout, destination)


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

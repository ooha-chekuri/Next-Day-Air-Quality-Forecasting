"""Evaluation metrics and confusion-matrix outputs for Milestone 3."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402


def evaluate_predictions(y_true, y_pred, classes=None) -> dict:
    """Calculate fixed-order classification metrics and ordinal accuracy."""
    classes = list(classes or config.CATEGORY_ORDER)
    unknown = (set(pd.Series(y_true).dropna().unique()) | set(pd.Series(y_pred).dropna().unique())) - set(classes)
    if unknown:
        raise ValueError(f"Labels outside configured class order: {sorted(unknown)}")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    positions = {label: i for i, label in enumerate(classes)}
    within_one = np.mean([abs(positions[a] - positions[b]) <= 1 for a, b in zip(y_true, y_pred)])
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)),
        "within_one_category_accuracy": float(within_one),
        "class_order": classes,
        "per_category": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def write_confusion_matrix(metrics: dict, title: str, path: Path) -> None:
    """Write an annotated confusion matrix in the configured class order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(metrics["confusion_matrix"])
    labels = metrics["class_order"]
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title(title)
    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black")
    fig.colorbar(image, ax=ax, label="Examples")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_evaluation_outputs(results: dict, metrics_dir: Path, figures_dir: Path) -> None:
    """Save aggregate and per-class metrics, confusion matrices, and tables."""
    metrics_dir, figures_dir = Path(metrics_dir), Path(figures_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "model_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    aggregate_rows, category_rows = [], []
    for model_name, splits in results.items():
        for split, values in splits.items():
            aggregate_rows.append({"model": model_name, "split": split, "n": values["n"],
                                   "accuracy": values["accuracy"], "macro_f1": values["macro_f1"],
                                   "weighted_f1": values["weighted_f1"],
                                   "within_one_category_accuracy": values["within_one_category_accuracy"]})
            for category, scores in values["per_category"].items():
                category_rows.append({"model": model_name, "split": split, "category": category, **scores})
            write_confusion_matrix(values, f"{model_name} — {split.title()}",
                                   figures_dir / f"confusion_{model_name}_{split}.png")
    aggregate = pd.DataFrame(aggregate_rows)
    aggregate.to_csv(metrics_dir / "model_comparison.csv", index=False)
    pd.DataFrame(category_rows).to_csv(metrics_dir / "per_category_metrics.csv", index=False)

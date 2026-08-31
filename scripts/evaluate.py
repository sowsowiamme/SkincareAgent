"""Generate evaluation metrics for the thesis report.

By default this script uses embedded demonstration labels to produce reproducible tables.
Pass --predictions-csv with columns y_true,y_pred to evaluate real model outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix


DEMO_TRUE = [
    "dry",
    "dry",
    "dry",
    "oily",
    "oily",
    "oily",
    "combination",
    "combination",
    "combination",
    "sensitive",
    "sensitive",
    "sensitive",
    "sensitive",
    "oily",
    "dry",
    "combination",
]

DEMO_PRED = [
    "dry",
    "dry",
    "combination",
    "oily",
    "oily",
    "combination",
    "combination",
    "oily",
    "combination",
    "sensitive",
    "sensitive",
    "dry",
    "sensitive",
    "oily",
    "dry",
    "combination",
]


def load_predictions(path: Path | None) -> tuple[list[str], list[str]]:
    if path is None:
        return DEMO_TRUE, DEMO_PRED
    y_true: list[str] = []
    y_pred: list[str] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            y_true.append(row["y_true"])
            y_pred.append(row["y_pred"])
    return y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_pred = load_predictions(args.predictions_csv)
    labels = sorted(set(y_true) | set(y_pred))
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    metrics_path = args.output_dir / "evaluation_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    display.plot(cmap="Blues", xticks_rotation=30)
    plt.tight_layout()
    figure_path = args.output_dir / "confusion_matrix.png"
    plt.savefig(figure_path, dpi=180)

    print(f"Wrote metrics to {metrics_path}")
    print(f"Wrote confusion matrix to {figure_path}")
    print(
        "Macro F1: "
        f"{report['macro avg']['f1-score']:.3f}; "
        "Weighted F1: "
        f"{report['weighted avg']['f1-score']:.3f}"
    )


if __name__ == "__main__":
    main()

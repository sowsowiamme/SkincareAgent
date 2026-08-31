"""Train a PyTorch acne severity classifier from an ImageFolder dataset.

Expected layout:

data/processed/acne_severity/
  train/mild/*.jpg
  train/moderate/*.jpg
  train/severe/*.jpg
  val/mild/*.jpg
  val/moderate/*.jpg
  val/severe/*.jpg
  test/mild/*.jpg      # optional

The same script can be used for any image-classification task if the directory names are class
labels. ACNE04 is recommended as the primary thesis dataset for acne severity fine-tuning.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from skin_ai.config import DATA_DIR, MODELS_DIR  # noqa: E402
from skin_ai.model_training import TrainingConfig, train_imagefolder_classifier  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune an acne image classifier.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR / "processed" / "acne_severity",
        help="ImageFolder directory containing train/val and optional test splits.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODELS_DIR / "acne_severity",
        help="Directory for checkpoints and metric artifacts.",
    )
    parser.add_argument(
        "--architecture",
        choices=["efficientnet_b0", "resnet50"],
        default="efficientnet_b0",
    )
    parser.add_argument("--task-name", default="acne_severity")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=["ce", "focal"], default="ce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--sampler", choices=["none", "weighted"], default="none")
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument("--scheduler-patience", type=int, default=2)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights. Usually not recommended.",
    )
    parser.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Disable inverse-frequency class weighting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        architecture=args.architecture,
        task_name=args.task_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        input_size=args.input_size,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        class_weights=not args.no_class_weights,
        loss=args.loss,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        sampler=args.sampler,
        seed=args.seed,
        early_stopping_patience=args.early_stopping_patience,
        scheduler_patience=args.scheduler_patience,
        scheduler_factor=args.scheduler_factor,
        min_delta=args.min_delta,
    )
    metrics = train_imagefolder_classifier(config)
    print(f"best_checkpoint={metrics['best_checkpoint']}")
    print(f"best_val_macro_f1={metrics['best_val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()

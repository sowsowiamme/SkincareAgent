"""Prepare an ImageFolder dataset from a metadata CSV.

This utility is intentionally generic because public dermatology datasets use different
metadata layouts. Provide the image path column and label column, and the script will create:

output_dir/
  train/<label>/
  val/<label>/
  test/<label>/      # optional

If the CSV already has a split column, pass --split-col. Otherwise the script creates
stratified train/val/test splits.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def _safe_label(value: object) -> str:
    label = str(value).strip().lower().replace(" ", "_").replace("/", "_")
    return "".join(char for char in label if char.isalnum() or char in {"_", "-"})


def _split_frame(
    frame: pd.DataFrame,
    label_col: str,
    val_size: float,
    test_size: float,
    seed: int,
) -> pd.DataFrame:
    train_val, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=frame[label_col],
    )
    adjusted_val_size = val_size / max(1.0 - test_size, 1e-6)
    train, val = train_test_split(
        train_val,
        test_size=adjusted_val_size,
        random_state=seed,
        stratify=train_val[label_col],
    )
    return pd.concat(
        [
            train.assign(split="train"),
            val.assign(split="val"),
            test.assign(split="test"),
        ],
        ignore_index=True,
    )


def prepare_imagefolder(args: argparse.Namespace) -> None:
    metadata = pd.read_csv(args.csv_path)
    if args.image_col not in metadata.columns or args.label_col not in metadata.columns:
        raise ValueError(
            f"CSV must contain image column '{args.image_col}' and label column '{args.label_col}'."
        )

    frame = metadata[[args.image_col, args.label_col] + ([args.split_col] if args.split_col else [])].dropna()
    frame[args.label_col] = frame[args.label_col].map(_safe_label)
    if args.split_col:
        frame = frame.rename(columns={args.split_col: "split"})
        frame["split"] = frame["split"].map(_safe_label)
    else:
        frame = _split_frame(frame, args.label_col, args.val_size, args.test_size, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    missing = 0
    for _, row in frame.iterrows():
        image_value = row[args.image_col]
        label = row[args.label_col]
        split = row["split"]
        source = Path(image_value)
        if not source.is_absolute():
            source = args.image_root / source
        if not source.exists():
            missing += 1
            continue

        target_dir = args.output_dir / split / label
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / source.name
        if args.symlink:
            if not target.exists():
                target.symlink_to(source.resolve())
        else:
            shutil.copy2(source, target)
        copied += 1

    print(f"copied={copied} missing={missing} output_dir={args.output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a metadata CSV into ImageFolder splits.")
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-col", default="image_path")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--split-col", default="")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--symlink", action="store_true", help="Symlink files instead of copying.")
    return parser.parse_args()


if __name__ == "__main__":
    prepare_imagefolder(parse_args())

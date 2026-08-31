"""Prepare ACNE04 Classification data as an ImageFolder dataset.

Expected raw layout after extracting Classification.tar:

data/raw/acne04/classification/Classification/
  JPEGImages/*.jpg
  NNEW_trainval_0.txt
  NNEW_test_0.txt
  ...

The ACNE04 classification filenames contain the severity level as ``levle0`` to ``levle3``.
This script uses that filename prefix as the class label and creates:

data/processed/acne_severity/
  train/grade_0/
  val/grade_0/
  test/grade_0/
  ...
"""

from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split


LEVEL_PATTERN = re.compile(r"lev(?:el|le)(\d+)_", re.IGNORECASE)


def _read_split_file(path: Path) -> list[str]:
    image_names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            image_names.append(parts[0])
    return image_names


def _label_from_filename(image_name: str) -> str:
    match = LEVEL_PATTERN.search(image_name)
    if not match:
        raise ValueError(f"Could not infer ACNE04 level from filename: {image_name}")
    return f"grade_{match.group(1)}"


def _link_or_copy(source: Path, target: Path, copy_files: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    if copy_files:
        shutil.copy2(source, target)
    else:
        target.symlink_to(source.resolve())


def _write_records(
    image_names: list[str],
    images_dir: Path,
    output_dir: Path,
    split: str,
    copy_files: bool,
    dry_run: bool,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    missing = 0
    for image_name in image_names:
        label = _label_from_filename(image_name)
        source = images_dir / image_name
        if not source.exists():
            missing += 1
            continue
        target = output_dir / split / label / image_name
        if not dry_run:
            _link_or_copy(source, target, copy_files)
        counts[label] += 1
    if missing:
        print(f"split={split} missing_images={missing}")
    return counts


def prepare_acne04(args: argparse.Namespace) -> None:
    trainval_file = args.raw_dir / f"NNEW_trainval_{args.fold}.txt"
    test_file = args.raw_dir / f"NNEW_test_{args.fold}.txt"
    images_dir = args.raw_dir / "JPEGImages"
    if not trainval_file.exists() or not test_file.exists() or not images_dir.exists():
        raise FileNotFoundError(
            "Expected JPEGImages, NNEW_trainval_<fold>.txt, and NNEW_test_<fold>.txt "
            f"under {args.raw_dir}"
        )

    trainval_names = _read_split_file(trainval_file)
    test_names = _read_split_file(test_file)
    labels = [_label_from_filename(name) for name in trainval_names]
    train_names, val_names = train_test_split(
        trainval_names,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=labels,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, names in [
        ("train", train_names),
        ("val", val_names),
        ("test", test_names),
    ]:
        counts = _write_records(
            names,
            images_dir,
            args.output_dir,
            split,
            args.copy,
            args.dry_run,
        )
        print(f"split={split} count={sum(counts.values())} labels={dict(sorted(counts.items()))}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare ACNE04 Classification for ImageFolder.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/acne04/classification/Classification"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/acne_severity"),
    )
    parser.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="Copy images instead of symlinking.")
    parser.add_argument("--dry-run", action="store_true", help="Only print split statistics.")
    return parser.parse_args()


if __name__ == "__main__":
    prepare_acne04(parse_args())

"""PyTorch image-classification fine-tuning utilities for research mode."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _training_modules() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    try:
        import torch
        from torch import nn, optim
        from torch.utils.data import DataLoader
        from torchvision import datasets, models, transforms
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch training requires torch and torchvision. Install project dependencies "
            "or run on a GPU environment before launching fine-tuning."
        ) from exc
    return torch, nn, optim, DataLoader, datasets, models, transforms


@dataclass(frozen=True)
class TrainingConfig:
    data_dir: Path
    output_dir: Path
    architecture: str = "efficientnet_b0"
    task_name: str = "acne_severity"
    epochs: int = 10
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    input_size: int = 224
    num_workers: int = 8
    pretrained: bool = True
    class_weights: bool = True
    loss: str = "ce"
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0
    sampler: str = "none"
    seed: int = 42
    early_stopping_patience: int = 4
    scheduler_patience: int = 2
    scheduler_factor: float = 0.5
    min_delta: float = 1e-4


@dataclass(frozen=True)
class SplitMetrics:
    loss: float
    accuracy: float
    macro_f1: float
    weighted_f1: float
    report: dict[str, Any]
    confusion_matrix: list[list[int]]


def build_model(architecture: str, num_classes: int, pretrained: bool = True) -> Any:
    """Build a torchvision classifier with a replaceable final head."""

    _, nn, _, _, _, models, _ = _training_modules()
    if architecture == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if architecture == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {architecture}")


def image_transforms(input_size: int = 224) -> dict[str, Any]:
    """Return train/evaluation transforms aligned with ImageNet pretrained backbones."""

    _, _, _, _, _, _, transforms = _training_modules()
    return {
        "train": transforms.Compose(
            [
                transforms.Resize(input_size + 32),
                transforms.RandomResizedCrop(input_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        ),
        "eval": transforms.Compose(
            [
                transforms.Resize(input_size + 32),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        ),
    }


def load_imagefolder_splits(
    data_dir: Path,
    input_size: int,
) -> dict[str, Any]:
    """Load train/val/test ImageFolder splits when the directories exist."""

    _, _, _, _, datasets, _, _ = _training_modules()
    transform = image_transforms(input_size)
    split_transforms = {
        "train": transform["train"],
        "val": transform["eval"],
        "test": transform["eval"],
    }
    image_sets = {
        split: datasets.ImageFolder(data_dir / split, transform=split_transforms[split])
        for split in ["train", "val", "test"]
        if (data_dir / split).exists()
    }
    if "train" not in image_sets or "val" not in image_sets:
        raise FileNotFoundError(
            "Expected ImageFolder splits at data_dir/train and data_dir/val. "
            "Optional data_dir/test is supported."
        )
    return image_sets


def class_weight_tensor(dataset: Any, device: Any) -> Any:
    torch, _, _, _, _, _, _ = _training_modules()
    counts = torch.zeros(len(dataset.classes), dtype=torch.float32)
    for _, label in dataset.samples:
        counts[label] += 1
    weights = counts.sum() / torch.clamp(counts, min=1.0)
    weights = weights / weights.mean()
    return weights.to(device)


def sample_weight_tensor(dataset: Any) -> Any:
    torch, _, _, _, _, _, _ = _training_modules()
    counts = torch.zeros(len(dataset.classes), dtype=torch.float32)
    targets = [label for _, label in dataset.samples]
    for label in targets:
        counts[label] += 1
    class_weights = counts.sum() / torch.clamp(counts, min=1.0)
    return torch.tensor([float(class_weights[label]) for label in targets], dtype=torch.float32)


def build_criterion(config: TrainingConfig, train_dataset: Any, device: Any) -> Any:
    torch, nn, _, _, _, _, _ = _training_modules()
    weights = class_weight_tensor(train_dataset, device) if config.class_weights else None
    if config.loss == "ce":
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing)
    if config.loss == "focal":

        class FocalLoss(nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, logits: Any, targets: Any) -> Any:
                ce_loss = nn.functional.cross_entropy(
                    logits,
                    targets,
                    weight=weights,
                    reduction="none",
                    label_smoothing=config.label_smoothing,
                )
                pt = torch.exp(-ce_loss)
                return ((1 - pt) ** config.focal_gamma * ce_loss).mean()

        return FocalLoss()
    raise ValueError(f"Unsupported loss: {config.loss}")


def evaluate(
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
    class_names: list[str],
) -> SplitMetrics:
    torch, _, _, _, _, _, _ = _training_modules()
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    non_blocking = device.type == "cuda"

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    avg_loss = total_loss / max(len(y_true), 1)
    return SplitMetrics(
        loss=avg_loss,
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        report=classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
        confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
    )


def train_one_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    optimizer: Any,
    device: Any,
) -> float:
    model.train()
    total_loss = 0.0
    total = 0
    for images, labels in loader:
        non_blocking = device.type == "cuda"
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * labels.size(0)
        total += labels.size(0)
    return total_loss / max(total, 1)


def train_imagefolder_classifier(config: TrainingConfig) -> dict[str, Any]:
    """Fine-tune an ImageFolder classifier and write checkpoint plus metric artifacts."""

    torch, _, optim, DataLoader, _, _, _ = _training_modules()
    torch.manual_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    image_sets = load_imagefolder_splits(config.data_dir, config.input_size)
    class_names = image_sets["train"].classes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    sampler = None
    if config.sampler == "weighted":
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=sample_weight_tensor(image_sets["train"]),
            num_samples=len(image_sets["train"]),
            replacement=True,
        )
    elif config.sampler != "none":
        raise ValueError(f"Unsupported sampler: {config.sampler}")

    loaders = {}
    for split, dataset in image_sets.items():
        loader_kwargs = {
            "batch_size": config.batch_size,
            "shuffle": split == "train" and sampler is None,
            "sampler": sampler if split == "train" else None,
            "num_workers": config.num_workers,
            "pin_memory": device.type == "cuda",
        }
        if config.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 4
        loaders[split] = DataLoader(dataset, **loader_kwargs)

    model = build_model(config.architecture, len(class_names), config.pretrained).to(device)
    criterion = build_criterion(config, image_sets["train"], device)
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    best_checkpoint = config.output_dir / f"best_{config.task_name}_{config.architecture}.pt"
    history: list[dict[str, Any]] = []
    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_metrics = evaluate(model, loaders["val"], criterion, device, class_names)
        current_lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "val": asdict(val_metrics),
        }
        history.append(row)
        print(
            " ".join(
                [
                    f"epoch={epoch}",
                    f"train_loss={train_loss:.4f}",
                    f"val_loss={val_metrics.loss:.4f}",
                    f"val_acc={val_metrics.accuracy:.4f}",
                    f"val_macro_f1={val_metrics.macro_f1:.4f}",
                    f"lr={current_lr:.6g}",
                ]
            )
        )
        improved = val_metrics.macro_f1 > best_macro_f1 + config.min_delta
        if improved:
            best_macro_f1 = val_metrics.macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "architecture": config.architecture,
                    "task_name": config.task_name,
                    "classes": class_names,
                    "class_to_idx": image_sets["train"].class_to_idx,
                    "input_size": config.input_size,
                    "state_dict": model.state_dict(),
                    "metrics": asdict(val_metrics),
                    "config": {
                        key: str(value) if isinstance(value, Path) else value
                        for key, value in asdict(config).items()
                    },
                },
                best_checkpoint,
            )
            _save_confusion_matrix_figure(
                val_metrics.confusion_matrix,
                class_names,
                config.output_dir / f"{config.task_name}_{config.architecture}_val_confusion.png",
                title=f"{config.architecture} validation confusion matrix",
            )
        else:
            epochs_without_improvement += 1
        scheduler.step(val_metrics.macro_f1)
        if (
            config.early_stopping_patience > 0
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            print(
                " ".join(
                    [
                        "early_stopping=True",
                        f"best_epoch={best_epoch}",
                        f"best_val_macro_f1={best_macro_f1:.4f}",
                    ]
                )
            )
            break

    metrics: dict[str, Any] = {
        "task_name": config.task_name,
        "architecture": config.architecture,
        "classes": class_names,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_macro_f1,
        "best_checkpoint": str(best_checkpoint),
        "history": history,
    }
    if "test" in loaders:
        checkpoint = torch.load(best_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        test_metrics = evaluate(model, loaders["test"], criterion, device, class_names)
        metrics["test"] = asdict(test_metrics)
        _save_confusion_matrix_figure(
            test_metrics.confusion_matrix,
            class_names,
            config.output_dir / f"{config.task_name}_{config.architecture}_test_confusion.png",
            title=f"{config.architecture} test confusion matrix",
        )

    (config.output_dir / f"{config.task_name}_{config.architecture}_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    _write_history_csv(config.output_dir / f"{config.task_name}_{config.architecture}_history.csv", history)
    return metrics


def _write_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["epoch", "lr", "train_loss", "val_loss", "val_accuracy", "val_macro_f1"],
        )
        writer.writeheader()
        for row in history:
            val = row["val"]
            writer.writerow(
                {
                    "epoch": row["epoch"],
                    "lr": row["lr"],
                    "train_loss": row["train_loss"],
                    "val_loss": val["loss"],
                    "val_accuracy": val["accuracy"],
                    "val_macro_f1": val["macro_f1"],
                }
            )


def _save_confusion_matrix_figure(
    matrix: list[list[int]],
    class_names: list[str],
    path: Path,
    title: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for row_idx, row in enumerate(matrix):
        for col_idx, value in enumerate(row):
            ax.text(col_idx, row_idx, str(value), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

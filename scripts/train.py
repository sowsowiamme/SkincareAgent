"""Optional transfer-learning training script.

Expected dataset layout:

data/processed/skin_type/
  train/dry/*.jpg
  train/oily/*.jpg
  train/combination/*.jpg
  train/sensitive/*.jpg
  val/dry/*.jpg
  ...

The demo app does not require training. This script documents a reproducible research-mode
pipeline that can replace the heuristic image module with a trained checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_model(architecture: str, num_classes: int) -> nn.Module:
    if architecture == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    return model


def train(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = {
        "train": transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
        "val": transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
    }
    image_sets = {
        split: datasets.ImageFolder(data_dir / split, transform=transform[split])
        for split in ["train", "val"]
    }
    loaders = {
        split: DataLoader(image_sets[split], batch_size=args.batch_size, shuffle=(split == "train"))
        for split in ["train", "val"]
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.architecture, len(image_sets["train"].classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_acc = 0.0
    for epoch in range(args.epochs):
        for split in ["train", "val"]:
            model.train(split == "train")
            correct = 0
            total = 0
            running_loss = 0.0
            for images, labels in loaders[split]:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(split == "train"):
                    logits = model(images)
                    loss = criterion(logits, labels)
                    if split == "train":
                        loss.backward()
                        optimizer.step()
                preds = logits.argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += labels.size(0)
                running_loss += float(loss.item()) * labels.size(0)
            acc = correct / max(total, 1)
            avg_loss = running_loss / max(total, 1)
            print(f"epoch={epoch + 1} split={split} loss={avg_loss:.4f} acc={acc:.4f}")
            if split == "val" and acc > best_acc:
                best_acc = acc
                torch.save(
                    {
                        "architecture": args.architecture,
                        "classes": image_sets["train"].classes,
                        "state_dict": model.state_dict(),
                    },
                    output_dir / "best_skin_classifier.pt",
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/processed/skin_type")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--architecture", choices=["efficientnet_b0", "resnet50"], default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

from pathlib import Path

import pytest

from skin_ai.model_training import TrainingConfig, build_model, image_transforms


def test_training_config_keeps_research_defaults() -> None:
    config = TrainingConfig(data_dir=Path("data/processed/acne_severity"), output_dir=Path("models"))

    assert config.architecture == "efficientnet_b0"
    assert config.task_name == "acne_severity"
    assert config.loss == "ce"
    assert config.sampler == "none"
    assert config.label_smoothing == 0.0
    assert config.early_stopping_patience == 4
    assert config.scheduler_patience == 2


def test_build_model_replaces_classifier_head_without_pretrained_download() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    model = build_model("efficientnet_b0", num_classes=3, pretrained=False)

    assert model.classifier[1].out_features == 3


def test_image_transforms_expose_train_and_eval_pipelines() -> None:
    pytest.importorskip("torchvision")

    transforms = image_transforms(input_size=224)

    assert sorted(transforms) == ["eval", "train"]

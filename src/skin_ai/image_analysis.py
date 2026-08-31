"""Image analysis module for the deployable demo.

The production-facing API is intentionally stable: callers receive structured predictions
whether the project uses a pretrained model backend or the lightweight demo heuristic.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageFilter, ImageStat

from skin_ai.config import CONCERNS, SKIN_TYPES


PRETRAINED_SKIN_TYPE_MODEL_ID = "dima806/skin_types_image_detection"
# PRETRAINED_LABEL_MAP = {
#     "dry": "dry",
#     "oily": "oily",
#     "normal": "combination",
#     "balanced": "combination",
# }


@dataclass(frozen=True)
class Prediction:
    """Single class prediction with a calibrated-like confidence for display."""

    label: str
    confidence: float


@dataclass(frozen=True)
class SkinAnalysisResult:
    """Structured output consumed by the web app and recommendation agent."""

    skin_type: Prediction
    acne_severity: Prediction
    concerns: dict[str, float]
    quality_flags: list[str]
    notes: list[str]
    backend: str = "heuristic"

    def top_concerns(self, threshold: float = 0.45) -> list[str]:
        return [
            concern
            for concern, score in sorted(self.concerns.items(), key=lambda item: item[1], reverse=True)
            if score >= threshold
        ]


def _load_image(image: str | Path | BinaryIO | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    return Image.open(image).convert("RGB")


def _normalise_score(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def _image_features(img: Image.Image) -> dict[str, float]:
    small = img.resize((224, 224))
    arr = np.asarray(small).astype("float32") / 255.0
    red, green, blue = arr[..., 0], arr[..., 1], arr[..., 2]

    gray = np.asarray(small.convert("L")).astype("float32") / 255.0
    edges = np.asarray(small.convert("L").filter(ImageFilter.FIND_EDGES)).astype("float32") / 255.0
    stat = ImageStat.Stat(small)

    redness = np.mean(np.maximum(red - ((green + blue) / 2), 0))
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    saturation_proxy = float(np.mean(np.max(arr, axis=2) - np.min(arr, axis=2)))
    texture = float(np.mean(edges))
    channel_spread = float(np.std(stat.mean) / 255.0)

    return {
        "brightness": brightness,
        "contrast": contrast,
        "redness": float(redness),
        "saturation": saturation_proxy,
        "texture": texture,
        "channel_spread": channel_spread,
    }


def _predict_skin_type(features: dict[str, float]) -> Prediction:
    dryness_score = (
        _normalise_score(features["brightness"], 0.45, 0.78) * 0.45
        + _normalise_score(features["texture"], 0.05, 0.18) * 0.35
        + (1 - _normalise_score(features["saturation"], 0.05, 0.25)) * 0.20
    )
    oily_score = (
        _normalise_score(features["brightness"], 0.55, 0.88) * 0.35
        + (1 - _normalise_score(features["texture"], 0.08, 0.22)) * 0.25
        + _normalise_score(features["contrast"], 0.10, 0.24) * 0.40
    )
    sensitive_score = (
        _normalise_score(features["redness"], 0.03, 0.16) * 0.65
        + _normalise_score(features["channel_spread"], 0.03, 0.16) * 0.35
    )
    combination_score = 1 - abs(oily_score - dryness_score)
    scores = {
        "dry": dryness_score,
        "oily": oily_score,
        "combination": combination_score * 0.75,
        "sensitive": sensitive_score,
    }
    label = max(scores, key=scores.get)
    confidence = 0.50 + min(scores[label], 1.0) * 0.45
    if label not in SKIN_TYPES:
        label = "combination"
    return Prediction(label=label, confidence=round(confidence, 2))


@lru_cache(maxsize=2)
def _load_pretrained_skin_type_model(model_id: str):
    """Load a Hugging Face image-classification model lazily."""

    try:
        from transformers import AutoImageProcessor, AutoModelForImageClassification
    except ImportError as exc:
        raise RuntimeError(f"install transformers to enable pretrained image analysis: {exc}") from exc

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id)
    model.eval()
    return processor, model


def _predict_skin_type_pretrained(
    img: Image.Image,
    model_id: str = PRETRAINED_SKIN_TYPE_MODEL_ID,
) -> tuple[Prediction, str]:
    """Predict skin type with a pretrained Hugging Face classifier."""

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("install torch to enable pretrained image analysis") from exc

    processor, model = _load_pretrained_skin_type_model(model_id)
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=-1)[0]
    predicted_idx = int(probabilities.argmax().item())
    confidence = float(probabilities[predicted_idx].item())
    raw_label = str(model.config.id2label.get(predicted_idx, predicted_idx)).lower()
    note = (
        f"Pretrained skin type model '{model_id}' predicted raw label "
        f"'{raw_label}'"
    )
    return Prediction(label=raw_label, confidence=round(confidence, 2)), note


def _predict_concerns(features: dict[str, float]) -> dict[str, float]:
    acne = (
        _normalise_score(features["redness"], 0.04, 0.14) * 0.45
        + _normalise_score(features["texture"], 0.06, 0.20) * 0.35
        + _normalise_score(features["contrast"], 0.09, 0.22) * 0.20
    )
    redness = (
        _normalise_score(features["redness"], 0.025, 0.14) * 0.75
        + _normalise_score(features["channel_spread"], 0.03, 0.14) * 0.25
    )
    pores = (
        _normalise_score(features["texture"], 0.07, 0.22) * 0.55
        + _normalise_score(features["contrast"], 0.08, 0.22) * 0.30
        + _normalise_score(features["brightness"], 0.50, 0.85) * 0.15
    )
    raw = {"acne": acne, "redness": redness, "pores": pores}
    return {key: round(float(np.clip(raw[key], 0.02, 0.98)), 2) for key in CONCERNS}


def _predict_acne_severity(concerns: dict[str, float]) -> Prediction:
    """Map the acne concern score to ACNE04-style severity labels for demo display."""

    acne_score = concerns.get("acne", 0.0)
    if acne_score < 0.25:
        label = "grade_0"
        low, high = 0.0, 0.25
    elif acne_score < 0.50:
        label = "grade_1"
        low, high = 0.25, 0.50
    elif acne_score < 0.75:
        label = "grade_2"
        low, high = 0.50, 0.75
    else:
        label = "grade_3"
        low, high = 0.75, 1.0

    boundary_margin = min(acne_score - low, high - acne_score) / max(high - low, 1e-6)
    confidence = 0.58 + float(np.clip(boundary_margin, 0.0, 0.5)) * 0.68
    return Prediction(label=label, confidence=round(confidence, 2))


def _quality_flags(img: Image.Image, features: dict[str, float]) -> list[str]:
    flags: list[str] = []
    width, height = img.size
    if min(width, height) < 256:
        flags.append("Low image resolution may reduce reliability.")
    if features["brightness"] < 0.22:
        flags.append("Image appears underexposed; use natural light for a better assessment.")
    if features["brightness"] > 0.90:
        flags.append("Image appears overexposed; avoid direct flash or strong backlight.")
    if features["contrast"] < 0.04:
        flags.append("Image has low contrast; retaking the photo may improve analysis.")
    return flags


def analyze_skin_image(
    image: str | Path | BinaryIO | Image.Image,
    backend: str = "heuristic",
    pretrained_model_id: str = PRETRAINED_SKIN_TYPE_MODEL_ID,
) -> SkinAnalysisResult:
    """Analyze a skin image and return demo-ready predictions.

    The default heuristic backend is a reproducible baseline. The optional pretrained backend
    uses a public skin-type classifier for the auxiliary skin-type hint only, while acne
    severity and concern scores remain conservative heuristic estimates for local demo use.
    """

    img = _load_image(image)
    features = _image_features(img)
    selected_backend = backend
    skin_type = _predict_skin_type(features)
    concerns = _predict_concerns(features)
    acne_severity = _predict_acne_severity(concerns)
    flags = _quality_flags(img, features)
    notes = [
        "Demo heuristic based on color, texture, and contrast features.",
        "Acne severity uses ACNE04-style grade labels for display, but local demo inference remains heuristic.",
        "Concern scores and skin-type hints should not be interpreted as diagnosis.",
    ]

    if backend == "pretrained_skin_type":
        try:
            skin_type, model_note = _predict_skin_type_pretrained(img, pretrained_model_id)
            notes.insert(0, model_note)
            notes.append("Pretrained backend currently replaces skin type only.")
        except RuntimeError as exc:
            selected_backend = "heuristic_fallback"
            notes.insert(0, f"Pretrained backend unavailable: {exc}. Fell back to heuristic.")
    elif backend != "heuristic":
        selected_backend = "heuristic_fallback"
        notes.insert(0, f"Unknown backend '{backend}'. Fell back to heuristic.")

    return SkinAnalysisResult(
        skin_type=skin_type,
        acne_severity=acne_severity,
        concerns=concerns,
        quality_flags=flags,
        notes=notes,
        backend=selected_backend,
    )

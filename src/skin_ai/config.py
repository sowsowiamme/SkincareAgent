"""Central configuration for the thesis demo."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

SKIN_TYPES = ("dry", "oily", "combination", "sensitive")
CONCERNS = ("acne", "redness", "pores")

DISCLAIMER = (
    "This system is a non-diagnostic educational tool for aesthetic skincare support. "
    "It does not replace a dermatologist, physician, or licensed aesthetic practitioner."
)

DEFAULT_MODEL_NAME = "efficientnet_b0"

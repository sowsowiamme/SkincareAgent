from PIL import Image

from skin_ai import image_analysis
from skin_ai.image_analysis import Prediction, analyze_skin_image


def test_heuristic_backend_is_default() -> None:
    image = Image.new("RGB", (320, 320), color=(210, 170, 160))

    analysis = analyze_skin_image(image)

    assert analysis.backend == "heuristic"
    assert analysis.skin_type.label in {"dry", "oily", "combination", "sensitive"}
    assert analysis.acne_severity.label in {"grade_0", "grade_1", "grade_2", "grade_3"}
    assert analysis.concerns


def test_pretrained_backend_can_replace_skin_type(monkeypatch) -> None:
    image = Image.new("RGB", (320, 320), color=(210, 170, 160))

    def fake_predictor(*args, **kwargs):
        return Prediction(label="dry", confidence=0.91), "fake pretrained model note"

    monkeypatch.setattr(image_analysis, "_predict_skin_type_pretrained", fake_predictor)

    analysis = analyze_skin_image(image, backend="pretrained_skin_type")

    assert analysis.backend == "pretrained_skin_type"
    assert analysis.skin_type == Prediction(label="dry", confidence=0.91)
    assert "fake pretrained model note" in analysis.notes


def test_unknown_backend_falls_back_to_heuristic() -> None:
    image = Image.new("RGB", (320, 320), color=(210, 170, 160))

    analysis = analyze_skin_image(image, backend="does_not_exist")

    assert analysis.backend == "heuristic_fallback"
    assert "Unknown backend" in analysis.notes[0]

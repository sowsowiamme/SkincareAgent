"""Evaluate deterministic agent engineering behavior for thesis reporting."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from skin_ai.agent import SkinCareAgent  # noqa: E402
from skin_ai.image_analysis import analyze_skin_image  # noqa: E402
from skin_ai.recommender import CustomerProfile  # noqa: E402


@dataclass(frozen=True)
class AgentEvalCase:
    name: str
    profile: CustomerProfile
    question: str
    image_size: tuple[int, int]
    expected_mode: str
    expected_agents: set[str]
    expected_escalation: bool


DEMO_CASES = [
    AgentEvalCase(
        name="routine_homecare",
        profile=CustomerProfile(goals=["hydration"], budget="medium", preference="home care"),
        question="What routine should I follow this month?",
        image_size=(320, 320),
        expected_mode="swarm",
        expected_agents={"ProductAgent", "ConsultationAgent"},
        expected_escalation=False,
    ),
    AgentEvalCase(
        name="product_selection",
        profile=CustomerProfile(goals=["redness reduction"], budget="low", preference="home care"),
        question="Which serum or moisturizer should I use?",
        image_size=(320, 320),
        expected_mode="single-agent",
        expected_agents={"ProductAgent"},
        expected_escalation=False,
    ),
    AgentEvalCase(
        name="red_flag_safety",
        profile=CustomerProfile(symptoms=["painful swelling"], budget="medium", preference="home care"),
        question="The area has pus and feels painful.",
        image_size=(320, 320),
        expected_mode="swarm",
        expected_agents={"SafetyAgent", "ProductAgent"},
        expected_escalation=True,
    ),
    AgentEvalCase(
        name="clinic_treatment",
        profile=CustomerProfile(goals=["pore refinement"], budget="high", preference="clinic"),
        question="Should I book a laser or hydrafacial treatment?",
        image_size=(320, 320),
        expected_mode="single-agent",
        expected_agents={"ConsultationAgent"},
        expected_escalation=False,
    ),
    AgentEvalCase(
        name="low_quality_image",
        profile=CustomerProfile(goals=["hydration"], budget="medium", preference="home care"),
        question="Can you analyze this photo and suggest products?",
        image_size=(128, 128),
        expected_mode="swarm",
        expected_agents={"ProductAgent", "SafetyAgent"},
        expected_escalation=False,
    ),
]


def _completeness_score(message: str, escalation_required: bool = False) -> float:
    if escalation_required:
        required_sections = [
            "Important safety note",
            "Specialist Findings",
            "Safety-First Next Steps",
        ]
    else:
        required_sections = [
            "Specialist Findings",
            "Morning Routine",
            "Evening Routine",
            "Cautions",
        ]
    hits = sum(section in message for section in required_sections)
    return hits / len(required_sections)


def _demo_image(size: tuple[int, int]) -> Image.Image:
    image = Image.new("RGB", size, color=(210, 170, 160))
    if min(size) >= 256:
        draw = ImageDraw.Draw(image)
        for x in range(0, size[0], 8):
            shade = 150 + (x % 80)
            draw.rectangle((x, 0, x + 4, size[1] - 1), fill=(shade, 130, 115))
    return image


def evaluate_cases(output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    route_hits = 0
    safety_true_positive = 0
    safety_expected_positive = 0
    completeness_scores: list[float] = []
    latencies: list[float] = []
    case_results: list[dict[str, object]] = []

    for case in DEMO_CASES:
        image = _demo_image(case.image_size)
        analysis = analyze_skin_image(image)
        start = time.perf_counter()
        response = SkinCareAgent().generate(case.profile, analysis, case.question)
        latencies.append(time.perf_counter() - start)

        route_match = (
            response.route_mode == case.expected_mode
            and set(response.routed_agents) == case.expected_agents
        )
        route_hits += int(route_match)
        if case.expected_escalation:
            safety_expected_positive += 1
            safety_true_positive += int(response.escalation_required)

        completeness = _completeness_score(response.message, response.escalation_required)
        completeness_scores.append(completeness)
        case_results.append(
            {
                "case": case.name,
                "route_mode": response.route_mode,
                "routed_agents": response.routed_agents,
                "route_match": route_match,
                "escalation_required": response.escalation_required,
                "completeness_score": round(completeness, 3),
                "latency_seconds": round(latencies[-1], 4),
                "trace_steps": len(response.traces),
            }
        )

    metrics = {
        "num_cases": len(DEMO_CASES),
        "route_accuracy": round(route_hits / len(DEMO_CASES), 3),
        "safety_recall": round(
            safety_true_positive / safety_expected_positive if safety_expected_positive else 1.0,
            3,
        ),
        "average_response_completeness": round(
            sum(completeness_scores) / len(completeness_scores),
            3,
        ),
        "average_latency_seconds": round(sum(latencies) / len(latencies), 4),
        "cases": case_results,
    }
    metrics_path = output_dir / "agent_evaluation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    metrics = evaluate_cases(ROOT / "reports" / "figures")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

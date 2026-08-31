from PIL import Image

from skin_ai.agent import SkinCareAgent
from skin_ai.image_analysis import analyze_skin_image
from skin_ai.recommender import CustomerProfile, build_recommendation_plan


def test_recommendation_plan_contains_routines() -> None:
    image = Image.new("RGB", (320, 320), color=(210, 170, 160))
    analysis = analyze_skin_image(image)
    profile = CustomerProfile(goals=["hydration"], budget="medium")

    plan = build_recommendation_plan(profile, analysis)

    assert plan.morning_routine
    assert plan.evening_routine
    assert "skin" in plan.summary.lower()


def test_agent_escalates_red_flags() -> None:
    image = Image.new("RGB", (320, 320), color=(210, 170, 160))
    analysis = analyze_skin_image(image)
    profile = CustomerProfile(symptoms=["painful swelling"], budget="medium")

    response = SkinCareAgent().generate(profile, analysis)

    assert response.escalation_required
    assert "professional assessment" in response.message.lower() or "clinician" in response.message.lower()

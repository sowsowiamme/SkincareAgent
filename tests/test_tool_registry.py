from PIL import Image

from skin_ai.image_analysis import analyze_skin_image
from skin_ai.recommender import CustomerProfile
from skin_ai.skills import SkillResult, default_tool_registry


def test_tool_registry_lists_registered_tools() -> None:
    registry = default_tool_registry()

    assert "recommend_routine" in registry.names()
    assert "product_match" in registry.names()
    assert "risk_assessment" in registry.names()


def test_tool_registry_executes_skill_by_name() -> None:
    registry = default_tool_registry()
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")
    analysis = analyze_skin_image(Image.new("RGB", (320, 320), color=(210, 170, 160)))

    result = registry.call("recommend_routine", profile, analysis)

    assert isinstance(result, SkillResult)
    assert result.name == "recommend_routine"
    assert result.payload.morning_routine
    assert result.evidence["morning_step_count"] == len(result.payload.morning_routine)

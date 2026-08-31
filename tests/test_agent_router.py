from PIL import Image, ImageDraw

from skin_ai.agent import ConsultationAgent, SkinCareAgent
from skin_ai.constraints import load_constraints
from skin_ai.image_analysis import analyze_skin_image
from skin_ai.recommender import CustomerProfile
from skin_ai.router import route_question
from skin_ai.skills import default_tool_registry
from skin_ai.swarm import SharedContext


def _analysis():
    image = Image.new("RGB", (320, 320), color=(210, 170, 160))
    draw = ImageDraw.Draw(image)
    for x in range(0, 320, 8):
        shade = 150 + (x % 80)
        draw.rectangle((x, 0, x + 4, 319), fill=(shade, 130, 115))
    return analyze_skin_image(image)


def test_product_question_routes_to_product_agent() -> None:
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")
    decision = route_question(profile, _analysis(), "Which serum or moisturizer should I use?")

    assert decision.mode == "single-agent"
    assert decision.agents == ["ProductAgent"]
    assert decision.confidence > 0.70


def test_routine_question_uses_swarm_for_consultation_and_product() -> None:
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")
    decision = route_question(profile, _analysis(), "What routine should I follow this month?")

    assert decision.mode == "swarm"
    assert decision.agents == ["ProductAgent", "ConsultationAgent"]


def test_pregnancy_question_routes_to_safety_agent() -> None:
    profile = CustomerProfile(goals=["oil control"], budget="medium", preference="home care")
    decision = route_question(
        profile,
        _analysis(),
        "I am pregnant, what products can I use to control oiliness?",
    )

    assert "SafetyAgent" in decision.agents
    assert "red-flag safety signal" in decision.reasons
    assert decision.confidence > 0.80


def test_routing_confidence_increases_with_explicit_signals() -> None:
    baseline = route_question(CustomerProfile(preference="home care"), _analysis(), "")
    explicit = route_question(
        CustomerProfile(preference="home care"),
        _analysis(),
        "I am pregnant and need a serum for acne.",
    )

    assert explicit.confidence > baseline.confidence


def test_pregnancy_response_uses_safety_first_guidance() -> None:
    profile = CustomerProfile(goals=["oil control"], budget="medium", preference="home care")
    response = SkinCareAgent().generate(
        profile,
        _analysis(),
        "I am pregnant, what products can I use to control oiliness?",
    )

    assert response.escalation_required
    assert "Safety-First Next Steps" in response.message
    assert "Morning Routine" not in response.message
    assert "Evening Routine" not in response.message


def test_agent_response_exposes_route_and_trace() -> None:
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")
    response = SkinCareAgent().generate(
        profile,
        _analysis(),
        "What routine should I follow this month?",
    )

    assert response.route_mode == "swarm"
    assert response.routed_agents
    assert response.traces
    assert response.route_reasons


def test_swarm_response_records_agent_contributions() -> None:
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")
    response = SkinCareAgent(max_workers=2).generate(
        profile,
        _analysis(),
        "What routine should I follow this month?",
    )

    assert response.routed_agents == ["ProductAgent", "ConsultationAgent"]
    assert "ProductAgent" in response.swarm_contributions
    assert "ConsultationAgent" in response.swarm_contributions


def test_worker_process_subtask_records_contribution_on_existing_subtask() -> None:
    shared_context = SharedContext(question="What routine should I follow?")
    subtask = shared_context.assign_subtask(
        "ConsultationAgent",
        "consultation",
        "Build a structured skincare routine and follow-up plan.",
    )
    agent = ConsultationAgent(load_constraints(), default_tool_registry())
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")

    agent.process_subtask(
        subtask,
        profile,
        _analysis(),
        "What routine should I follow this month?",
        shared_context=shared_context,
    )

    assert list(shared_context.subtasks) == [subtask.subtask_id]
    contribution = shared_context.agent_contributions["ConsultationAgent"][0]
    assert contribution.subtask_id == subtask.subtask_id

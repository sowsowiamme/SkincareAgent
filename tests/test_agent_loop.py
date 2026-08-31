import json
from typing import Any

from PIL import Image, ImageDraw

from skin_ai.agent import ConsultationAgent
from skin_ai.constraints import load_constraints
from skin_ai.image_analysis import analyze_skin_image
from skin_ai.llm import LLMResponse, LLMToolCall, LLMUnavailable
from skin_ai.recommender import CustomerProfile
from skin_ai.skills import default_tool_registry


class FakeToolCallingLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.seen_tools: list[dict[str, Any]] = []
        self.seen_messages: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
    ) -> LLMResponse:
        self.calls += 1
        self.seen_tools = tools or []
        self.seen_messages.append([dict(message) for message in messages])
        if self.calls == 1:
            return LLMResponse(
                content="I should generate a routine before summarizing.",
                tool_calls=[
                    LLMToolCall(
                        id="call_1",
                        name="recommend_routine",
                        arguments={},
                    )
                ],
            )
        return LLMResponse(content="Final consultation summary from the LLM loop.")


class FakeDirectAnswerLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.seen_messages: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
    ) -> LLMResponse:
        self.calls += 1
        self.seen_messages.append([dict(message) for message in messages])
        if self.calls == 1:
            return LLMResponse(content="Direct answer before tool use.")
        return LLMResponse(content="Final summary after required tool observation.")


class FakeUnavailableLLM:
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
    ) -> LLMResponse:
        raise LLMUnavailable("simulated LLM outage")


def _analysis():
    image = Image.new("RGB", (320, 320), color=(210, 170, 160))
    draw = ImageDraw.Draw(image)
    for x in range(0, 320, 8):
        shade = 150 + (x % 80)
        draw.rectangle((x, 0, x + 4, 319), fill=(shade, 130, 115))
    return analyze_skin_image(image)


def test_dynamic_agent_loop_executes_registry_tool() -> None:
    fake_llm = FakeToolCallingLLM()
    agent = ConsultationAgent(load_constraints(), default_tool_registry(), fake_llm)
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")

    result = agent.run(
        profile,
        _analysis(),
        "What routine should I follow this month?",
    )

    assert fake_llm.calls == 2
    assert any(
        tool["function"]["name"] == "recommend_routine"
        for tool in fake_llm.seen_tools
    )
    assert result.final == "Final consultation summary from the LLM loop."
    assert result.steps[0].action == "recommend_routine"
    assert result.skill_results[0].name == "recommend_routine"
    assert result.skill_results[0].evidence["morning_step_count"] > 0
    assert result.plan is not None
    assert result.plan.required_tool_name == "recommend_routine"

    first_call_context = json.loads(fake_llm.seen_messages[0][1]["content"])
    assert first_call_context["execution_plan"]["required_tool_name"] == "recommend_routine"
    assert "recommend_routine" in first_call_context["execution_plan"]["allowed_tools"]

    second_call_messages = fake_llm.seen_messages[1]
    tool_message = next(message for message in second_call_messages if message["role"] == "tool")
    tool_payload = json.loads(tool_message["content"])
    assert tool_payload["payload_type"] == "RecommendationPlan"
    assert tool_payload["evidence"]["skin_type"]
    assert tool_payload["evidence"]["morning_step_count"] > 0
    assert tool_payload["payload"]["morning_routine"]
    assert tool_payload["payload"]["evening_routine"]
    synthesis_message = second_call_messages[-1]
    synthesis_payload = json.loads(synthesis_message["content"])
    assert synthesis_payload["instruction"].startswith("Generate the final specialist summary")
    assert synthesis_payload["tool_evidence"][0]["tool"] == "recommend_routine"


def test_dynamic_agent_loop_runs_required_tool_before_final_answer() -> None:
    fake_llm = FakeDirectAnswerLLM()
    agent = ConsultationAgent(load_constraints(), default_tool_registry(), fake_llm)
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")

    result = agent.run(
        profile,
        _analysis(),
        "Can you suggest a routine?",
    )

    assert fake_llm.calls == 2
    assert result.final == "Final summary after required tool observation."
    assert result.steps[0].action == "recommend_routine"
    assert result.skill_results[0].name == "recommend_routine"
    assert result.plan is not None

    second_call_messages = fake_llm.seen_messages[1]
    assert any(message["role"] == "tool" for message in second_call_messages)
    synthesis_payload = json.loads(second_call_messages[-1]["content"])
    assert synthesis_payload["tool_evidence"][0]["evidence"]["morning_step_count"] > 0


def test_dynamic_agent_loop_falls_back_when_llm_unavailable() -> None:
    agent = ConsultationAgent(load_constraints(), default_tool_registry(), FakeUnavailableLLM())
    profile = CustomerProfile(goals=["hydration"], budget="medium", preference="home care")

    result = agent.run(
        profile,
        _analysis(),
        "Can you suggest a routine?",
    )

    assert result.final.startswith("Consultation summary:")
    assert result.steps[0].action == "llm_fallback"
    assert "simulated LLM outage" in result.steps[0].observation
    assert any(step.action == "recommend_routine" for step in result.steps)
    assert any(skill.name == "recommend_routine" for skill in result.skill_results)

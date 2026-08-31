"""Dynamic LLM-driven agent loop with tool execution."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

from skin_ai.constraints import AgentConstraints, ConstraintViolation, validate_skill_call
from skin_ai.image_analysis import SkinAnalysisResult
from skin_ai.llm import LLMClient, LLMToolCall
from skin_ai.memory import MemoryContext
from skin_ai.recommender import CustomerProfile
from skin_ai.skills import SkillResult, ToolRegistry



@dataclass(frozen=True)
class LoopStep:
    agent: str
    thought: str
    action: str
    observation: str



@dataclass(frozen=True)
class LoopPlan:
    objective: str
    allowed_tools: list[str]
    required_tool_name: str | None
    evidence_needs: list[str]


@dataclass(frozen=True)
class AgentLoopResult:
    final: str
    steps: list[LoopStep] = field(default_factory=list)
    skill_results: list[SkillResult] = field(default_factory=list)
    plan: LoopPlan | None = None


class AgentLoop:
    """ReAct-style loop where an LLM selects tools and local code executes them."""

    def __init__(
        self,
        agent_name: str,
        task_goal: str,
        constraints: AgentConstraints,
        tool_registry: ToolRegistry,
        llm_client: LLMClient,
        max_iterations: int = 5,
        max_tool_calls: int = 2,
        required_tool_name: str | None = None,
    ) -> None:
        self.agent_name = agent_name
        self.task_goal = task_goal
        self.constraints = constraints
        self.tool_registry = tool_registry
        self.llm_client = llm_client
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.required_tool_name = required_tool_name
    

    def run(
        self,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str,
        memory_context: MemoryContext | None = None,
    ) -> AgentLoopResult:
        tools = self.tool_registry.llm_tools_for(self.agent_name, self.constraints.allowed_skills)
        plan = self._build_plan(tools)
        messages = self._initial_messages(profile, analysis, user_message, memory_context, plan)
        steps: list[LoopStep] = []
        skill_results: list[SkillResult] = []

        for _ in range(self.max_iterations):
            response = self.llm_client.chat(messages, tools=tools)
            if not response.tool_calls:
                if self.required_tool_name and not skill_results:
                    self._run_required_tool(
                        messages,
                        steps,
                        skill_results,
                        profile,
                        analysis,
                        user_message,
                    )
                    continue
                return AgentLoopResult(
                    final=response.content or self._summarize_observations(skill_results),
                    steps=steps,
                    skill_results=skill_results,
                    plan=plan,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content or "",
                    "tool_calls": [call.as_openai_tool_call() for call in response.tool_calls],
                }
            )
            for tool_call in response.tool_calls:
                if len(skill_results) >= self.max_tool_calls:
                    result = SkillResult(
                        tool_call.name,
                        "Tool call skipped because the agent reached its max_tool_calls limit.",
                        None,
                    )
                else:
                    result = self._execute_tool(tool_call, profile, analysis, user_message)
                skill_results.append(result)
                steps.append(
                    LoopStep(
                        agent=self.agent_name,
                        thought=response.content or f"LLM selected tool '{tool_call.name}'.",
                        action=tool_call.name,
                        observation=result.observation,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": self._tool_content(result),
                    }
                )
            messages.append(self._final_synthesis_message(skill_results))

        return AgentLoopResult(
            final=self._summarize_observations(skill_results),
            steps=steps,
            skill_results=skill_results,
            plan=plan,
        )

    def _run_required_tool(
        self,
        messages: list[dict[str, Any]],
        steps: list[LoopStep],
        skill_results: list[SkillResult],
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str,
    ) -> None:
        tool_call = LLMToolCall(
            id=f"required_{self.required_tool_name}",
            name=self.required_tool_name or "",
            arguments={},
        )
        result = self._execute_tool(tool_call, profile, analysis, user_message)
        skill_results.append(result)
        steps.append(
            LoopStep(
                agent=self.agent_name,
                thought=(
                    "The LLM returned a direct answer before using tools, so the "
                    f"required default tool '{tool_call.name}' was executed."
                ),
                action=tool_call.name,
                observation=result.observation,
            )
        )
        messages.append(
            {
                "role": "assistant",
                "content": "A required tool call was executed before final synthesis.",
                "tool_calls": [tool_call.as_openai_tool_call()],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "content": self._tool_content(result),
            }
        )
        messages.append(self._final_synthesis_message(skill_results))

    def _initial_messages(
        self,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str,
        memory_context: MemoryContext | None,
        plan: LoopPlan,
    ) -> list[dict[str, Any]]:
        allowed_tools = ", ".join(
            tool.name
            for tool in self.tool_registry.available_for(
                self.agent_name,
                self.constraints.allowed_skills,
            )
        )
        memory_text = memory_context.as_text() if memory_context is not None else "No memory context."
        system = (
            f"You are {self.agent_name}, a specialist worker agent in a skincare assistant. "
            f"Goal: {self.task_goal} Use only the available tools when tool evidence is needed. "
            "After enough observations, provide a concise final specialist summary. "
            "Do not diagnose medical disease."
        )
        context = {
            "user_message": user_message,
            "profile": {
                "age": profile.age,
                "goals": profile.goals,
                "symptoms": profile.symptoms,
                "duration": profile.duration,
                "allergies": profile.allergies,
                "pregnancy_or_medication": profile.pregnancy_or_medication,
                "current_routine": profile.current_routine,
                "budget": profile.budget,
                "preference": profile.preference,
                "free_text": profile.free_text,
            },
            "analysis": {
                "acne_severity": analysis.acne_severity.label,
                "acne_severity_confidence": analysis.acne_severity.confidence,
                "skin_type": analysis.skin_type.label,
                "skin_type_confidence": analysis.skin_type.confidence,
                "concerns": analysis.concerns,
                "top_concerns": analysis.top_concerns(),
                "quality_flags": analysis.quality_flags,
                "backend": analysis.backend,
            },
            "memory_context": memory_text,
            "available_tools": allowed_tools,
            "execution_plan": self._serializable_payload(plan),
        }
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ]

    def _build_plan(self, tools: list[dict[str, Any]]) -> LoopPlan:
        allowed_tools = [
            tool["function"]["name"]
            for tool in tools
            if "function" in tool and "name" in tool["function"]
        ]
        evidence_needs = [
            "Use tool observations as evidence before producing the specialist summary.",
            "Preserve safety cautions and uncertainty in the final specialist conclusion.",
        ]
        if self.required_tool_name:
            evidence_needs.append(f"Execute or incorporate evidence from '{self.required_tool_name}'.")
        return LoopPlan(
            objective=self.task_goal,
            allowed_tools=allowed_tools,
            required_tool_name=self.required_tool_name,
            evidence_needs=evidence_needs,
        )

    def _final_synthesis_message(self, skill_results: list[SkillResult]) -> dict[str, Any]:
        evidence = [
            {
                "tool": result.name,
                "observation": result.observation,
                "evidence": self._serializable_payload(result.evidence),
            }
            for result in skill_results
        ]
        content = {
            "instruction": (
                "Generate the final specialist summary for the coordinator. "
                "Base it only on the tool evidence below, keep it under 120 words, "
                "and do not write the full user-facing skincare plan."
            ),
            "tool_evidence": evidence,
        }
        return {"role": "user", "content": json.dumps(content, ensure_ascii=False)}

    def _execute_tool(
        self,
        tool_call: LLMToolCall,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str,
    ) -> SkillResult:
        try:
            validate_skill_call(self.agent_name, tool_call.name, self.constraints)
        except ConstraintViolation as exc:
            return SkillResult(tool_call.name, f"Tool rejected by constraints: {exc}", None)

        if tool_call.name == "build_profile":
            return self.tool_registry.call(tool_call.name, profile, user_message)
        if tool_call.name == "risk_assessment":
            return self.tool_registry.call(tool_call.name, profile, user_message)
        if tool_call.name == "recommend_routine":
            return self.tool_registry.call(tool_call.name, profile, analysis)
        if tool_call.name == "product_match":
            max_items = int(tool_call.arguments.get("max_items", 4))
            return self.tool_registry.call(tool_call.name, profile, analysis, max_items=max_items)
        if tool_call.name == "followup_question":
            return self.tool_registry.call(tool_call.name, profile, analysis)
        if tool_call.name == "research_note":
            return self.tool_registry.call(tool_call.name, analysis)
        return SkillResult(tool_call.name, f"Unknown tool '{tool_call.name}'.", None)

    def _tool_content(self, result: SkillResult) -> str:
        return json.dumps(
            {
                "name": result.name,
                "observation": result.observation,
                "evidence": self._serializable_payload(result.evidence),
                "payload_type": type(result.payload).__name__ if result.payload is not None else None,
                "payload": self._serializable_payload(result.payload),
            },
            ensure_ascii=False,
        )

    def _serializable_payload(self, value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if is_dataclass(value) and not isinstance(value, type):
            return self._serializable_payload(asdict(value))
        if isinstance(value, dict):
            return {
                str(key): self._serializable_payload(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            return [self._serializable_payload(item) for item in value]
        return str(value)

    def _summarize_observations(self, skill_results: list[SkillResult]) -> str:
        if not skill_results:
            return f"{self.agent_name} did not call any tools."
        observations = "; ".join(result.observation for result in skill_results)
        return f"{self.agent_name} completed tool-assisted analysis: {observations}"

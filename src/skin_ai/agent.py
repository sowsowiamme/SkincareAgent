"""Conversational agents for personalized aesthetic skincare guidance."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from skin_ai.agent_loop import AgentLoop, LoopPlan
from skin_ai.constraints import (
    AgentConstraints,
    load_constraints,
    repair_output,
    validate_skill_call,
)
from skin_ai.image_analysis import SkinAnalysisResult
from skin_ai.llm import LLMClient, LLMUnavailable, llm_client_from_env
from skin_ai.memory import MemoryContext, MemoryManager
from skin_ai.recommender import CustomerProfile, RecommendationPlan
from skin_ai.router import RouteDecision, route_question
from skin_ai.safety import SafetyAssessment, safety_prefix
from skin_ai.skills import SkillResult, ToolRegistry, default_tool_registry
from skin_ai.swarm import SharedContext, SubTask


@dataclass(frozen=True)
class AgentStep:
    agent: str
    thought: str
    action: str
    observation: str


@dataclass(frozen=True)
class AgentRunResult:
    agent_name: str
    final: str
    steps: list[AgentStep]
    skill_results: list[SkillResult]
    plan: LoopPlan | None = None


@dataclass
class AgentResponse:
    message: str
    plan: RecommendationPlan
    escalation_required: bool
    route_mode: str = "single-agent"
    routed_agents: list[str] = field(default_factory=list)
    route_reasons: list[str] = field(default_factory=list)
    traces: list[AgentStep] = field(default_factory=list)
    memory_summary: str = ""
    output_repaired: bool = False
    swarm_contributions: str = ""


AGENT_SUBTASK_SPECS = {
    "ConsultationAgent": (
        "consultation",
        "Build a structured skincare routine and follow-up plan.",
    ),
    "ProductAgent": (
        "product",
        "Match products or clinic options against the customer profile.",
    ),
    "SafetyAgent": (
        "safety",
        "Check red flags, cautious interpretation, and escalation needs.",
    ),
}






class BaseSpecialistAgent:
    name = "BaseSpecialistAgent"
    max_skill_calls = 2

    def __init__(
        self,
        constraints: AgentConstraints,
        tool_registry: ToolRegistry,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.constraints = constraints
        self.tool_registry = tool_registry
        self.llm_client = llm_client
        self.steps: list[AgentStep] = []
        self.skill_results: list[SkillResult] = []

    def _call(self, skill_name: str, thought: str, *args, **kwargs) -> SkillResult:
        validate_skill_call(self.name, skill_name, self.constraints)
        if len(self.skill_results) >= self.max_skill_calls:
            observation = "Skill call skipped because max_skill_calls=2 was reached."
            self.steps.append(AgentStep(self.name, thought, f"skip:{skill_name}", observation))
            return SkillResult(skill_name, observation, None)
        result = self.tool_registry.call(skill_name, *args, **kwargs)
        self.skill_results.append(result)
        self.steps.append(AgentStep(self.name, thought, skill_name, result.observation))
        return result

    def _publish_contribution(
        self,
        shared_context: SharedContext | None,
        subtask: SubTask | None,
        answer: str,
    ) -> None:
        if shared_context is None or subtask is None:
            return
        shared_context.add_contribution(
            self.name,
            subtask.subtask_id,
            {"answer": answer, "steps": [step.action for step in self.steps]},
        )

    def _run_dynamic_loop(
        self,
        subtask: SubTask | None,
        task_goal: str,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str,
        memory_context: MemoryContext | None,
        shared_context: SharedContext | None,
        required_tool_name: str,
    ) -> AgentRunResult | None:
        if self.llm_client is None:
            return None
        loop = AgentLoop(
            agent_name=self.name,
            task_goal=task_goal,
            constraints=self.constraints,
            tool_registry=self.tool_registry,
            llm_client=self.llm_client,
            max_tool_calls=self.max_skill_calls,
            required_tool_name=required_tool_name,
        )
        try:
            result = loop.run(profile, analysis, user_message, memory_context)
        except LLMUnavailable as exc:
            self.steps.append(
                AgentStep(
                    agent=self.name,
                    thought="The dynamic LLM loop was unavailable, so local deterministic fallback will be used.",
                    action="llm_fallback",
                    observation=str(exc),
                )
            )
            return None
        self.steps = [
            AgentStep(
                agent=step.agent,
                thought=step.thought,
                action=step.action,
                observation=step.observation,
            )
            for step in result.steps
        ]
        self.skill_results = result.skill_results
        self._publish_contribution(shared_context, subtask, result.final)
        return AgentRunResult(self.name, result.final, self.steps, self.skill_results, result.plan)

    def process_subtask(
        self,
        subtask: SubTask | None,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str = "",
        memory_context: MemoryContext | None = None,
        shared_context: SharedContext | None = None,
    ) -> AgentRunResult:
        return self.run(
            profile,
            analysis,
            user_message,
            memory_context,
            shared_context,
            subtask,
        )

    def run(
        self,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str = "",
        memory_context: MemoryContext | None = None,
        shared_context: SharedContext | None = None,
        subtask: SubTask | None = None,
    ) -> AgentRunResult:
        raise NotImplementedError


class ConsultationAgent(BaseSpecialistAgent):
    name = "ConsultationAgent"

    def run(
        self,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str = "",
        memory_context: MemoryContext | None = None,
        shared_context: SharedContext | None = None,
        subtask: SubTask | None = None,
    ) -> AgentRunResult:
        dynamic = self._run_dynamic_loop(
            subtask,
            "Build a structured skincare routine and follow-up plan.",
            profile,
            analysis,
            user_message,
            memory_context,
            shared_context,
            "recommend_routine",
        )
        if dynamic is not None:
            return dynamic
        routine = self._call(
            "recommend_routine",
            "The user needs a structured skincare plan from image and profile signals.",
            profile,
            analysis,
        )
        questions = self._call(
            "followup_question",
            "Missing context should be collected through targeted follow-up questions.",
            profile,
            analysis,
        )
        plan = routine.payload
        memory_note = ""
        if memory_context is not None and memory_context.summary.summary_text():
            memory_note = " Shared memory was considered for continuity."
        final = (
            f"Consultation summary: prioritize {analysis.acne_severity.label} acne severity and "
            f"{analysis.skin_type.label} skin-type support, "
            f"{len(plan.morning_routine)} morning steps, {len(plan.evening_routine)} evening steps, "
            f"and {len(questions.payload)} follow-up question(s).{memory_note}"
        )
        self._publish_contribution(
            shared_context,
            subtask,
            final,
        )
        return AgentRunResult(self.name, final, self.steps, self.skill_results)


class ProductAgent(BaseSpecialistAgent):
    name = "ProductAgent"

    def run(
        self,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str = "",
        memory_context: MemoryContext | None = None,
        shared_context: SharedContext | None = None,
        subtask: SubTask | None = None,
    ) -> AgentRunResult:
        dynamic = self._run_dynamic_loop(
            subtask,
            "Match products or clinic options against the customer profile.",
            profile,
            analysis,
            user_message,
            memory_context,
            shared_context,
            "product_match",
        )
        if dynamic is not None:
            return dynamic
        products = self._call(
            "product_match",
            "The user needs catalog-aware product or clinic suggestions.",
            profile,
            analysis,
        )
        notes = self._call(
            "research_note",
            "Product suggestions should include conservative educational context.",
            analysis,
        )
        memory_note = ""
        if memory_context is not None and memory_context.summary.disliked_products:
            memory_note = " Prior irritation history was considered."
        final = (
            f"Product summary: found {len(products.payload)} catalog match(es) and "
            f"{len(notes.payload)} educational note(s) for safe product selection.{memory_note}"
        )
        self._publish_contribution(
            shared_context,
            subtask,
            final,
        )
        return AgentRunResult(self.name, final, self.steps, self.skill_results)


class SafetyAgent(BaseSpecialistAgent):
    name = "SafetyAgent"

    def run(
        self,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str = "",
        memory_context: MemoryContext | None = None,
        shared_context: SharedContext | None = None,
        subtask: SubTask | None = None,
    ) -> AgentRunResult:
        dynamic = self._run_dynamic_loop(
            subtask,
            "Check red flags, cautious interpretation, and escalation needs.",
            profile,
            analysis,
            user_message,
            memory_context,
            shared_context,
            "risk_assessment",
        )
        if dynamic is not None:
            return dynamic
        safety = self._call(
            "risk_assessment",
            "Safety must be checked before cosmetic recommendations are followed.",
            profile,
            user_message,
        )
        self._call(
            "research_note",
            "Safety guidance should remain educational and non-diagnostic.",
            analysis,
        )
        assessment: SafetyAssessment = safety.payload
        prior_flags = memory_context.summary.safety_flags if memory_context is not None else []
        if assessment.escalation_required:
            final = f"Safety summary: escalation required for {len(assessment.red_flags)} red flag(s)."
        elif prior_flags:
            final = (
                "Safety summary: no new red-flag wording detected, but prior memory contains "
                f"{len(prior_flags)} safety-related flag(s)."
            )
        else:
            final = "Safety summary: no red-flag wording detected, but advice remains non-diagnostic."
        self._publish_contribution(
            shared_context,
            subtask,
            final,
        )
        return AgentRunResult(self.name, final, self.steps, self.skill_results)


class SkinCareAgent:
    """Facade coordinating skills, routing, memory, constraints, and specialist agents."""

    def __init__(
        self,
        memory: MemoryManager | None = None,
        constraints: AgentConstraints | None = None,
        tool_registry: ToolRegistry | None = None,
        llm_client: LLMClient | None = None,
        enable_llm: bool = False,
        max_workers: int = 3,
    ) -> None:
        self.memory = memory
        self.constraints = constraints or load_constraints()
        self.tool_registry = tool_registry or default_tool_registry()
        self.llm_client = llm_client
        if self.llm_client is None and enable_llm:
            self.llm_client = llm_client_from_env()
        self.max_workers = max(1, max_workers)

    def _agents(self) -> dict[str, BaseSpecialistAgent]:
        return {
            "ConsultationAgent": ConsultationAgent(
                self.constraints,
                self.tool_registry,
                self.llm_client,
            ),
            "ProductAgent": ProductAgent(
                self.constraints,
                self.tool_registry,
                self.llm_client,
            ),
            "SafetyAgent": SafetyAgent(
                self.constraints,
                self.tool_registry,
                self.llm_client,
            ),
        }

    def generate(
        self,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str = "",
    ) -> AgentResponse:
        memory_context = (
            self.memory.retrieve_context(user_message, profile, analysis)
            if self.memory is not None
            else None
        )
        memory_text = memory_context.as_text() if memory_context is not None else ""
        route = route_question(profile, analysis, user_message, memory_text)
        shared_context = SharedContext(question=user_message or "Generated skincare recommendation.")
        safety = self.tool_registry.call("risk_assessment", profile, user_message).payload
        plan = self.tool_registry.call("recommend_routine", profile, analysis).payload
        runs = self._run_specialists(
            route,
            profile,
            analysis,
            user_message,
            memory_context,
            shared_context,
        )
        traces = [step for run in runs for step in run.steps]

        message = self._compose_message(
            route,
            runs,
            safety,
            plan,
            user_message,
            memory_context,
            shared_context,
        )
        message, repaired = repair_output(message, safety, self.constraints)

        if self.memory is not None:
            safety_level = "red_flag" if safety.escalation_required else "none"
            self.memory.record_turn(
                user_message or "Generated skincare recommendation.",
                message,
                profile,
                analysis,
                safety_level=safety_level,
            )

        return AgentResponse(
            message=message,
            plan=plan,
            escalation_required=safety.escalation_required,
            route_mode=route.mode,
            routed_agents=route.agents,
            route_reasons=route.reasons,
            traces=traces,
            memory_summary=self.memory.summary if self.memory is not None else "",
            output_repaired=repaired,
            swarm_contributions=shared_context.contributions_markdown(),
        )

    def _run_specialists(
        self,
        route: RouteDecision,
        profile: CustomerProfile,
        analysis: SkinAnalysisResult,
        user_message: str,
        memory_context: MemoryContext | None,
        shared_context: SharedContext | None,
    ) -> list[AgentRunResult]:
        available = self._agents()
        selected_agents = [agent_name for agent_name in route.agents if agent_name in available]
        subtasks_by_agent = {
            agent_name: self._create_subtask(shared_context, agent_name)
            for agent_name in selected_agents
        }
        if len(selected_agents) <= 1:
            return [
                available[agent_name].process_subtask(
                    subtasks_by_agent[agent_name],
                    profile,
                    analysis,
                    user_message,
                    memory_context,
                    shared_context,
                )
                for agent_name in selected_agents
            ]

        max_workers = min(self.max_workers, len(selected_agents))
        results_by_agent: dict[str, AgentRunResult] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_agent = {
                executor.submit(
                    available[agent_name].process_subtask,
                    subtasks_by_agent[agent_name],
                    profile,
                    analysis,
                    user_message,
                    memory_context,
                    shared_context,
                ): agent_name
                for agent_name in selected_agents
            }
            for future in as_completed(future_to_agent):
                agent_name = future_to_agent[future]
                results_by_agent[agent_name] = future.result()

        return [
            results_by_agent[agent_name]
            for agent_name in selected_agents
            if agent_name in results_by_agent
        ]

    def _create_subtask(
        self,
        shared_context: SharedContext | None,
        agent_name: str,
    ) -> SubTask | None:
        if shared_context is None:
            return None
        task_type, description = AGENT_SUBTASK_SPECS.get(
            agent_name,
            ("general", f"Run {agent_name} for the current request."),
        )
        return shared_context.assign_subtask(agent_name, task_type, description)

    def _compose_message(
        self,
        route: RouteDecision,
        runs: list[AgentRunResult],
        safety: SafetyAssessment,
        plan: RecommendationPlan,
        user_message: str,
        memory_context: MemoryContext | None = None,
        shared_context: SharedContext | None = None,
    ) -> str:
        greeting = (
            "Based on your image analysis and answers, I can suggest a cautious aesthetic "
            "skincare plan. The image result should be interpreted as supportive evidence, "
            "not a diagnosis."
        )
        if user_message.strip():
            greeting += f'\n\nYou asked: "{user_message.strip()}"'

        specialist_summary = "### Specialist Findings\n" + "\n".join(
            f"- {run.agent_name}: {self._brief_finding(run.final)}" for run in runs
        )
        direct_answer = self._direct_answer(user_message, memory_context)
        memory_section = ""
        if memory_context is not None:
            memory_section = f"### Memory Context\n{memory_context.as_response_markdown()}"
        sections = [
            safety_prefix(safety),
            greeting,
        ]
        if direct_answer:
            sections.append(direct_answer)
        sections.append(specialist_summary)
        if safety.escalation_required:
            sections.append(self._safety_first_guidance())
            if memory_section:
                sections.append(memory_section)
            return "\n\n".join(sections)

        sections.append(plan.as_markdown())
        if memory_section:
            sections.append(memory_section)
        return "\n\n".join(sections)

    def _safety_first_guidance(self) -> str:
        return "\n".join(
            [
                "### Safety-First Next Steps",
                "- Please confirm suitable products or active ingredients with a dermatologist, clinician, or qualified pregnancy-care professional.",
                "- Until then, avoid starting strong actives such as retinoids, strong acids, or intensive peeling treatments.",
                "- Keep the routine minimal: gentle cleanser, bland fragrance-free moisturizer, and broad-spectrum sunscreen.",
                "- Bring current product names or ingredient lists to the professional consultation.",
            ]
        )

    def _direct_answer(
        self,
        user_message: str,
        memory_context: MemoryContext | None,
    ) -> str:
        text = user_message.lower()
        product_terms = ("serum", "moisturizer", "product", "cream", "toner")
        use_terms = ("can i use", "should i use", "which", "what product")
        if not any(term in text for term in product_terms):
            return ""
        if not any(term in text for term in use_terms):
            return ""

        disliked_products = (
            memory_context.summary.disliked_products
            if memory_context is not None
            else []
        )
        allergies = memory_context.summary.allergies if memory_context is not None else []
        lines = [
            "### Direct Answer",
            "- I cannot confirm a specific serum without the ingredient list, but it should be used cautiously.",
        ]
        if disliked_products or allergies:
            lines.append(
                "- Because prior memory suggests irritation or sensitivity, choose a fragrance-free product and avoid parfum/fragrance or essential oils."
            )
        lines.extend(
            [
                "- Patch test first and introduce only one new product at a time.",
                "- Pause the product if stinging, burning, swelling, or worsening redness occurs.",
                "- Share the serum name or ingredient list for a more specific product check.",
            ]
        )
        return "\n".join(lines)

    def _brief_finding(self, final: str, max_chars: int = 260) -> str:
        text = " ".join(final.split())
        if len(text) <= max_chars:
            return text
        return f"{text[: max_chars - 3].rstrip()}..."

    def next_questions(self, profile: CustomerProfile, analysis: SkinAnalysisResult) -> list[str]:
        return self.tool_registry.call("followup_question", profile, analysis).payload

    async def synthesize_results_async(
        self,
        question: str,
        shared_context: SharedContext,
        timeout_occurred: bool = False,
    ) -> str:
        """Async-ready hook for future LLM-based LeadAgent synthesis."""

        if not shared_context.agent_contributions:
            return "No agent contributions were recorded."
        timeout_note = " A timeout occurred during worker execution." if timeout_occurred else ""
        return (
            f"Question: {question}\n\n"
            f"Agent contributions:\n{shared_context.contributions_markdown()}"
            f"{timeout_note}"
        )

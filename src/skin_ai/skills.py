"""Reusable skills for the skincare multi-agent workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from skin_ai.image_analysis import SkinAnalysisResult
from skin_ai.recommender import (
    CustomerProfile,
    build_recommendation_plan,
    recommend_products,
)
from skin_ai.safety import assess_safety


@dataclass(frozen=True)
class SkillResult:
    """Structured result returned by every skill call."""

    name: str
    observation: str
    payload: Any
    evidence: dict[str, Any] = field(default_factory=dict)



@dataclass(frozen=True)
class ToolSpec:
    """Metadata and callable target for an executable agent tool."""

    name: str
    description: str
    handler: Callable[..., SkillResult]
    parameters_schema: dict[str, Any] | None = None


class ToolRegistry:
    """Central registry used by agents to resolve and execute tools by name."""

    def __init__(self, tools: dict[str, ToolSpec]) -> None:
        self._tools = tools

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"Unknown tool '{name}'.")
        return self._tools[name]

    def call(self, name: str, *args: Any, **kwargs: Any) -> SkillResult:
        tool = self.get(name)
        return tool.handler(*args, **kwargs)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def available_for(self, agent_name: str, allowed_skills: dict[str, set[str]]) -> list[ToolSpec]:
        allowed = allowed_skills.get(agent_name, set())
        return [self._tools[name] for name in sorted(allowed) if name in self._tools]

    def llm_tools_for(self, agent_name: str, allowed_skills: dict[str, set[str]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters_schema or {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            }
            for tool in self.available_for(agent_name, allowed_skills)
        ]


def build_profile_skill(profile: CustomerProfile, user_message: str = "") -> SkillResult:
    """Normalize customer profile fields for downstream agents."""

    normalized = CustomerProfile(
        age=profile.age,
        goals=[goal.strip().lower() for goal in profile.goals if goal.strip()],
        symptoms=[symptom.strip().lower() for symptom in profile.symptoms if symptom.strip()],
        duration=profile.duration.strip(),
        allergies=profile.allergies.strip(),
        pregnancy_or_medication=profile.pregnancy_or_medication.strip(),
        current_routine=profile.current_routine.strip(),
        budget=profile.budget.strip().lower() or "medium",
        preference=profile.preference.strip().lower() or "home care",
        free_text=profile.free_text.strip(),
    )
    observation = (
        f"Profile normalized with {len(normalized.goals)} goals, "
        f"{len(normalized.symptoms)} symptoms, and question length {len(user_message.strip())}."
    )
    evidence = {
        "profile_fields": {
            "goals_count": len(normalized.goals),
            "symptoms_count": len(normalized.symptoms),
            "has_allergies": bool(normalized.allergies),
            "has_pregnancy_or_medication": bool(normalized.pregnancy_or_medication),
            "budget": normalized.budget,
            "preference": normalized.preference,
        },
        "user_question_length": len(user_message.strip()),
    }
    return SkillResult("build_profile", observation, normalized, evidence)


def risk_assessment_skill(profile: CustomerProfile, user_message: str = "") -> SkillResult:
    safety = assess_safety(profile, user_message)
    if safety.escalation_required:
        observation = f"Detected {len(safety.red_flags)} red-flag safety warning(s)."
    else:
        observation = "No red-flag safety terms detected."
    evidence = {
        "escalation_required": safety.escalation_required,
        "red_flag_count": len(safety.red_flags),
        "red_flags": safety.red_flags,
        "non_diagnostic_disclaimer_required": True,
    }
    return SkillResult("risk_assessment", observation, safety, evidence)


def recommend_routine_skill(
    profile: CustomerProfile,
    analysis: SkinAnalysisResult,
) -> SkillResult:
    plan = build_recommendation_plan(profile, analysis)
    observation = (
        f"Built routine for {analysis.acne_severity.label} acne severity and "
        f"{analysis.skin_type.label} skin-type support with "
        f"{len(analysis.top_concerns())} high-score concern(s)."
    )
    evidence = {
        "acne_severity": analysis.acne_severity.label,
        "acne_severity_confidence": analysis.acne_severity.confidence,
        "skin_type": analysis.skin_type.label,
        "skin_type_confidence": analysis.skin_type.confidence,
        "top_concerns": analysis.top_concerns(),
        "morning_step_count": len(plan.morning_routine),
        "evening_step_count": len(plan.evening_routine),
        "clinic_option_count": len(plan.clinic_options),
        "caution_count": len(plan.cautions),
        "quality_flags": analysis.quality_flags,
    }
    return SkillResult("recommend_routine", observation, plan, evidence)


def product_match_skill(
    profile: CustomerProfile,
    analysis: SkinAnalysisResult,
    max_items: int = 4,
) -> SkillResult:
    products = recommend_products(profile, analysis, max_items=max_items)
    observation = f"Matched {len(products)} catalog item(s) for budget '{profile.budget}'."
    evidence = {
        "budget": profile.budget,
        "preference": profile.preference,
        "acne_severity": analysis.acne_severity.label,
        "acne_severity_confidence": analysis.acne_severity.confidence,
        "skin_type": analysis.skin_type.label,
        "top_concerns": analysis.top_concerns(),
        "max_items": max_items,
        "matched_count": len(products),
        "matched_products": [
            {
                "name": product.get("name", ""),
                "category": product.get("category", ""),
                "reason": product.get("reason", ""),
            }
            for product in products
        ],
    }
    return SkillResult("product_match", observation, products, evidence)


def followup_question_skill(
    profile: CustomerProfile,
    analysis: SkinAnalysisResult,
) -> SkillResult:
    questions = [
        "How long have you noticed the main concern?",
        "Which product or treatment has helped or irritated your skin before?",
    ]
    top_concerns = analysis.top_concerns()
    if "redness" in top_concerns or analysis.skin_type.label == "sensitive":
        questions.append("Do you experience stinging, heat, or flushing after skincare products?")
    if "acne" in top_concerns:
        questions.append("Are breakouts mostly around the T-zone, cheeks, jawline, or mask area?")
    if not profile.current_routine.strip():
        questions.append("What cleanser, moisturizer, sunscreen, and active treatments do you use now?")
    evidence = {
        "question_count": len(questions),
        "top_concerns": top_concerns,
        "missing_current_routine": not bool(profile.current_routine.strip()),
        "questions": questions,
    }
    return SkillResult(
        "followup_question",
        f"Generated {len(questions)} follow-up question(s).",
        questions,
        evidence,
    )


def research_note_skill(analysis: SkinAnalysisResult) -> SkillResult:
    top_concerns = analysis.top_concerns()
    notes = [
        "Use broad-spectrum sunscreen daily because irritation and post-inflammatory marks can worsen with UV exposure.",
        "Introduce active ingredients gradually and avoid changing several products at the same time.",
    ]
    if "redness" in top_concerns or analysis.skin_type.label == "sensitive":
        notes.append("Barrier repair and fragrance-free products should be prioritized for redness-prone or sensitive skin.")
    if "acne" in top_concerns:
        notes.append("Acne-prone skin often benefits from non-comedogenic formulas and slow introduction of BHA or benzoyl peroxide.")
    if "pores" in top_concerns:
        notes.append("Visible pores and texture are usually managed with oil control, retinoid tolerance, and consistent cleansing.")
    evidence = {
        "note_count": len(notes),
        "top_concerns": top_concerns,
        "acne_severity": analysis.acne_severity.label,
        "skin_type": analysis.skin_type.label,
        "notes": notes,
    }
    return SkillResult("research_note", f"Prepared {len(notes)} educational note(s).", notes, evidence)


SkillCallable = Callable[..., SkillResult]


SKILL_REGISTRY: dict[str, SkillCallable] = {
    "build_profile": build_profile_skill,
    "risk_assessment": risk_assessment_skill,
    "recommend_routine": recommend_routine_skill,
    "product_match": product_match_skill,
    "followup_question": followup_question_skill,
    "research_note": research_note_skill,
}


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "build_profile": ToolSpec(
        name="build_profile",
        description="Normalize customer profile fields for downstream agents.",
        handler=build_profile_skill,
    ),
    "risk_assessment": ToolSpec(
        name="risk_assessment",
        description="Screen user inputs for red-flag safety signals.",
        handler=risk_assessment_skill,
    ),
    "recommend_routine": ToolSpec(
        name="recommend_routine",
        description="Generate a personalized morning and evening skincare routine.",
        handler=recommend_routine_skill,
    ),
    "product_match": ToolSpec(
        name="product_match",
        description="Match products or clinic services to the profile and analysis.",
        handler=product_match_skill,
        parameters_schema={
            "type": "object",
            "properties": {
                "max_items": {
                    "type": "integer",
                    "description": "Maximum number of catalog matches to return.",
                    "minimum": 1,
                    "maximum": 8,
                }
            },
            "additionalProperties": False,
        },
    ),
    "followup_question": ToolSpec(
        name="followup_question",
        description="Generate targeted follow-up questions for missing context.",
        handler=followup_question_skill,
    ),
    "research_note": ToolSpec(
        name="research_note",
        description="Provide conservative educational notes for visible concerns.",
        handler=research_note_skill,
    ),
}


def skill_names() -> list[str]:
    return sorted(SKILL_REGISTRY)


def default_tool_registry() -> ToolRegistry:
    return ToolRegistry(TOOL_REGISTRY)

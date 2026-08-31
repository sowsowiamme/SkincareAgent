"""Task routing for the skincare agent swarm."""

from __future__ import annotations

from dataclasses import dataclass

from skin_ai.image_analysis import SkinAnalysisResult
from skin_ai.recommender import CustomerProfile
from skin_ai.safety import assess_safety



@dataclass(frozen=True)
class RouteReason:
    mode: str
    agents: list[str]
    reasons: list[str]
    confidence: float

@dataclass(frozen=True)
class RouteDecision:
    """Routing decision used by the agent facade and evaluation script."""

    mode: str
    agents: list[str]
    reasons: list[str]
    confidence: float


PRODUCT_TERMS = {
    "product",
    "serum",
    "cleanser",
    "moisturizer",
    "sunscreen",
    "spf",
    "cream",
    "toner",
    "retinoid",
    "salicylic",
    "niacinamide",
}

CLINIC_TERMS = {
    "clinic",
    "laser",
    "peel",
    "facial",
    "hydrafacial",
    "led",
    "treatment",
    "procedure",
}

ROUTINE_TERMS = {
    "routine",
    "morning",
    "evening",
    "month",
    "week",
    "improve",
    "hydration",
    "acne",
    "redness",
    "pores",
    "sensitive",
}

MEMORY_SAFETY_TERMS = {
    "painful",
    "pus",
    "swelling",
    "infection",
    "bleeding",
    "burn",
    "fever",
    "pregnant",
    "pregnancy",
    "breastfeeding",
    "medication",
    "stinging",
}


def _contains_any(text: str, terms: set[str]) -> bool:
    return any(term in text for term in terms)


def _bounded_confidence(score: float) -> float:
    return round(min(max(score, 0.50), 0.97), 2)


def route_question(
    profile: CustomerProfile,
    analysis: SkinAnalysisResult,
    user_message: str = "",
    memory_context: str = "",
) -> RouteDecision:
    """Route a request to one specialist agent or a small deterministic swarm."""

    combined_text = " ".join(
        [
            user_message,
            memory_context,
            " ".join(profile.goals),
            " ".join(profile.symptoms),
            profile.allergies,
            profile.pregnancy_or_medication,
            profile.free_text,
            profile.preference,
        ]
    ).lower()
    routine_text = " ".join(
        [
            user_message,
            memory_context,
            " ".join(profile.symptoms),
            profile.free_text,
        ]
    ).lower()
    reasons: list[str] = []
    agents: list[str] = []
    confidence_score = 0.55

    safety = assess_safety(profile, user_message)
    if safety.escalation_required:
        agents.append("SafetyAgent")
        reasons.append("red-flag safety signal")
        confidence_score += 0.20
    elif _contains_any(memory_context.lower(), MEMORY_SAFETY_TERMS):
        agents.append("SafetyAgent")
        reasons.append("prior safety signal from memory")
        confidence_score += 0.12

    product_signal = _contains_any(combined_text, PRODUCT_TERMS)
    home_care_preference = profile.preference == "home care"
    if product_signal or home_care_preference:
        agents.append("ProductAgent")
        reasons.append("product or home-care request")
        if product_signal:
            confidence_score += 0.14
        if home_care_preference:
            confidence_score += 0.07

    clinic_signal = _contains_any(combined_text, CLINIC_TERMS)
    clinic_preference = profile.preference == "clinic"
    if clinic_signal or clinic_preference:
        agents.append("ConsultationAgent")
        reasons.append("clinic or treatment-planning request")
        if clinic_signal:
            confidence_score += 0.12
        if clinic_preference:
            confidence_score += 0.07

    routine_signal = _contains_any(routine_text, ROUTINE_TERMS)
    if routine_signal or not agents:
        agents.append("ConsultationAgent")
        reasons.append("routine and skincare guidance request")
        confidence_score += 0.12 if routine_signal else 0.05

    if analysis.quality_flags:
        agents.append("SafetyAgent")
        reasons.append("image quality requires cautious interpretation")
        confidence_score += 0.08

    deduped_agents = list(dict.fromkeys(agents))
    deduped_reasons = list(dict.fromkeys(reasons))
    mode = "swarm" if len(deduped_agents) > 1 else "single-agent"
    confidence_score += 0.04 if mode == "single-agent" else -0.03
    confidence = _bounded_confidence(confidence_score)
    return RouteDecision(
        mode=mode,
        agents=deduped_agents,
        reasons=deduped_reasons,
        confidence=confidence,
    )

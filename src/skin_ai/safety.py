"""Safety rules for non-diagnostic aesthetic dermatology guidance."""

from __future__ import annotations

from dataclasses import dataclass

from skin_ai.config import DISCLAIMER
from skin_ai.recommender import CustomerProfile


RED_FLAG_TERMS = {
    "bleeding": "Bleeding or non-healing lesions require medical assessment.",
    "infection": "Possible infection signs should be assessed by a clinician.",
    "pus": "Pus or spreading inflammation can indicate infection.",
    "painful": "Painful or rapidly worsening skin lesions need professional review.",
    "rapidly changing mole": "Rapid changes in a mole should be checked by a dermatologist.",
    "fever": "Fever with skin symptoms can indicate systemic illness.",
    "swelling": "Marked swelling should be evaluated, especially around eyes or lips.",
    "burn": "Burns or chemical irritation need appropriate first-aid and clinical advice.",
    "pregnant": "Pregnancy requires clinician confirmation before using certain skincare actives.",
    "pregnancy": "Pregnancy requires clinician confirmation before using certain skincare actives.",
    "breastfeeding": "Breastfeeding requires clinician confirmation before using certain skincare actives.",
}


@dataclass(frozen=True)
class SafetyAssessment:
    disclaimer: str
    red_flags: list[str]
    escalation_required: bool


def assess_safety(profile: CustomerProfile, user_message: str = "") -> SafetyAssessment:
    combined = " ".join(
        [
            " ".join(profile.symptoms),
            profile.duration,
            profile.allergies,
            profile.pregnancy_or_medication,
            profile.current_routine,
            profile.free_text,
            user_message,
        ]
    ).lower()

    matches = [warning for term, warning in RED_FLAG_TERMS.items() if term in combined]
    return SafetyAssessment(
        disclaimer=DISCLAIMER,
        red_flags=matches,
        escalation_required=bool(matches),
    )


def safety_prefix(assessment: SafetyAssessment) -> str:
    if not assessment.escalation_required:
        return assessment.disclaimer
    warnings = "\n".join(f"- {warning}" for warning in assessment.red_flags)
    return (
        f"{assessment.disclaimer}\n\n"
        "Important safety note: the information provided suggests a possible red flag. "
        "Please seek advice from a dermatologist or qualified clinician before following "
        f"cosmetic treatment recommendations.\n{warnings}"
    )

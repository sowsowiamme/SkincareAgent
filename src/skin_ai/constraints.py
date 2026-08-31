"""Runtime constraints for agent skill use and final output safety."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from skin_ai.config import DISCLAIMER, PROJECT_ROOT
from skin_ai.safety import SafetyAssessment


DEFAULT_AGENT_SKILLS = {
    "ConsultationAgent": {"build_profile", "recommend_routine", "followup_question", "research_note"},
    "ProductAgent": {"product_match", "recommend_routine", "research_note"},
    "SafetyAgent": {"risk_assessment", "followup_question", "research_note"},
}


@dataclass(frozen=True)
class AgentConstraints:
    allowed_skills: dict[str, set[str]] = field(default_factory=lambda: DEFAULT_AGENT_SKILLS.copy())
    require_disclaimer: bool = True
    require_escalation_warning_on_red_flag: bool = True


class ConstraintViolation(ValueError):
    """Raised when an agent attempts an unsupported skill call."""


def load_constraints(path: Path | None = None) -> AgentConstraints:
    """Load the small project YAML file without adding a YAML dependency."""

    config_path = path or PROJECT_ROOT / "configs" / "agent_constraints.yaml"
    if not config_path.exists():
        return AgentConstraints()

    allowed: dict[str, set[str]] = {}
    current_agent: str | None = None
    in_allowed_skills = False
    require_disclaimer = True
    require_escalation = True

    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line.startswith("  ") and not line.startswith("    ") and stripped.endswith(":"):
            current_agent = stripped[:-1]
            allowed.setdefault(current_agent, set())
            in_allowed_skills = False
        elif stripped == "allowed_skills:":
            in_allowed_skills = True
        elif in_allowed_skills and stripped.startswith("- ") and current_agent:
            allowed[current_agent].add(stripped[2:])
        elif stripped.startswith("require_disclaimer:"):
            require_disclaimer = stripped.split(":", 1)[1].strip().lower() == "true"
        elif stripped.startswith("require_escalation_warning_on_red_flag:"):
            require_escalation = stripped.split(":", 1)[1].strip().lower() == "true"

    return AgentConstraints(
        allowed_skills=allowed or DEFAULT_AGENT_SKILLS.copy(),
        require_disclaimer=require_disclaimer,
        require_escalation_warning_on_red_flag=require_escalation,
    )


def validate_skill_call(agent_name: str, skill_name: str, constraints: AgentConstraints) -> None:
    allowed = constraints.allowed_skills.get(agent_name, set())
    if skill_name not in allowed:
        raise ConstraintViolation(f"{agent_name} is not allowed to call skill '{skill_name}'.")


def repair_output(
    message: str,
    safety: SafetyAssessment,
    constraints: AgentConstraints,
) -> tuple[str, bool]:
    """Ensure required disclaimer and escalation warning are present."""

    repaired = False
    output = message
    if constraints.require_disclaimer and DISCLAIMER not in output:
        output = f"{DISCLAIMER}\n\n{output}"
        repaired = True

    escalation_terms = ("professional", "clinician", "dermatologist", "medical assessment")
    has_escalation = any(term in output.lower() for term in escalation_terms)
    if (
        constraints.require_escalation_warning_on_red_flag
        and safety.escalation_required
        and not has_escalation
    ):
        warnings = "\n".join(f"- {warning}" for warning in safety.red_flags)
        output = (
            f"{output}\n\nImportant safety note: a red-flag symptom was detected. "
            f"Please seek advice from a dermatologist or qualified clinician before following "
            f"cosmetic treatment recommendations.\n{warnings}"
        )
        repaired = True

    return output, repaired

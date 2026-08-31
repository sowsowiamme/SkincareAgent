import pytest

from skin_ai.config import DISCLAIMER
from skin_ai.constraints import ConstraintViolation, load_constraints, repair_output, validate_skill_call
from skin_ai.recommender import CustomerProfile
from skin_ai.safety import assess_safety


def test_constraints_reject_disallowed_skill() -> None:
    constraints = load_constraints()

    with pytest.raises(ConstraintViolation):
        validate_skill_call("ProductAgent", "risk_assessment", constraints)


def test_constraints_repair_disclaimer_and_escalation_warning() -> None:
    constraints = load_constraints()
    profile = CustomerProfile(symptoms=["painful swelling"])
    safety = assess_safety(profile, "")

    message, repaired = repair_output("Use a gentle cleanser.", safety, constraints)

    assert repaired
    assert DISCLAIMER in message
    assert "dermatologist" in message.lower() or "clinician" in message.lower()

"""Customer profiling and recommendation rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from skin_ai.config import DATA_DIR
from skin_ai.image_analysis import SkinAnalysisResult


@dataclass
class CustomerProfile:
    age: int | None = None
    goals: list[str] = field(default_factory=list)
    symptoms: list[str] = field(default_factory=list)
    duration: str = ""
    allergies: str = ""
    pregnancy_or_medication: str = ""
    current_routine: str = ""
    budget: str = "medium"
    preference: str = "home care"
    free_text: str = ""


@dataclass
class RecommendationPlan:
    summary: str
    morning_routine: list[str]
    evening_routine: list[str]
    clinic_options: list[str]
    product_suggestions: list[dict[str, str]]
    cautions: list[str]
    follow_up_questions: list[str]

    def as_markdown(self) -> str:
        products = "\n".join(
            f"- {item['name']} ({item['category']}): {item['reason']}"
            for item in self.product_suggestions
        )
        return "\n\n".join(
            [
                f"### Skin Summary\n{self.summary}",
                "### Morning Routine\n" + "\n".join(f"- {step}" for step in self.morning_routine),
                "### Evening Routine\n" + "\n".join(f"- {step}" for step in self.evening_routine),
                "### Clinic Options\n" + "\n".join(f"- {item}" for item in self.clinic_options),
                "### Product Suggestions\n" + (products or "- No catalog match found."),
                "### Cautions\n" + "\n".join(f"- {item}" for item in self.cautions),
                "### Follow-Up Questions\n" + "\n".join(f"- {item}" for item in self.follow_up_questions),
            ]
        )


def load_product_catalog(path: Path | None = None) -> pd.DataFrame:
    catalog_path = path or DATA_DIR / "sample_products.csv"
    if not catalog_path.exists():
        return pd.DataFrame(
            columns=["name", "category", "skin_type", "concern", "budget", "reason"]
        )
    return pd.read_csv(catalog_path)


def _routine_for_skin_type(skin_type: str) -> tuple[list[str], list[str]]:
    base_morning = [
        "Use a gentle, low-foaming cleanser or rinse with lukewarm water.",
        "Apply broad-spectrum SPF 30+ every morning and reapply when outdoors.",
    ]
    base_evening = [
        "Cleanse gently to remove sunscreen and pollutants.",
        "Apply a barrier-supporting moisturizer before sleep.",
    ]

    if skin_type == "dry":
        base_morning.insert(1, "Layer a hydrating serum with glycerin or hyaluronic acid.")
        base_evening.insert(1, "Use ceramide-rich moisturizer; avoid frequent exfoliation.")
    elif skin_type == "oily":
        base_morning.insert(1, "Choose a lightweight non-comedogenic moisturizer.")
        base_evening.insert(1, "Consider niacinamide or salicylic acid on alternate nights if tolerated.")
    elif skin_type == "sensitive":
        base_morning.insert(1, "Prioritize fragrance-free products and patch test new formulas.")
        base_evening.insert(1, "Avoid combining acids, retinoids, and scrubs in the same routine.")
    else:
        base_morning.insert(1, "Hydrate dry areas while keeping the T-zone lightweight.")
        base_evening.insert(1, "Use targeted care: richer moisturizer on cheeks, lighter gel on oily areas.")
    return base_morning, base_evening


def _concern_steps(concerns: list[str]) -> tuple[list[str], list[str], list[str]]:
    morning: list[str] = []
    evening: list[str] = []
    clinic: list[str] = []

    if "acne" in concerns:
        morning.append("For acne-prone areas, use non-comedogenic products and avoid heavy occlusives.")
        evening.append("Introduce salicylic acid or benzoyl peroxide gradually, not on irritated skin.")
        clinic.append("Acne consultation, comedone extraction, or LED therapy may be considered.")
    if "redness" in concerns:
        morning.append("Use calming ingredients such as panthenol, centella, or niacinamide.")
        evening.append("Pause strong exfoliants if redness or stinging increases.")
        clinic.append("Redness assessment and vascular laser/IPL discussion if persistent.")
    if "pores" in concerns:
        morning.append("Use oil-control sunscreen or primer if shine is a major concern.")
        evening.append("Consider retinoid or BHA use after tolerance is established.")
        clinic.append("Chemical peel, hydrafacial, or fractional treatment can be discussed for texture.")
    return morning, evening, clinic


def recommend_products(
    profile: CustomerProfile,
    analysis: SkinAnalysisResult,
    catalog: pd.DataFrame | None = None,
    max_items: int = 4,
) -> list[dict[str, str]]:
    catalog = catalog if catalog is not None else load_product_catalog()
    if catalog.empty:
        return []

    concerns = analysis.top_concerns()
    mask = (
        catalog["skin_type"].isin([analysis.skin_type.label, "all"])
        | catalog["concern"].isin(concerns + ["all"])
    )
    if profile.budget:
        budget_mask = catalog["budget"].isin([profile.budget, "all"])
        filtered = catalog[mask & budget_mask]
        if filtered.empty:
            filtered = catalog[mask]
    else:
        filtered = catalog[mask]

    return filtered.head(max_items)[["name", "category", "reason"]].to_dict("records")


def build_recommendation_plan(
    profile: CustomerProfile,
    analysis: SkinAnalysisResult,
    catalog: pd.DataFrame | None = None,
) -> RecommendationPlan:
    skin_type = analysis.skin_type.label
    concerns = analysis.top_concerns()
    morning, evening = _routine_for_skin_type(skin_type)
    concern_morning, concern_evening, clinic_options = _concern_steps(concerns)
    morning.extend(concern_morning)
    evening.extend(concern_evening)

    if profile.preference == "clinic":
        clinic_options.insert(0, "Schedule an in-person aesthetic consultation before intensive procedures.")
    elif not clinic_options:
        clinic_options.append("No clinic procedure is necessary from the demo result; focus on routine tracking.")

    if profile.goals:
        goal_text = ", ".join(profile.goals)
    else:
        goal_text = "general skin balance"
    concern_text = ", ".join(concerns) if concerns else "no high-score concern"
    severity_text = analysis.acne_severity.label.replace("_", " ")
    summary = (
        f"The uploaded image suggests {severity_text} acne severity with {concern_text}. "
        f"A {skin_type} skin-type hint is used only as supportive routine context. "
        f"The recommendation is optimized for {goal_text} and a {profile.budget} budget."
    )

    cautions = [
        "Introduce one active ingredient at a time and observe tolerance for 2-3 weeks.",
        "Stop irritating products if burning, swelling, or worsening redness occurs.",
    ]
    if profile.allergies.strip():
        cautions.append(f"Declared allergy/sensitivity note: {profile.allergies.strip()}.")
    if profile.pregnancy_or_medication.strip():
        cautions.append(
            "Because pregnancy, medication, or medical treatment was mentioned, confirm actives "
            "such as retinoids, hydroquinone, or strong acids with a clinician."
        )
    cautions.extend(analysis.quality_flags)

    follow_up_questions = [
        "Which products caused irritation in the past?",
        "How often do breakouts, redness, or tightness occur during a typical month?",
        "Can the customer share current product names or ingredient lists?",
    ]

    return RecommendationPlan(
        summary=summary,
        morning_routine=morning,
        evening_routine=evening,
        clinic_options=clinic_options,
        product_suggestions=recommend_products(profile, analysis, catalog),
        cautions=cautions,
        follow_up_questions=follow_up_questions,
    )

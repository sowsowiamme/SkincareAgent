"""Streamlit demo for the MSc skin AI Agent project."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from skin_ai.agent import SkinCareAgent  # noqa: E402
from skin_ai.image_analysis import analyze_skin_image  # noqa: E402
from skin_ai.llm import llm_client_from_env  # noqa: E402
from skin_ai.memory import MemoryManager  # noqa: E402
from skin_ai.recommender import CustomerProfile  # noqa: E402


st.set_page_config(
    page_title="AI Skin Analysis Agent",
    layout="wide",
)


def _profile_from_sidebar() -> CustomerProfile:
    st.sidebar.header("Customer Profile")
    age = st.sidebar.number_input("Age", min_value=12, max_value=90, value=28)
    goals = st.sidebar.multiselect(
        "Main goals",
        [
            "hydration",
            "acne control",
            "redness reduction",
            "pore refinement",
            "anti-aging",
            "sensitivity control",
        ],
        default=["hydration"],
    )
    symptoms = st.sidebar.multiselect(
        "Current concerns",
        ["tightness", "oiliness", "breakouts", "redness", "visible pores", "stinging"],
    )
    duration = st.sidebar.selectbox(
        "Duration",
        ["less than 1 week", "1-4 weeks", "1-6 months", "more than 6 months"],
        index=2,
    )
    allergies = st.sidebar.text_input("Allergies or known sensitivities", "")
    medication = st.sidebar.text_input("Pregnancy, medication, or treatment notes", "")
    routine = st.sidebar.text_area("Current routine", "")
    budget = st.sidebar.selectbox("Budget", ["low", "medium", "high"], index=1)
    preference = st.sidebar.radio("Preference", ["home care", "clinic"], horizontal=True)
    free_text = st.sidebar.text_area("Anything else the customer says", "")

    return CustomerProfile(
        age=int(age),
        goals=goals,
        symptoms=symptoms,
        duration=duration,
        allergies=allergies,
        pregnancy_or_medication=medication,
        current_routine=routine,
        budget=budget,
        preference=preference,
        free_text=free_text,
    )


def _memory_manager() -> MemoryManager:
    if "memory_session_id" not in st.session_state:
        st.session_state.memory_session_id = str(uuid.uuid4())
    if "memory_manager" not in st.session_state:
        st.session_state.memory_manager = MemoryManager.for_session(
            st.session_state.memory_session_id
        )
    return st.session_state.memory_manager


def main() -> None:
    st.title("Low-Cost AI Skin Analysis and Conversational Recommendation System")
    st.caption(
        "MSc internship demo for aesthetic dermatology: image analysis, customer profiling, "
        "safety-aware Agent reasoning, and personalized recommendations."
    )

    profile = _profile_from_sidebar()
    memory = _memory_manager()
    if st.sidebar.button("Reset conversation memory"):
        MemoryManager.reset_session(st.session_state.memory_session_id)
        st.session_state.memory_session_id = str(uuid.uuid4())
        st.session_state.memory_manager = MemoryManager.for_session(
            st.session_state.memory_session_id
        )
        st.session_state.pop("last_agent_response", None)
        memory = st.session_state.memory_manager
    st.sidebar.selectbox(
        "Image analysis mode",
        ["Acne severity demo heuristic"],
        help=(
            "The thesis model experiments focus on ACNE04 acne severity. The local demo keeps "
            "image inference lightweight and uses heuristic signals unless a research checkpoint "
            "is integrated later."
        ),
    )
    analysis_backend = "heuristic"
    enable_llm_agent = st.sidebar.checkbox(
        "Enable LLM AgentLoop",
        value=False,
        help=(
            "Uses SKIN_AI_LLM_API_KEY, SKIN_AI_LLM_MODEL, and optional "
            "SKIN_AI_LLM_BASE_URL for OpenAI-compatible tool calling."
        ),
    )
    if enable_llm_agent and llm_client_from_env() is None:
        provider = os.getenv("SKIN_AI_LLM_PROVIDER", "configured provider")
        st.sidebar.warning(f"LLM AgentLoop requested, but no API key was found for {provider}.")

    uploaded = st.file_uploader(
        "Upload a facial or local skin image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Use clear, natural lighting. The demo is not a diagnostic device.",
    )

    left, right = st.columns([0.9, 1.1])
    with left:
        st.subheader("Image Input")
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded image", use_column_width=True)
            analysis = analyze_skin_image(image, backend=analysis_backend)
        else:
            st.info("Upload an image to start the analysis. A sample-free workflow is used for privacy.")
            analysis = None

    with right:
        st.subheader("AI Analysis")
        if analysis is None:
            st.write("Waiting for image...")
        else:
            st.metric(
                "Acne severity estimate",
                analysis.acne_severity.label.replace("_", " ").title(),
                f"{analysis.acne_severity.confidence:.0%} confidence",
            )
            st.caption(f"Analysis backend: `{analysis.backend}`")
            st.write(
                "**Supportive skin-type hint:** "
                f"{analysis.skin_type.label.title()} "
                f"({analysis.skin_type.confidence:.0%} confidence)"
            )
            for concern, score in analysis.concerns.items():
                st.progress(score, text=f"{concern.title()}: {score:.0%}")
            if analysis.quality_flags:
                st.warning("\n".join(analysis.quality_flags))
            with st.expander("Technical notes"):
                for note in analysis.notes:
                    st.write(f"- {note}")

    st.divider()
    st.subheader("Conversation Agent")
    with st.expander("Conversation memory", expanded=False):
        st.markdown(memory.as_markdown())
        if memory.last_context and memory.last_context.retrieved_memories:
            st.caption("Similar long-term memories are retrieved with a local TF-IDF vector index.")

    customer_question = st.text_input(
        "Customer question",
        "What should I do this month to improve my skin safely?",
    )
    if analysis is None:
        st.button("Generate advice", disabled=True)
    elif st.button("Generate advice", type="primary"):
        response = SkinCareAgent(memory=memory, enable_llm=enable_llm_agent).generate(
            profile,
            analysis,
            customer_question,
        )
        st.session_state.last_agent_response = response

    response = st.session_state.get("last_agent_response")
    if analysis is not None and response is not None:
        route_col, agent_col, repair_col = st.columns(3)
        route_col.metric("Route mode", response.route_mode)
        agent_col.metric("Agents used", len(response.routed_agents))
        repair_col.metric("Output repaired", "Yes" if response.output_repaired else "No")

        if response.escalation_required:
            st.error("A safety red flag was detected. Professional assessment is recommended.")
        else:
            st.success("No safety red flag detected in the current profile and question.")

        with st.expander("Agent routing and trace", expanded=True):
            st.write("**Routed agents:** " + ", ".join(response.routed_agents))
            st.write("**Route reasons:** " + ", ".join(response.route_reasons))
            if response.traces:
                st.dataframe(
                    [
                        {
                            "agent": step.agent,
                            "thought": step.thought,
                            "action": step.action,
                            "observation": step.observation,
                        }
                        for step in response.traces
                    ],
                    use_container_width=True,
                )
            else:
                st.info("No trace generated yet.")
        st.markdown(response.message)
        st.download_button(
            "Download recommendation as Markdown",
            response.message,
            file_name="skin_ai_recommendation.md",
            mime="text/markdown",
        )

    st.divider()
    st.subheader("How This Supports the Business Workflow")
    st.write(
        "The demo can be used before a consultation to collect customer context, document concerns, "
        "standardize first-line advice, and identify cases that should be escalated to a professional."
    )


if __name__ == "__main__":
    main()

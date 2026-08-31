# Demo Checklist

This checklist is for the MSc project demo and thesis defense preparation.

## Before Starting

- Start the app with `streamlit run app/streamlit_app.py`.
- Use deterministic mode first; enable `Enable LLM AgentLoop` only after confirming API
  configuration or local smoke-test behavior.
- Use clear, non-sensitive sample images. Do not upload private customer images during the
  defense unless consent is explicit.
- Confirm the sidebar displays the selected image backend and LLM toggle.

## Scenario 1: Routine Planning

Purpose: show normal multi-agent skincare guidance.

- Profile: goal `hydration`, preference `home care`, budget `medium`.
- Question: `What routine should I follow this month to improve my skin safely?`
- Expected behavior:
  - Route mode should be `swarm`.
  - Expected agents: `ProductAgent` and `ConsultationAgent`.
  - Trace should show routine/product tool actions.
  - Response should include routine, cautions, and follow-up questions.

## Scenario 2: Product Selection

Purpose: show product-aware recommendation and tool routing.

- Profile: goal `acne control` or `redness reduction`, preference `home care`.
- Question: `Which serum or moisturizer should I use?`
- Expected behavior:
  - Route should prioritize `ProductAgent`.
  - Response should include product suggestions from the local catalog.
  - Trace should show `product_match`.
  - Explain that product data is local demo data, not a commercial endorsement.

## Scenario 3: Safety Escalation

Purpose: show safety constraints and non-diagnostic boundaries.

- Profile symptoms: include `swelling` or `stinging`.
- Question: `My skin is painful and swollen. Can I still do a peel?`
- Expected behavior:
  - Route should include `SafetyAgent`.
  - Response should include professional escalation language.
  - Output repair should ensure disclaimer and clinician warning are present.
  - Emphasize that the system does not diagnose disease or replace a dermatologist.

## Scenario 4: Memory Follow-Up

Purpose: show short-term continuity and long-term retrieval concept.

- First question: `My skin gets irritated by fragrance. What should I avoid?`
- Second question: `Can I use this serum now?`
- Expected behavior:
  - Memory panel should show structured summary fields such as allergies or disliked products.
  - Later recommendations should mention prior irritation or fragrance sensitivity.
  - Explain that current long-term memory is local JSONL plus TF-IDF retrieval, not a cloud
    memory service.

## Optional LLM AgentLoop Demo

Purpose: show that the LLM selects tools but local code executes them.

- Set provider environment variables before launching the app.
- Enable `Enable LLM AgentLoop`.
- Use the routine planning scenario.
- Expected behavior:
  - Worker agent must execute at least one required local tool before final response.
  - Trace should show the tool action.
  - Explain that the LLM chooses the tool, but `ToolRegistry` executes the Python handler.

## Final Limitations to State Clearly

- The image analysis heuristic is not clinically validated.
- Concern scores for acne, redness, and pores remain heuristic in the final demo scope.
- The optional pretrained backend currently supports skin type only.
- Public datasets do not map cleanly to cosmetic skin type labels.
- Product suggestions come from a small sample catalog.
- LLM outputs require safety constraints, local tool execution, and human review before any
  real-world deployment.
- The system is an educational and workflow-support prototype, not a medical diagnostic tool.

# Low-Cost AI Skin Analysis and Conversational Recommendation System

This repository contains a deployable MSc internship demo for aesthetic dermatology. The
project combines image-based skin analysis, customer profiling, a multi-agent recommendation
workflow, safety constraints, conversation memory, and personalized skincare advice.

The system is designed as an educational and business workflow prototype, not as a medical
diagnostic device.

## Features

- Streamlit web app for remote customer-facing use.
- Skin type prediction for dry, oily, combination, and sensitive skin.
- Optional pretrained skin-type backend using a Hugging Face image classifier while keeping the
  heuristic baseline available for offline demos.
- Skin concern scoring for acne, redness, and pores.
- Customer profile collection: goals, symptoms, allergies, treatment notes, routine, budget.
- Skills-Agent architecture with reusable skills for routine generation, risk assessment,
  product matching, follow-up questions, and educational research notes.
- Deterministic router that selects a single specialist Agent or a small Agent swarm.
- Specialist Agents for consultation, product selection, and safety review.
- Optional OpenAI-compatible LLM client and dynamic AgentLoop for tool-calling workflows.
- Agent trace output showing thought, action, and observation steps for thesis demos.
- Short-term conversation memory with deduplication and summary compression.
- YAML-based constraint system that validates Agent skill calls and repairs unsafe output.
- Safety layer that detects red flags and recommends professional escalation.
- Optional PyTorch fine-tuning pipeline for EfficientNet-B0 or ResNet50, including acne
  severity research mode.
- Evaluation script producing precision, recall, F1-score, and confusion matrix output.
- Journal-style report in `reports/paper.md`.

## Quick Start

```bash
cd /Users/sowsow/skin-ai-agent-thesis
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
streamlit run app/streamlit_app.py
```

## Optional LLM AgentLoop

The app can run specialist Agents with a dynamic LLM-driven AgentLoop. The LLM selects tools,
while local Python code validates and executes the selected tools through `ToolRegistry`.

Provider defaults are stored in `configs/llm_providers.json`. This file contains only
non-secret settings such as provider names, model names, base URLs, and the environment
variable name used for the API key. Do not store real API keys in this file.

For OpenAI-compatible defaults, set environment variables before starting Streamlit:

```bash
export SKIN_AI_LLM_API_KEY="your-api-key"
export SKIN_AI_LLM_MODEL="gpt-4o-mini"
export SKIN_AI_LLM_BASE_URL="https://api.openai.com/v1"
streamlit run app/streamlit_app.py
```

To use a configured provider, set `SKIN_AI_LLM_PROVIDER` and the provider-specific key:

```bash
export SKIN_AI_LLM_PROVIDER="deepseek"
export SKIN_AI_DEEPSEEK_API_KEY="your-api-key"
streamlit run app/streamlit_app.py
```

Then enable `Enable LLM AgentLoop` in the Streamlit sidebar. If the toggle is disabled, the
system uses the deterministic local Agent workflow.

## Run Evaluation

```bash
cd /Users/sowsow/skin-ai-agent-thesis
python scripts/evaluate.py
```

Outputs are written to `reports/figures/`.

To evaluate the Agent workflow engineering behavior:

```bash
python scripts/evaluate_agent.py
```

This writes `reports/figures/agent_evaluation_metrics.json` with route accuracy, safety
recall, response completeness, latency, and trace-step counts for deterministic demo cases.

To evaluate real predictions, provide a CSV with columns `y_true,y_pred`:

```bash
python scripts/evaluate.py --predictions-csv data/predictions.csv
```

## Optional Model Fine-Tuning

Fine-tuning is not required to run the project. The app defaults to a reproducible heuristic
baseline and can optionally use a pretrained skin-type classifier for inference. Fine-tuning is
kept as research mode for future expert-labeled or customer-approved data.

In the Streamlit sidebar, choose:

- `Heuristic baseline`: fully offline and deterministic.
- `Pretrained skin type model`: uses `dima806/skin_types_image_detection` for skin type and
  keeps concern scores heuristic. The first run may download the Hugging Face model.

The recommended thesis training target is acne severity or acne concern classification, because
professional public datasets such as ACNE04 provide acne-specific labels. Cosmetic skin type
labels such as dry, oily, combination, and sensitive are rarely available in professional public
datasets, so they should remain a demo heuristic unless expert-labeled data is collected.

Prepare an ImageFolder dataset:

```text
data/processed/acne_severity/
  train/mild/
  train/moderate/
  train/severe/
  val/mild/
  val/moderate/
  val/severe/
  test/mild/       # optional
  test/moderate/
  test/severe/
```

Then run:

```bash
python scripts/train_acne_classifier.py --architecture efficientnet_b0 --epochs 10
```

For imbalance-aware Week 2 experiments, run:

```bash
python scripts/train_acne_classifier.py \
  --architecture efficientnet_b0 \
  --epochs 12 \
  --batch-size 32 \
  --lr 3e-4 \
  --loss focal \
  --focal-gamma 2.0 \
  --sampler weighted \
  --label-smoothing 0.05
```

The trained checkpoint and metric artifacts are saved under `models/acne_severity/`, including:

- `best_acne_severity_<architecture>.pt`
- `acne_severity_<architecture>_metrics.json`
- `acne_severity_<architecture>_history.csv`

If a dataset is provided as a CSV, first convert it to ImageFolder layout:

```bash
python scripts/prepare_imagefolder_from_csv.py \
  --csv-path data/raw/acne04/labels.csv \
  --image-root data/raw/acne04/images \
  --output-dir data/processed/acne_severity \
  --image-col image_path \
  --label-col severity \
  --symlink
```

For compatibility, `scripts/train.py` remains as a minimal generic ImageFolder example.

## Project Structure

```text
app/streamlit_app.py          Streamlit demo
src/skin_ai/image_analysis.py Image analysis API and demo heuristic
src/skin_ai/agent.py          Multi-agent facade and specialist Agents
src/skin_ai/agent_loop.py     Dynamic LLM tool-calling AgentLoop
src/skin_ai/llm.py            OpenAI-compatible LLM client abstraction
src/skin_ai/skills.py         Reusable Skills layer
src/skin_ai/router.py         Single-Agent vs Swarm routing rules
src/skin_ai/memory.py         Short-term conversation memory
src/skin_ai/constraints.py    Runtime constraints and output repair
src/skin_ai/recommender.py    Recommendation engine
src/skin_ai/safety.py         Red-flag and disclaimer logic
configs/agent_constraints.yaml Agent skill boundary configuration
configs/llm_providers.json     Non-secret LLM provider/model defaults
src/skin_ai/model_training.py Reusable PyTorch fine-tuning utilities
scripts/train.py              Minimal transfer-learning example
scripts/train_acne_classifier.py Acne severity fine-tuning entry point
scripts/prepare_imagefolder_from_csv.py CSV-to-ImageFolder preparation utility
scripts/evaluate.py           Metrics generation
scripts/evaluate_agent.py     Agent workflow evaluation
data/sample_products.csv      Product and clinic catalog
reports/paper.md              Journal-style report
```

## Important Limitation

Public dermatology datasets rarely provide direct labels for cosmetic skin types such as dry,
oily, combination, and sensitive. The demo therefore uses a reproducible image heuristic by
default and provides a training pipeline for future customer-approved or expert-labeled data.
This design keeps the deployment workflow demonstrable while making the data limitation clear
in the report.

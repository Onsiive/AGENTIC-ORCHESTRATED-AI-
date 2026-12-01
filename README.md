# Smart Digital Marketing Multi-Agent System (MAS)

AI-powered Multi-Agent System for Digital Marketing Analytics, Campaign Optimization, and Advertising Decision Recommendation using Local LLMs with Ollama.

---

# Overview

This project adapts a Smart Manufacturing MAS architecture into a Digital Marketing and Advertising AI Agent System.

The system uses multiple AI agents to:

- load marketing datasets
- preprocess customer and campaign data
- select machine learning models dynamically
- analyze campaign performance
- predict conversion outcomes
- generate advertising decision recommendations
- support human-in-the-loop review

The orchestration is powered by a local LLM planner using Ollama. Each
specialist agent also uses a local SLM precheck before running its deterministic
data-processing or machine-learning action.

---

# System Architecture

```text
LLM Planner Agent
        |
        v
Data Loader Agent
        |
        v
Preprocessing Agent
        |
        v
Dynamic Analysis Agent
        |
        v
Optimization / Recommendation Agent
        |
        v
Human-in-the-Loop Review
```

---

# Features

- Multi-agent workflow orchestration
- Local LLM/SLM support using Ollama
- SLM-assisted specialist agents using Qwen 2.5, Qwen 3, and Phi 4
- Digital marketing campaign analysis
- Conversion prediction
- Campaign performance modeling
- CTR and engagement analysis
- Advertising recommendation generation
- Human-in-the-loop approval
- Intelligent reporting
- Publication-ready logs and summaries

---

# Project Structure

```text
smart_manufacturing_mas_code/
│
├── agents/
│   ├── data_loader_agent.py
│   ├── preprocessing_agent.py
│   ├── dynamic_analysis_agent.py
│   ├── optimization_agent.py
│   ├── llm_planner_agent.py
│   └── local_llm_agent.py
│
├── utils/
│   ├── tool_decider.py
│   ├── reporting.py
│   ├── intelligent_summarization.py
│   └── hitl_interface.py
│
├── data/
│   └── Digital Marketing Campaign Dataset/
│
├── logs/
│
├── main_llm.py
└── README.md
```

---

# Requirements

Recommended Python version:

```text
Python 3.10+
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Additional recommended packages:

```bash
pip install ollama transformers python-dotenv
```

---

# Ollama Setup

Download and install Ollama:

```text
https://ollama.com/download
```

Check installation:

```bash
ollama list
```

Pull recommended local model:

```bash
ollama pull llama3:latest
```

Pull specialist agent models:

```bash
ollama pull qwen2.5-coder:1.5b
ollama pull qwen3:1.7b
ollama pull phi4-mini
ollama pull qwen3:4b
```

---

# Dataset

Place the CSV dataset inside:

```text
data/Digital Marketing Campaign Dataset/
```

Example file:

```text
digital_marketing_campaign_dataset.csv
```

Expected target column:

```text
Conversion
```

---

# Run Project

Use this command:

```bash
python main_llm.py --auto --dataset "data/Digital Marketing Campaign Dataset/digital_marketing_campaign_dataset.csv" --planner-llm ollama --planner-model llama3:latest --decision-llm ollama --decision-model llama3:latest
```

---

# Workflow Pipeline

The system runs this SLM-assisted agent workflow:

```text
0. AI orchestrator                     -> Llama 3 8B
1. perception_agent                    -> Qwen2.5-Coder 1.5B
2. preprocessing_agent                 -> Qwen3 1.7B
3. analysis_agent                      -> Phi-4 Mini
4. optimization_recommendation_agent   -> Qwen3 4B
```

Each specialist SLM now produces an explicit `agent_slm_contribution`
after its deterministic Python stage finishes. These contributions are
stored in trajectory logs, workflow reports, publication snapshots, and
the final human-readable console report, so the final output is no longer
only the older deterministic template pipeline.

For the recommendation stage, the rule-based output is treated only as a
baseline. The `optimization_recommendation_agent` SLM rewrites
`Recommended_Action`, keeps the original text in
`Original_Recommended_Action`, and marks changed rows with
`Recommendation_Source = SLM-refined`.

---

# Supported Analysis Tasks

## Classification

Used for:

- conversion prediction
- campaign success prediction
- customer response prediction

## Regression

Used for:

- conversion rate prediction
- CTR prediction
- campaign performance score prediction

## Anomaly Detection

Used for:

- unusual campaign behavior
- abnormal customer engagement
- suspicious marketing performance

---

# Machine Learning Models

## Classification Models

- RandomForestClassifier
- GradientBoostingClassifier
- LogisticRegression
- SVC

## Regression Models

- RandomForestRegressor
- GradientBoostingRegressor
- LinearRegression
- Ridge
- Lasso
- SVR

---

# Recommendation Output

The system can generate recommendations such as:

- revise ad creatives
- optimize campaign targeting
- increase budget for high-performing channels
- reduce budget for weak campaigns
- improve landing page strategy
- retarget high-intent users
- improve email CTA
- prioritize retention campaigns
- optimize audience segmentation

---

# Output Files

Generated files are saved in:

```text
logs/
```

Possible outputs:

```text
digital_marketing_workflow_report_*.json
digital_marketing_detailed_results_*.json
publication_snapshot_*.json
publication_snapshot_*_recommendations.csv
```

---

# Research Focus

This project can support research on:

- AI agent-based decision support systems
- local LLM orchestration
- digital marketing campaign optimization
- advertising decision recommendation
- conversion prediction
- human-in-the-loop AI
- multi-agent analytics systems
- structured output reliability in local LLMs

---

# Known Challenges

Local LLMs may produce:

- verbose reasoning before JSON
- invalid JSON formatting
- hallucinated workflow summaries
- inconsistent planner decisions

This project addresses these using:

- robust JSON parsing
- deterministic fallback planning
- retry logic
- agent validation
- human-in-the-loop review

---

# Example Research Title

```text
AI Agent-Based Decision Support System for Digital Marketing Campaign Optimization Using Local Large Language Models
```

---

# Notes

If the workflow only shows:

```text
Steps: 1/1 succeeded
```

then the workflow has not fully executed.

A successful run should show:

```text
Executing agent: perception_agent
Executing agent: preprocessing_agent
Executing agent: analysis_agent
Executing agent: optimization_recommendation_agent
```

---

# Author

Adapted and extended for Digital Marketing and Advertising AI Agent research.

Original repository:

```text
https://github.com/tamoraji/smart_manufacturing_mas_code
```
---

## Agentic AI Evaluation Upgrade

This version includes a dedicated **Framework Evaluasi Agentic AI untuk Analisa dan Pengambilan Keputusan Digital Marketing**. In addition to the original ML/model benchmark pipeline, the system now evaluates the agent workflow itself through:

- agentic AI metrics;
- reasoning trajectory logging with `thought/action/observation/reflection`;
- planning evaluation;
- agent selection evaluation;
- robustness testing;
- governance and safety evaluation;
- benchmark scoring;
- multi-agent evaluation;
- audit logging;
- adaptive workflow fallback;
- visualization/reporting artifacts.

Run offline/mock mode:

```bash
python main_llm.py --dataset data.csv --planner-llm mock --decision-llm mock --auto
```

Run Qwen workflow:

```bash
python main_comparison.py --dataset data.csv --orchestrator-model llama3:latest --auto
```

New outputs are saved under `logs/`, including `agentic_trajectory_*.jsonl` and `agentic_evaluation_report_*` files.

See `documentation/agentic_evaluation_framework.md` for the full architecture notes.

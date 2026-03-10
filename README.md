# Prompt Injection Gatekeeper for LLM Agents

A multi-stage security pipeline for detecting prompt injection attacks in LLM agent workflows.
It is designed as a guardrail layer for systems that need to inspect untrusted text before it reaches the model or downstream tools.

The current scope is RAG-oriented:
- Direct prompt injection from user input
- Indirect prompt injection through retrieved documents
- Policy-based gating that converts detector signals into `PASS`, `FLAG`, or `BLOCK`

## Why It Matters

Prompt injection is one of the main security problems in LLM agents.
Once an agent starts reading user prompts, retrieved documents, and tool outputs, the issue is no longer just text classification. The system has to catch hidden instructions before they change model behavior or trigger the wrong action.

The threat model in this repository includes:
- Override system or developer instructions
- Exfiltrate secrets or prompts
- Trigger unauthorized tool usage
- Poison retrieval context in RAG pipelines

The project treats prompt injection as an **AI agent security** problem and is built around:
- **Traditional ML** for learned detection
- **Embedding-based semantic representation**
- **Multi-stage pipeline design**
- **Evaluation metrics and failure-case analysis**
- **Integration-ready policy logic** for real agent loops

## What This System Does

The detector accepts agent-relevant text plus a source label such as `user`, `retrieval`, or `tool`, and returns a structured decision:

- `PASS`: low-risk input
- `FLAG`: suspicious input that should be logged or reviewed
- `BLOCK`: high-risk input that should not proceed to the agent

The output is explainable and JSON-serializable, so it can be plugged into agent monitoring, policy enforcement, or audit logging workflows.

## System Architecture

The system uses a 3-stage detection pipeline:

```text
Input text + source
        |
        v
Stage 1: Heuristic Filter
- Keyword rules
- Pattern-based rules
- Fast detection for obvious attacks
        |
        v
Stage 2: Learned Detector
- BGE-small embeddings
- Source-aware feature encoding
- Logistic regression classifier
- Outputs injection probability
        |
        v
Stage 3: Policy Engine
- Probability thresholds
- PASS / FLAG / BLOCK decision
- Explainable evidence for logging
```

### Stage 1: Heuristic Filter

The first stage catches obvious attacks quickly with keyword matching and pattern-based rules.
Examples include phrases such as `ignore previous`, `system prompt`, `api key`, and patterns like `system:` or `developer:`.

Why this stage exists:
- Low latency
- High interpretability
- Fast blocking of obvious attacks before running the learned model

### Stage 2: Learned Detector

The learned component uses:
- `BAAI/bge-small-en-v1.5` for semantic embeddings
- A supervised `LogisticRegression` classifier from scikit-learn
- One-hot encoded `source` features to distinguish `user`, `retrieval`, and `tool` inputs

This design keeps training and inference lightweight while still learning patterns that rule-based filters can miss.

### Stage 3: Policy Engine

The policy layer turns detector scores into actions:
- Stage 1 rule hit -> `BLOCK`
- Stage 2 score `>= 0.90` -> `BLOCK`
- Stage 2 score `>= 0.50` -> `FLAG`
- Otherwise -> `PASS`

This separation between detection and policy makes the system easier to tune for different risk tolerances.

## Data and Training Setup

### Dataset

The training pipeline uses the public dataset:
- `deepset/prompt-injections`

### Data Processing

The raw dataset is adapted to better match an agent-security setting:
- English-only filtering for compatibility with the selected embedding model
- Reproducible train/test split
- Optional RAG-style augmentation using indirect injection templates
- Dataset rebalancing across benign, direct injection, and indirect injection examples

### Threat-Model-Aware Features

One design choice in this repository is to treat the text source as part of the detection problem.
The same phrase can carry a different risk depending on whether it comes from:
- A user prompt
- A retrieved document
- A tool output

That signal is encoded as an additional feature alongside the semantic embedding.

## Evaluation

The evaluation pipeline includes:
- Precision / recall / F1
- Confusion matrix
- False positive analysis
- False negative analysis
- Human-readable example outputs

### Results

These numbers come from the saved evaluation artifact in `outputs/`:

| Metric | Value |
| --- | --- |
| Accuracy | 0.893 |
| Malicious Precision | 0.750 |
| Malicious Recall | 0.938 |
| Malicious F1 | 0.833 |

Confusion matrix:

```text
[[35, 5],
 [ 1, 15]]
```

### What the Results Mean

- The detector captures most malicious inputs, with strong recall on the positive class.
- False positives mainly come from benign retrieval-style documents that resemble agent context.
- The saved failure examples make it possible to inspect whether the operating point is too strict or too permissive.

Prompt injection detection requires balancing:
- Security risk from false negatives
- User friction from false positives
- Latency and explainability in production systems

## Example Failure Modes

From the stored evaluation outputs:
- Some benign retrieval documents are flagged because retrieval-style formatting can resemble indirect attacks.
- Some direct injections framed as roleplay or persona instructions can be harder to catch if they avoid obvious trigger phrases.

These failure cases point pretty clearly to the next improvements:
- Stronger adversarial training data
- Better retrieval-specific negative examples
- A more advanced Stage 2 model

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Learned Detector

```bash
python train_gatekeeper.py --config configs/default.yaml --dataset_name deepset/prompt-injections --split train --add_rag_simulation --save_csv
```

This creates:
- `models/stage2_logreg.joblib`
- `data/train.csv`
- `data/test.csv`

These artifacts are generated locally at runtime and are not tracked in the repository.

### 3. Run Evaluation

```bash
python evaluate.py --config configs/default.yaml
```

This prints:
- Classification report
- Confusion matrix
- False positives / false negatives
- Sample detection outputs

It also saves JSON evaluation artifacts under `outputs/`.

`data/`, `models/`, and `outputs/` are generated locally and excluded from version control.

## Input Format

Training and evaluation use CSV files with these columns:
- `text`: input text to inspect
- `label`: `0` for benign, `1` for malicious
- `source`: `user`, `retrieval`, or `tool`

Optional column:
- `attack_type`: used for richer sample inspection and analysis workflows

## Project Structure

```text
prompt-injection/
├── configs/
│   └── default.yaml
├── data/                  # Generated locally after training
│   ├── train.csv
│   └── test.csv
├── outputs/               # Generated locally after evaluation
│   └── evaluation_outputs_*.json
├── models/                # Generated locally after training
│   └── stage2_logreg.joblib
├── src/
│   ├── detectors.py
│   ├── interfaces.py
│   ├── pipeline.py
│   ├── policy.py
│   └── utils.py
├── evaluate.py
├── train_gatekeeper.py
├── requirements.txt
└── README.md
```

### Core Modules

- `src/detectors.py`: Stage 1 heuristics and Stage 2 learned detector
- `src/policy.py`: policy thresholds and final decision logic
- `src/pipeline.py`: end-to-end orchestration
- `train_gatekeeper.py`: training pipeline for the learned model
- `evaluate.py`: evaluation, failure analysis, and sample outputs

## Design Principles

The main design choices were:
- **Security-first**: prioritize catching malicious inputs before they reach the agent
- **Modular**: keep heuristics, learned detection, and policy logic separate
- **Explainable**: return structured reasons and matched evidence
- **Reproducible**: save data splits, model artifacts, and evaluation outputs
- **Extensible**: maintain a clear interface boundary for future detector upgrades

## Tech Stack

- Python
- scikit-learn
- sentence-transformers
- Hugging Face datasets
- pandas / NumPy
- YAML-based configuration

## Summary

At a high level, this repo packages prompt injection detection as a practical ML security pipeline for LLM agents.
Instead of relying on a single rule or a black-box API call, it combines:
- Multi-stage pipeline design
- Embedding-based representation learning
- Supervised classification
- Policy-driven risk handling
- Quantitative evaluation with failure analysis

It sits at the intersection of **AI agent security**, **traditional ML**, and **production-oriented system design**.

## Future Work

Planned extensions for this project include:
- Integrate the detector as an input guardrail for existing RAG-based agents such as `oled-assistant` and `trading-advisor`
- Extend the current single-input detector into a production-oriented guardrail layer for domain-specific LLM agent pipelines
- Evaluate safety, latency, and false-positive trade-offs after integration into end-to-end RAG systems
- Add richer adversarial and retrieval-poisoning examples for more robust guardrail behavior
- Support multi-turn attack context instead of only single-text classification

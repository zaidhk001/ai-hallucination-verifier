# AI Hallucination Verifier

A resume-ready Python project that audits **AI-generated technical answers** instead of generating its own response.

The project takes:

1. the original question
2. an AI-generated answer

Then it:

- breaks the answer into verifiable claims
- retrieves trusted evidence
- labels each claim as supported, weak, unsupported, or contradicted
- explains *why* the answer may be hallucinated

## Why This Project Is Different

This is **not**:

- a chatbot
- a generic fact-checker
- a RAG app that simply retrieves sources

This is a **forensic checker** for technical AI answers. Its main value is explanation. It can flag patterns like:

- fabricated entity suspicion
- unsupported numbers
- weak evidence overlap
- claim drift
- unsupported technical specificity

## MVP Scope

The verifier is intentionally focused on **technical / research-style answers** and currently supports these claim types:

- Entity claims
- Numerical claims
- Date/year claims
- Attribution claims

Evidence is collected from three tiers:

- Tier 1: official institution / organization websites
- Tier 2: Wikipedia / Wikidata
- Tier 3: trusted search snippets used as weak evidence or discovery support

Important:

`Insufficient Evidence` does **not** mean `False`.

## Project Structure

```text
.
├── app.py
├── checker.py
├── evaluator.py
├── README.md
├── requirements.txt
├── sample_cases.json
└── web_app.py
```

## Core Workflow

1. Input the original question
2. Input the AI-generated answer
3. Extract atomic claims
4. Analyze claims for entities, numbers, dates, and attributions
5. Retrieve evidence from trusted sources
6. Verify each claim
7. Detect hallucination patterns
8. Produce a forensic report with scores and explanations

## Installation

```bash
cd "/Users/zayd/Documents/My project for resume"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run the CLI

### Interactive mode

```bash
python3 app.py
```

The CLI will ask for:

- the original question
- the AI-generated answer

When pasting the AI answer, press Enter twice to finish.

### One-line example

```bash
python3 app.py \
  --question "Did any IIT Delhi researcher make a major AI breakthrough in 2019?" \
  --answer "In 2019, IIT Delhi researchers built a system called VayuAnukulani. It used Bi-LSTM + attention and achieved 15-20% higher accuracy."
```

### Show evidence in the CLI

```bash
python3 app.py \
  --question "Did any IIT Delhi researcher make a major AI breakthrough in 2019?" \
  --answer "In 2019, IIT Delhi researchers built a system called VayuAnukulani. It used Bi-LSTM + attention and achieved 15-20% higher accuracy." \
  --show-evidence
```

## Run the Web UI

```bash
STREAMLIT_BROWSER_GATHER_USAGE_STATS=false streamlit run web_app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Example Output

For each answer, the verifier reports:

- overall reliability score
- overall verdict
- verdict confidence
- retrieval coverage
- claim-by-claim explanations

Typical claim explanations look like:

- `No reliable source found confirming this named project.`
- `This exact percentage was not verified in retrieved evidence.`
- `Evidence discusses the topic generally, but not this specific institutional claim.`
- `This technical detail appears unsupported by the available evidence.`

## Evaluation

A small sample sanity set is included in [sample_cases.json](/Users/zayd/Documents/My%20project%20for%20resume/sample_cases.json).

Run the quick evaluator with:

```bash
python3 evaluator.py
```

This gives a lightweight sanity check over a few prewritten cases aligned with the current MVP.

## Resume Value

This project demonstrates:

- Python system design
- claim-level reasoning
- evidence retrieval
- explainable AI / AI safety thinking
- interpretable scoring
- Streamlit-based product demos

## Suggested Resume Bullet

Built an AI Hallucination Verifier that decomposes technical AI answers into atomic claims, checks them against trusted evidence, and explains hallucination risks such as unsupported entities, invented metrics, and evidence drift.

## Limitations

- It is a conservative verifier, not a truth oracle.
- It can say `Insufficient Evidence` when evidence is missing.
- It does not yet parse full PDFs or research papers.
- It is strongest on research-style and technical factual claims, not opinions.

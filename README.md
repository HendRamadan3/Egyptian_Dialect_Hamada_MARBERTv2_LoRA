# Masri NLU — Egyptian Dialect to Structured Data

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![NLP](https://img.shields.io/badge/NLP-Egyptian%20Arabic-purple) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Status](https://img.shields.io/badge/Status-Academic%20Prototype-orange)

**A multi-domain Natural Language Understanding engine that transforms everyday Egyptian Arabic requests into validated, machine-readable structured data.**

> From everyday Egyptian Arabic to actionable structured information — from understanding user intent to extracting, normalizing, and validating request details.

## Table of contents

- [Overview](#overview)
- [Supported domains and intents](#supported-domains-and-intents)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Implementation](#implementation)
- [Dialogue and request management](#dialogue-and-request-management)
- [Example](#example)
- [Evaluation](#evaluation)
- [Repository structure](#repository-structure)
- [Installation and usage](#installation-and-usage)
- [Team contributions](#team-contributions)
- [Limitations and future work](#limitations-and-future-work)

## Overview

### Problem statement

Businesses receive customer requests through chat, messaging platforms and customer service channels. These requests are often unstructured, informal, incomplete, or ambiguous. Egyptian Arabic introduces additional challenges, including spelling variation, colloquial expressions, relative dates and numbers written in words.

Traditional business systems require structured fields, so employees may need to interpret messages and manually enter their contents into forms or databases. This creates opportunities for delays, missing information and transcription errors.

### Proposed solution

Masri NLU combines machine learning, transformer-based named entity recognition and deterministic rules to identify what the user wants, extract the relevant information, validate it, request clarification when needed, and generate JSON-compatible records.

The system is designed as an NLU layer between customers and business applications. It prepares requests for downstream execution rather than performing real bookings, payments or cancellations itself.

### Business value

- Automate the extraction of customer request details and reduce manual data entry.
- Support natural Egyptian Arabic instead of requiring users to complete lengthy forms.
- Improve data consistency through normalization and validation.
- Route requests to the appropriate business domain and operation.
- Enable downstream API integration, reporting and analytics using structured records.

These are intended benefits; commercial cost savings and real-world customer satisfaction have not yet been measured.

## Supported domains and intents

| Domain | Example use case |
| --- | --- |
| Transportation | Train and transport requests |
| Food | Restaurant orders |
| Shopping | Product requests and inquiries |
| Accommodation | Hotel reservations |
| Healthcare | Medical appointments and services |
| Appointments | Administrative and service appointments |

The five intent labels are `Booking`, `Order`, `Inquiry`, `Cancellation`, and `Modification`.

## Architecture

**Modular Hybrid NLP Pipeline with Rule-Based Dialogue Management**

```mermaid
flowchart TD
    A[ Egyptian Arabic user input ] --> B[Rule-based request segmentation]
    B --> C[Text preprocessing and normalization]
    C --> D[Intent classification: TF-IDF + SVM]
    C --> E[Domain classification: TF-IDF + SVM]
    C --> F[NER: Local ML or MARBERTv2 LoRA]
    D --> G[Slot filling and value normalization]
    E --> G
    F --> G
    G --> H[Context and confidence review]
    H --> I[Validation and dialogue state]
    I --> J{Ready for confirmation?}
    J -->|No| K[Clarification or manual correction]
    K --> I
    J -->|Yes| L[User confirmation]
    L --> M[Structured JSON and local history]
    M --> N[Download and export]
```

The diagram represents the logical data flow; the Streamlit application orchestrates the components and review loop. The domain classifier is integrated at the dashboard level, while the core pipeline accepts a supplied domain.

### Why a hybrid architecture?

- **Classical ML:** efficient intent and domain classification using sparse text features.
- **Transformer NER:** contextual representations for extracting entity spans from dialectal text.
- **Rules:** predictable slot mapping, normalization, validation and clarification behavior.
- **Modularity:** components can be tested, replaced and improved independently without retraining the entire system.

## Dataset

The project uses a custom, synthetic, annotated Egyptian Arabic dataset.

| Split | Messages | Templates | Share |
| --- | ---: | ---: | ---: |
| Training | 18,900 | 360 | 70% |
| Validation | 4,050 | 90 | 15% |
| Test | 4,050 | 90 | 15% |
| **Total** | **27,000** | **540** | **100%** |

- 6 domains, 5 intents, 20 entity types.
- 5,400 messages per intent and 4,500 per domain.
- 2,700 augmented training messages with spelling and wording variations.
- Template-based split separation; the delivered test set uses dedicated entity-value pools.
- The saved audit reports zero overlap in sentences, template IDs, normalized template shapes and entity values between the delivered test set and train/validation.

Each annotated row contains the sentence, intent, domain, tokens, BIO tags, entity spans, character offsets and gold slots. BIO tags use `B-` for entity beginnings, `I-` for continuations and `O` for non-entity tokens. Entity offsets are token-based; character offsets are stored separately.

**Entity types:** `PERSON`, `SERVICE`, `PRODUCT`, `LOCATION`, `FACILITY`, `DATE`, `TIME`, `ORIGIN`, `DESTINATION`, `PRICE`, `QUANTITY`, `PASSENGERS`, `GUESTS`, `DURATION`, `SIZE`, `COLOR`, `PREFERENCE`, `REFERENCE`, `SPECIALTY`, `ROOM_NUMBER`.

The test set is synthetic and has been inspected during development. A new, independently annotated real-user benchmark is needed for a final generalization claim.

## Implementation

### 1. Data engineering and preprocessing

Template generation, controlled value sampling, annotation and quality checks create the dataset. Conservative Egyptian spelling normalization and preprocessing standardize model input while rebuilding token/entity alignment for annotated CSVs.

### 2. Intent classification

The deployed model is a class-balanced `LinearSVC` with word TF-IDF n-grams (1–2) and character TF-IDF n-grams (2–5). It predicts one of five intents from text only. An optional transformer training path exists, but the deployed intent checkpoint is SVM, not MARBERT.

### 3. Domain classification

A character TF-IDF (3–5) + `LinearSVC` model predicts one of six domains. It was trained on the 18,900 training examples and is integrated into the dashboard for automatic routing.

### 4. Named entity recognition (NER)

Two selectable backends are provided:

| Backend | Architecture | Purpose |
| --- | --- | --- |
| Local baseline | FeatureHasher + SGDClassifier + BIO Viterbi decoding | Lightweight offline inference |
| MARBERTv2 LoRA | `UBC-NLP/MARBERTv2` + token classification + LoRA | Contextual Arabic entity extraction |

LoRA uses rank 8, alpha 16, dropout 0.1 and query/value target modules. The adapter is stored separately from the local model. The base transformer weights are required for inference and are not bundled in the adapter.

### 5. Slot filling and context understanding

`slot_filling.py` converts entity labels into schema fields, sorts entities by position, distinguishes old/new values in common modification patterns, and reuses prior slots when explicit references to a previous request are detected.

- Dictionary and regex-based numerical normalization.
- Relative date parsing with a reference date and time parsing into HH:MM where supported.
- Intent/domain-specific required fields and missing-field detection.
- Detection of selected unresolved dates and identical old/new values.
- Follow-up question generation and request readiness checks.

For example, `PASSENGERS: شخصين` becomes `passengers: 2`. The original values are preserved in `raw_slots` for inspection and component evaluation.

### 6. Integration and structured output

`marwan_pipeline.py` exposes `process_message()` and combines the existing models and slot logic into a JSON-serializable result. It includes input text, normalized text, intent, domain, entities, raw and normalized slots, missing fields, conflicts, unresolved values and readiness status.

## Dialogue and request management

| Feature | Implementation |
| --- | --- |
| Multi-intent handling | Conservative regex-based clause segmentation followed by existing classifiers for each clause; independent task states share a batch ID. |
| Confidence-based review | Top-two SVM decision-margin gap; values below 0.25 trigger review. This is a heuristic, not a calibrated probability. |
| Dialogue state tracking | Session-local state; users explicitly select a field and supply a correction or short answer without reclassifying the entire request. |
| Interactive validation | Missing, invalid or noisy fields can be reviewed, corrected or removed before confirmation. |
| Request linking | Previous saved requests can be selected for modification or cancellation. |
| Persistence | Confirmed JSON records are saved locally in `output/requests/`; history supports CSV and JSON export. |
| Dashboard | Streamlit interface with model selection, request analysis, entity/slot review, clarification, JSON preview, history and evaluation views. |

These dialogue features reuse the existing trained checkpoints. No new multi-label classifier or dialogue model was trained.

## Example

**Input:** `عايز احجز قطر من القاهرة لإسكندرية بكرة الساعة سبعة الصبح لشخصين`

Illustrative subset of the expected structured result, assuming correct model predictions and a reference date of 2026-12-26:

```json
{
  "intent": "Booking",
  "domain": "Transportation",
  "slots": {
    "service": "قطر",
    "origin": "القاهرة",
    "destination": "إسكندرية",
    "date": "2026-12-27",
    "time": "07:00",
    "passengers": 2
  },
  "missing_fields": [],
  "unresolved_values": [],
  "conflicts": [],
  "follow_up_questions": [],
  "ready": true
}
```

If the origin or date is missing, the system requests clarification rather than inventing a value. A ready record still requires user confirmation and does not constitute an actual booking.

## Evaluation

Results below are from the delivered saved component reports, not a new end-to-end benchmark.

| Component / metric | Validation | Test |
| --- | ---: | ---: |
| Intent accuracy | 88.17% | 84.72% |
| Intent macro F1 | 88.20% | 84.80% |
| Domain accuracy | 99.83% | 92.15% |
| Joint intent + domain accuracy | 88.00% | 78.86% |
| Local NER exact entity micro F1 | 96.35% | 51.24% |
| MARBERTv2 LoRA exact entity F1 | 97.35% | Not reported in saved final training report |
| Oracle raw slot value accuracy | 100% | 100% |

Overall oracle slot value accuracy: **99.85%** (76,534 / 76,652 gold values across 27,000 rows). This measures raw slot matching with gold entities, intents and domains; it does not measure predicted NER performance, normalization accuracy or extra-slot errors.

The local NER validation-to-test gap highlights the difficulty of unseen entity values and templates. The transformer validation result is not evidence of equivalent real-world performance. The dialogue upgrade recorded 16 passing unit tests and a local two-clause inference smoke test; no new dialogue accuracy benchmark was produced.

## Repository structure

```text
data_preparation/
├── app.py                       # Streamlit application
├── dashboard_logic.py           # Validation, correction, persistence
├── dashboard_views.py           # Dashboard presentation
├── dashboard.css                # UI styling
├── dialogue.py                  # Segmentation, review, dialogue turns
├── domain_classifier.py         # Domain model
├── intent_classifier.py         # Intent inference
├── train_intent.py              # Intent training and evaluation
├── ner_model.py                 # NER inference and integration
├── ner_features.py              # Local NER features
├── train_ner.py                 # MARBERTv2 LoRA training
├── slot_filling.py              # Slot mapping and context
├── date_parser.py               # Date normalization
├── time_parser.py               # Time normalization
├── marwan_pipeline.py           # JSON-compatible pipeline
├── text_normalization.py        # Dialect normalization
├── text_preprocessing.py        # Text and annotation preprocessing
├── prepare_dataset.py           # Dataset generation
├── create_independent_test.py   # Held-out test generation
├── audit_final_test.py          # Test leakage audit
├── evaluate_preprocessing.py
├── evaluate_pipeline.py
├── 01_data_preparation.ipynb
├── test_*.py                    # Unit tests
├── requirements-local.txt
├── requirements-app.txt
├── .streamlit/config.toml
├── data/
│   ├── templates.csv
│   └── values.json
└── output/
    ├── clean_data/              # Annotated CSVs and quality report
    ├── normalized/              # Preprocessed splits
    ├── intent/                  # Intent checkpoint and reports
    ├── domain/                  # Domain checkpoint and report
    ├── ner/                     # Local NER checkpoint and report
    ├── ner_marbert/             # LoRA adapter, tokenizer, report
    ├── slot_filling/            # Oracle evaluation report
    └── requests/                # Created at runtime for saved requests
```

## Installation and usage

Open the directory containing `app.py` (named `data_preparation` in the delivered archive). Python 3.11 or 3.12 is recommended.

### Lightweight local mode

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements-local.txt
python -m streamlit run app.py
```

Select **Local baseline** in the dashboard. The delivered local checkpoints allow inference without downloading a transformer.

### MARBERTv2 LoRA mode

```bash
python -m pip install -r requirements-app.txt
python -m streamlit run app.py
```

Select **MARBERTv2 LoRA**. First inference requires access to the original [MARBERTv2 base model](https://huggingface.co/UBC-NLP/MARBERTv2). For an existing local download, set `MARBERTV2_BASE` to the base model directory. GPU acceleration is recommended; training is substantially more demanding than inference.

### Programmatic usage

```python
from marwan_pipeline import process_message

result = process_message(
    "عايز احجز تذكرة من القاهرة لإسكندرية بكرة",
    domain="Transportation",
    reference_date="2026-12-26",
)
print(result["intent"])
print(result["slots"])
```

The core loader may prefer the bundled MARBERT adapter; use the dashboard's local selector for lightweight inference.

### Tests and evaluation

```bash
python -m unittest discover -v
python audit_final_test.py
python slot_filling.py --data-dir output/normalized --reference-date 2026-12-26
```

Optional retraining: `python train_intent.py` for the intent baseline and `python train_ner.py` for MARBERTv2 LoRA (appropriate PyTorch/GPU environment required). Review script arguments with `--help` before overwriting saved artifacts.

**Dataset warning:** `prepare_dataset.py` rebuilds the original splits and can overwrite the delivered leakage-controlled test set. Preserve the delivered files and use `create_independent_test.py` only when intentionally rebuilding that test split. Keep model checkpoints and their matching preprocessing artifacts together.

## Team contributions

| Member | Responsibility |
| --- | --- |
| Nadia | Data collection/generation, annotation and dataset preparation |
| Mina | Egyptian dialect preprocessing, normalization and annotation alignment |
| Heba | Intent classification, model training and evaluation |
| Hamada | NER, BIO decoding and MARBERTv2 LoRA fine-tuning |
| Hend | Slot filling, old/new value disambiguation, context carryover, value normalization, missing fields and conflict detection, oracle evaluation |
| Marwan | Pipeline integration and structured JSON output |
| Ahmed | Streamlit interface, interactive clarification, request management and visualization |

The dialogue upgrade extends the integrated application with segmentation, confidence review and session state.

## Limitations and future work

- Synthetic data does not represent all real Egyptian dialect usage; collect consented, anonymized real requests and build a fresh benchmark.
- Improve NER generalization and rare entity coverage; evaluate the transformer on a new untouched test set.
- Extend number parsing to compound expressions (e.g. `ألف ونص`), normalize durations and old quantities, and validate unsupported dates/times more consistently. These are not fully supported in the delivered archive.
- Represent repeated products and quantities as linked lists instead of overwriting duplicate slot keys.
- Improve multi-intent segmentation, negation, cross-task references and shared slots.
- Calibrate confidence scores and add out-of-domain detection.
- Extend dialogue state to free-form multi-slot replies and persistent multi-session context.
- Add end-to-end metrics, normalized-value accuracy, dialogue success rate and latency benchmarks.
- Integrate authenticated business APIs and databases, with user authorization, privacy safeguards and transactional validation before real actions.

## Technologies

Python · Pandas · NumPy · scikit-learn · Joblib · PyTorch · Hugging Face Transformers · PEFT/LoRA · Streamlit · Regular Expressions · JSON · CSV

## Project notes

This is an academic prototype. Confirmed records are local JSON documents, not completed external transactions. The latest dialogue upgrade was unit-tested with local inference; full transformer inference and browser rendering were not reverified for that upgrade. Review dataset and model redistribution terms before public release, and exclude private request history and credentials from Git.

## Acknowledgments

Built as a collaborative Egyptian Arabic NLP project. The transformer backend builds on [UBC-NLP/MARBERTv2](https://huggingface.co/UBC-NLP/MARBERTv2) and the Hugging Face PEFT ecosystem.

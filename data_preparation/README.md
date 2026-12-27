# Egyptian Dialect to Structured Data

**Phase 1 · Data Engineering and Annotation**

*Prepared by Mina*

This project prepares 27,000 synthetic Egyptian Arabic messages for intent classification, named entity recognition (NER) and slot filling. The annotated CSV files are ready to use in `output/clean_data`.

## Quick start

Open the extracted `data_preparation` folder in VS Code. The preparation script and tests run offline with Python 3.10 or later and the Python standard library.

To rebuild the dataset and run all eight tests, run these commands from the project folder.

```bash
python prepare_dataset.py
python -m unittest -v
```

For a guided walkthrough, open `01_data_preparation.ipynb` in Jupyter or VS Code and select **Run All**. The notebook inspects the delivered files and does not regenerate or overwrite any split. To intentionally rebuild only the independent test set, run `python create_independent_test.py`.

## Dataset

Each row in `data/templates.csv` assigns one sentence pattern to a domain, intent and split. The file `data/values.json` supplies the allowed values for each field. The vocabulary combines selected terms from earlier project files with additional Egyptian expressions, sample names and numbers.

| Split | Base patterns | Messages | Share |
| --- | ---: | ---: | ---: |
| Training | 360 | 18,900 | 70% |
| Validation | 90 | 4,050 | 15% |
| Test | 90 | 4,050 | 15% |
| **Total** | **540** | **27,000** | **100%** |

The six domains are transportation, food, shopping, accommodation, healthcare and administrative appointments. Each domain contains 900 messages for each of the five intents.

| Intent | Example request in English |
| --- | --- |
| `Booking` | Reserve a train ticket for tomorrow. |
| `Order` | Send a taxi to my address. |
| `Inquiry` | How much does cancellation cost? |
| `Cancellation` | Cancel my reservation. |
| `Modification` | Move my appointment from 5 PM to 7 PM. |

Each base pattern belongs to a single split. Training includes 2,700 spelling and wording variants. Each variant links to its original message through `Parent_ID` and retains the original intent, domain and slot values.

## Read a training example

```python
from prepare_dataset import OUTPUT, read_csv, tokenize

row = next(read_csv(OUTPUT / "train_dataset.csv"))
print(row["Sentence"], row["Intent"])
print(list(zip(row["Tokens"], row["BIO_Tags"])))
print(row["Slots"])
assert tokenize(row["Sentence"]) == row["Tokens"]
```

Use `train_dataset.csv` for training, `validation_dataset.csv` for model selection and `test_dataset.csv` for final evaluation. The combined file `dataset.csv` preserves these assignments in the `Split` column. Use only `Sentence` as input to the intent classifier to prevent label leakage.

## Annotation guide

- **BIO tags.** `B-` marks the first token of an entity, `I-` marks each following token in that entity and `O` marks a token outside any entity.
- **Positions.** The `start` and `end` fields in `Entities` refer to token indices. Each pair in `Offsets` refers to character positions in the original sentence. Both use zero-based indices and exclude the end position.
- **Slot values.** `Slots` preserves the original wording. When a customer moves an appointment from 5 PM to 7 PM, `old_time` holds the previous time and `time` holds the requested time. Unspecified fields stay absent.
- **Token alignment.** If preprocessing changes token boundaries, realign the BIO tags before training the NER model.

The file `quality_report.json` summarizes the generated dataset. To measure performance on real requests, evaluate the model separately on anonymized messages from real users.

## Independent test set (leakage-controlled)

The delivered `output/clean_data/test_dataset.csv` is a separately generated held-out test set. It uses the existing test-only template group and a dedicated pool of new entity values. The original `train_dataset.csv` and `validation_dataset.csv` are retained unchanged.

To regenerate the independent test set after restoring the original train/validation files, run:

```bash
python create_independent_test.py
```

`prepare_dataset.py` rebuilds all splits from the original shared vocabulary and will overwrite the independent test set. Do not run it for this delivered version. Use `create_independent_test.py` to rebuild only the test split. The independent test generator validates sentence uniqueness, template IDs and normalized template shapes, entity-value separation from train/validation, and the consistency of Tokens, BIO tags, Entities, Slots, and Offsets. The audit results are recorded in `output/clean_data/quality_report.json`.


## Semantic review of the independent test set

The held-out test templates were reviewed by domain and intent. Test values are sampled by placeholder key (for example, food products only in food requests, footwear only in footwear requests, and hotel supplies only in accommodation requests), rather than from one generic pool per entity type. The restaurant booking template wording was corrected to request a table reservation. Every test row was revalidated for tokenization, BIO tags, entity spans, slots and character offsets. The train and validation CSV files were preserved byte-for-byte. See `output/clean_data/quality_report.json` for the audit summary.


## Phase 2 · Mina — Egyptian Dialect Processing & Text Normalization

Mina's module is deliberately limited to three files:

- `text_normalization.py`: one conservative normalization function and the small Egyptian spelling dictionary.
- `text_preprocessing.py`: the entry point for raw text (`preprocess_text`) and the annotated-CSV processor that rebuilds Tokens, BIO tags, Entities and Offsets.
- `evaluate_preprocessing.py`: compares source and normalized splits and checks label/entity preservation and token alignment.

### Run it

Run from this `data_preparation` folder:

```bash
python evaluate_preprocessing.py
```

The normalized copies are written to `output/normalized/`; the original files in `output/clean_data/` are read-only inputs and are not overwritten. The report is saved as `output/normalized/evaluation_report.json`.

### Connect to the next stages

For a new user message, Heba and Hamada should receive the same normalized text:

```python
from text_preprocessing import preprocess_text

model_input = preprocess_text(user_message)
# Pass model_input to both the Intent classifier and the NER model.
```

For the annotated datasets, use the matching normalized CSVs from `output/normalized/`. Do not normalize the text a second time in the Intent or NER modules. This keeps preprocessing in one place and prevents inconsistent tokenization.

### Evaluation scope

The report checks that Intent and Domain labels remain unchanged, entity counts/types/normalized values are preserved, and BIO tags and offsets align with the new tokens. It also reports how many sentences changed. It does **not** claim an increase in model Accuracy/F1: that comparison can only be measured after Heba's Intent model and Hamada's NER model are connected and evaluated on the same held-out examples. The rules are conservative; they do not invent missing words or rewrite a sentence's meaning. Synthetic source sentences that are semantically unnatural must be corrected in the data-generation/annotation stage, not hidden by normalization.

## Phase 3 · Heba — Intent Classification

Heba's stage uses the normalized `Sentence` column produced by Mina and predicts one of five labels: `Booking`, `Order`, `Inquiry`, `Cancellation`, or `Modification`. It deliberately does not use `Domain`, `Slots`, `Entities`, `BIO_Tags`, or any other annotation as model input, so labels cannot leak into the classifier.

Only two code files are added:

- `train_intent.py`: trains a TF-IDF word/character n-gram + LinearSVC baseline, reports Accuracy and macro/weighted F1, and saves confusion matrices. It also supports optional MARBERTv2 fine-tuning and comparison when `torch`, `transformers`, and model-download access are available.
- `intent_classifier.py`: loads the selected model, calls Mina's `preprocess_text()` once, and exposes `predict_intent(text)` for Marwan's pipeline and Ahmed's Streamlit interface.

### Train and evaluate the baseline

Run from this `data_preparation` folder:

```bash
pip install pandas scikit-learn joblib
python train_intent.py
```

To fine-tune MARBERTv2 and compare it with the baseline (requires a suitable GPU/CPU setup, `torch`, `transformers`, and access to download `UBC-NLP/MARBERTv2`):

```bash
pip install torch transformers
python train_intent.py --model both
```

The best model is selected using **validation macro-F1 only**. The test set is evaluated after training and is not used for model selection. Results and confusion matrices are saved under `output/intent/`.

### Use the classifier in the next stage

```python
from intent_classifier import predict_intent

result = predict_intent("عايز احجز تذكرة قطار بكرة")
print(result["intent"])
```

The result also contains `normalized_text`, per-class `scores`, and `score_type`. For the LinearSVC baseline, scores are decision margins, **not probabilities**. Heba's classifier returns only the Intent; Hamada's NER stage independently receives the same Mina-normalized text.


## Phase 4 · Hend — Slot Filling & Context Understanding

Hend's stage receives Mina-normalized text, the Intent predicted by Heba, and the entity list predicted by Hamada. It does not train a second Intent or NER model.

Only the three requested files are added:

- `slot_filling.py`: maps Hamada's entity types to project slots, checks required information by Intent/Domain, reuses prior slots only when the message explicitly refers to the previous request, and reports missing or conflicting values.
- `date_parser.py`: resolves supported Egyptian relative-date expressions when a reference date is supplied; unsupported or ambiguous expressions are kept unchanged.
- `time_parser.py`: converts clear time expressions (for example, `7 الصبح` and `2 الضهر`) to 24-hour time. Ambiguous times remain unchanged rather than being guessed.

### Run the evaluation

```bash
python slot_filling.py --data-dir output/normalized --reference-date 2026-12-26
```

The report is saved to `output/slot_filling/slot_filling_report.json`. This evaluation uses Nadia's gold `Entities` as an oracle input to test Hend's entity-to-slot mapping; it is **not** an end-to-end NER score. Full end-to-end evaluation must be repeated after Hamada's trained NER model is connected.

### Connect the stages

```python
from intent_classifier import predict_intent
from slot_filling import fill_slots

intent_result = predict_intent(user_text)  # Heba; returns normalized_text too
# entities = Hamada's NER output for intent_result["normalized_text"]
result = fill_slots(
    intent_result["normalized_text"], intent_result["intent"],
    entities, domain=detected_domain, context=previous_result,
    reference_date=today
)
```

`detected_domain` must come from the upstream domain source; Heba's current classifier predicts Intent only. `reference_date` should be the current date supplied by the backend, not a hard-coded date. The output contains `slots`, `raw_slots`, `missing_fields`, `unresolved_values`, `conflicts`, `follow_up_questions`, and `ready`.


## Phase 5 · Hamada — Named Entity Recognition (NER)

Hamada's NER stage uses the same Mina-normalized text and Nadia's BIO annotations. It trains a compact token-level `FeatureHasher + SGDClassifier` model and returns entities in the exact `{type, value, start, end}` structure consumed by Hend's `fill_slots()` function. A small Viterbi decoder now uses BIO transition probabilities estimated from the training split only. This reduces fragmented entities and invalid BIO sequences without changing the source datasets. Only two code files are used:

- `train_ner.py`: trains on `train_dataset.csv`, selects the decoder weight using validation only, evaluates the held-out test, and saves the model/report under `output/ner/`.
- `ner_model.py`: loads the saved model and exposes `predict_entities()`, `predict_and_fill()` and `predict_request()`. The last function connects Mina -> Heba Intent -> Hamada NER -> Hend Slot Filling.

Train from this folder with:

```bash
python train_ner.py
```

Example integrated call (pass the domain when known; Heba predicts Intent, not Domain):

```python
from ner_model import predict_request
result = predict_request(
    "عايز احجز تذكرة من القاهرة لإسكندرية بكرة الساعة 7 الصبح لشخصين",
    domain="Transportation",
    reference_date="2026-12-26",
)
print(result["intent_result"]["intent"])
print(result["entities"])
print(result["slot_filling"]["slots"])
```

NER evaluation uses exact entity-span Precision/Recall/F1 in addition to token metrics. With BIO sequence decoding, validation entity F1 is 0.9635 and held-out test entity F1 is 0.5124 (up from the previous 0.3563 baseline). The test CSV and original train/validation CSVs are preserved byte-for-byte. Error examples are included in `output/ner/ner_results.json`; remaining errors mainly involve unseen multi-token entity boundaries, reference codes, and ambiguous entity types. The model is improved but not production-ready: real-user performance still requires a separately annotated real Egyptian test set.

## Hamada NER update · MARBERTv2 + LoRA

The current `train_ner.py` now fine-tunes `UBC-NLP/MARBERTv2` for token classification using LoRA. The previous FeatureHasher checkpoint is retained under `output/ner/`; the new adapter is saved separately under `output/ner_marbert/` and does not overwrite the old model.

Install the additional packages in the same Python environment used by VS Code:

```bash
pip install transformers peft accelerate safetensors
```

Training requires a CUDA-enabled PyTorch installation for practical local training. The script intentionally stops if CUDA is unavailable, rather than silently starting a very slow CPU run. On a 4 GB RTX 3050 it starts with batch size 1, gradient accumulation 8, sequence length 128, FP16 and gradient checkpointing. If it runs out of GPU memory, use a smaller sequence length or train on a GPU with more VRAM; do not change the datasets to work around memory limits.

Run from this `data_preparation` directory:

```bash
python train_ner.py
```

The script loads **Train and Validation only**. It selects the best epoch using exact entity-level Validation F1, reports per-entity-type precision/recall/F1 and a small Validation error sample, and saves the best adapter. It deliberately does not load or evaluate the old Test split, because that split has already been inspected during development and is not a clean final benchmark.

`ner_model.py` automatically prefers `output/ner_marbert/` when a trained adapter exists. Until then, it falls back to the original `output/ner/ner_model.joblib`, preserving the existing pipeline. The same `predict_entities()` / `predict_request()` interface is retained, so Hend continues receiving `{type, value, start, end}` entities without a second NER implementation.

## Phase 6 · Marwan — Pipeline Integration & Structured JSON

Marwan's `marwan_pipeline.py` is the single application entry point. It calls the existing `ner_model.predict_request()` integration, which connects Mina normalization, Heba Intent, Hamada NER and Hend Slot Filling. It returns one JSON-serializable object containing the normalized text, intent, entities, slots, missing fields, unresolved values, conflicts and follow-up questions. It does not train or duplicate any model.

The caller must provide a domain when it is known: Heba's current classifier predicts Intent only, not Domain. The pipeline uses today's date by default, but accepts an explicit `reference_date` for reproducible date parsing.

Example:

```python
from marwan_pipeline import process_message

result = process_message(
    "عايز احجز تذكرة من القاهرة لإسكندرية بكرة الساعة 7 الصبح لشخصين",
    domain="Transportation",
    reference_date="2026-12-26",
)
print(result["intent"])
print(result["entities"])
print(result["slots"])
```

## Phase 7 · Ahmed — Streamlit User Interface

Ahmed's `app.py` provides a small Arabic interface for entering an Egyptian Arabic request and displaying the output from Marwan's pipeline. It shows the predicted Intent, extracted entities, filled slots, missing information, follow-up questions and full JSON. Domain is selected by the user because the current Intent classifier does not predict it.

Install the app dependencies in the same Python environment used for the project:

```bash
pip install -r requirements-app.txt
```

Run from this `data_preparation` folder:

```bash
streamlit run app.py
```

The Streamlit interface is a demonstration UI. It does not claim production deployment, persistent user sessions, database storage or multi-user authentication.

## Final handoff notes (26 Dec 2026)

- The delivered MARBERTv2 + LoRA checkpoint was selected using Validation Entity F1 (0.9735 at epoch 3). The recorded diagnostic Test run reported Entity Micro-F1 0.7910, Precision 0.7436 and Recall 0.8448. This Test split has already been inspected and must be treated as diagnostic, not as a fresh unbiased final benchmark.
- The saved classifier label map does not contain `I-REFERENCE`. The frozen model therefore cannot predict that label. The Test evaluator retains unsupported gold labels in scoring and reports this limitation; it does not fabricate a prediction or alter the checkpoint.
- Hend's standalone slot-filling report uses gold annotated entities (oracle NER). It measures the slot-mapping stage in isolation and must not be described as end-to-end pipeline accuracy. `evaluate_pipeline.py` is the predicted-NER-to-slot diagnostic and is restricted to Validation.
- The new Marwan/Ahmed integration files were syntax-checked and their lightweight pipeline contract tests passed. Full inference requires the local model artifacts and installed dependencies; the Streamlit UI requires `pip install -r requirements-app.txt`.


## Ahmed — Interactive Clarification & Request Management Dashboard

The Streamlit app is `app.py` in this `data_preparation` folder. Run it from this folder:

```powershell
python -m pip install -r requirements-app.txt
python -m streamlit run app.py
```

### Interactive clarification
- Every analyzed request is saved, even when fewer than six slots are available.
- When fewer than six useful slots are present, the app asks focused follow-up questions based on the selected domain.
- These six slots are a completion target for the demo, not a hard validation gate. The user can leave fields unanswered and continue to another request.
- The app keeps the original request and appends clarification replies before re-running the existing pipeline. It does not retrain any model.

### Request management dashboard
- Requests are stored locally in `output/requests_dashboard.sqlite3`.
- The dashboard lists request ID, creation/update time, domain, intent, slot count, and completion status.
- Users can filter by status, inspect request details, and export the visible list to CSV.
- Pending requests remain available in the chat tab for later clarification.

No additional model or training step is required for these two features.


## Iterative Slot Completion (Ahmed UI)

After each request analysis, the interface displays the number of filled slots out of six. If fewer than six are present, it shows a dedicated input box for the next missing slot. The user answers one question at a time; the answer is appended to the saved request, the same NLP pipeline is run again, and the interface asks for the next still-missing slot. The request is saved after every answer and is not blocked while incomplete. Once six slots are populated, the request status changes to `مكتمل`.

The six slot prompts are guided by the selected domain. If the domain is left unspecified, a general-purpose set of six fields is used. Slot completion depends on the NER/slot-filling models correctly recognizing the supplied answer; if a value is not recognized, the same field may remain pending.


## Clarification form update

The request detail view now displays all six guided slots and their filled/missing status. Instead of asking for only one value per submission, it displays input boxes for every currently missing slot in one Streamlit form. The user can fill several or all fields and submit them together. The pipeline then reprocesses the combined request and refreshes the slot table; if any values are not recognized or remain missing, only those fields are requested again. The pending-request selector has a stable widget key so reruns keep the current request selected.

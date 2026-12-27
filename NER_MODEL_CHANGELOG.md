# Hamada NER model update

## What changed
- Replaced the NER training entry point with MARBERTv2 + LoRA token classification.
- Kept the old FeatureHasher checkpoint untouched at `data_preparation/output/ner/ner_model.joblib` as the baseline.
- The new adapter is saved separately at `data_preparation/output/ner_marbert/`.
- Kept the public inference API in `ner_model.py`: `predict_entities`, `predict_and_fill`, and `predict_request`.
- `ner_model.py` prefers the MARBERTv2 adapter when it exists, otherwise it safely falls back to the old baseline checkpoint.
- Training reads Train and Validation only. It does not load, inspect, or score the current Test split.
- Best epoch is selected using exact entity-level Validation F1. The report includes per-entity-type Precision/Recall/F1 and validation-only error examples.

## Why this is relevant
The previous model's Validation Entity F1 was much higher than its Test Entity F1, and the reviewed errors showed incomplete multiword spans, fragmented dates, missed reference codes, and missed person-name tokens. MARBERTv2 provides contextual token representations; LoRA reduces the number of trainable parameters to fit a small GPU more comfortably. This is a model experiment, not a guaranteed accuracy improvement.

## Local training requirements
The RTX 3050 in the user's computer has 4 GB VRAM. The current Python environment reported CPU-only PyTorch, so training cannot start until a CUDA-enabled PyTorch build is installed. Additional packages:

```bash
pip install transformers peft accelerate safetensors
```

Then, from `data_preparation`:

```bash
python train_ner.py
```

Default starting configuration: LoRA rank 8, batch size 1, gradient accumulation 8, max sequence length 128, FP16, gradient checkpointing, 3 epochs with early stopping based on Validation Entity F1.

## Verification performed in this environment
- Python syntax compilation passed for `train_ner.py` and `ner_model.py`.
- The old baseline model still loads through `NERModel` and returns entities for a sample sentence.
- MARBERTv2 training was not run because this environment does not have CUDA-enabled PyTorch and model training dependencies/weights are not available here. No new accuracy or F1 is claimed.

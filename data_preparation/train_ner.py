"""Fine-tune MARBERTv2 for Egyptian Arabic NER with LoRA.

Uses Train for fitting and Validation for model selection/early stopping.
The existing FeatureHasher model is left untouched in output/ner/.
Test is loaded only when --evaluate-test is explicitly supplied; this path never trains or selects a model.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from text_preprocessing import preprocess_text
from text_normalization import tokenize

MODEL_NAME = "UBC-NLP/MARBERTv2"
DEFAULT_DATA = Path("output/normalized")
DEFAULT_OUTPUT = Path("output/ner_marbert")
MAX_LENGTH = 128


# Kept for backwards compatibility with the previously trained baseline model.
def token_features(tokens: list[str], index: int) -> dict:
    word = tokens[index].lower()
    raw = {"word": word, "prefix2": word[:2], "prefix3": word[:3],
           "suffix2": word[-2:], "suffix3": word[-3:],
           "is_digit": str(tokens[index].isdigit()),
           "is_punct": str(len(tokens[index]) == 1 and not tokens[index].isalnum()),
           "at_start": str(index == 0), "at_end": str(index == len(tokens) - 1),
           "prefix4": word[:4], "suffix4": word[-4:]}
    for offset in (-2, -1, 1, 2):
        j = index + offset
        if 0 <= j < len(tokens):
            raw[f"word{offset}"] = tokens[j].lower()
    return {f"{key}={value}": 1.0 for key, value in raw.items()}


def repair_bio(tags):
    fixed, previous = [], "O"
    for tag in tags:
        if tag.startswith("I-") and previous not in {"B-" + tag[2:], "I-" + tag[2:]}:
            tag = "B-" + tag[2:]
        fixed.append(tag)
        previous = tag
    return fixed


def entities_from_tags(tokens, tags):
    tags = repair_bio(tags)
    entities, active_type, start = [], None, None
    for i, tag in enumerate(tags + ["O"]):
        if tag == "O":
            if active_type is not None:
                entities.append((active_type, start, i, " ".join(tokens[start:i])))
                active_type, start = None, None
            continue
        prefix, entity_type = tag.split("-", 1)
        if prefix == "B" or entity_type != active_type:
            if active_type is not None:
                entities.append((active_type, start, i, " ".join(tokens[start:i])))
            active_type, start = entity_type, i
    return entities


def decode_bio(scores, classes, transitions, weight=0.2):
    n_tokens, n_labels = scores.shape
    if not n_tokens:
        return []
    dp = np.full((n_tokens, n_labels), -1e18)
    back = np.zeros((n_tokens, n_labels), dtype=int)
    for j, label in enumerate(classes):
        if not label.startswith("I-"):
            dp[0, j] = scores[0, j]
    for position in range(1, n_tokens):
        candidates = dp[position - 1][:, None] + weight * transitions
        back[position] = candidates.argmax(axis=0)
        dp[position] = scores[position] + candidates.max(axis=0)
    last = int(dp[-1].argmax())
    path = [last]
    for position in range(n_tokens - 1, 0, -1):
        last = int(back[position, last])
        path.append(last)
    return [classes[index] for index in reversed(path)]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_split(path: Path):
    frame = pd.read_csv(path).fillna("")
    examples = []
    for row in frame.to_dict("records"):
        sentence = preprocess_text(str(row["Sentence"]))
        words = tokenize(sentence)
        tags = json.loads(row["BIO_Tags"])
        if len(words) != len(tags):
            raise ValueError(f"Token/BIO mismatch in row {row.get('ID', 'unknown')}: {len(words)} words vs {len(tags)} tags")
        examples.append({"words": words, "tags": tags})
    return examples


def build_label_maps(examples):
    labels = sorted({tag for item in examples for tag in item["tags"]} | {"O"})
    return labels, {label: i for i, label in enumerate(labels)}, {i: label for i, label in enumerate(labels)}


class NERDataset(torch.utils.data.Dataset):
    def __init__(self, examples, tokenizer, label2id, max_length=MAX_LENGTH):
        self.items = []
        self.word_counts = []
        for item in examples:
            encoded = tokenizer(item["words"], is_split_into_words=True,
                                truncation=True, max_length=max_length,
                                add_special_tokens=True)
            word_ids = encoded.word_ids()
            aligned = []
            previous = None
            for word_id in word_ids:
                if word_id is None:
                    aligned.append(-100)
                elif word_id != previous:
                    aligned.append(label2id[item["tags"][word_id]])
                else:
                    # Score each original whitespace-token once; subword tails are ignored.
                    aligned.append(-100)
                previous = word_id
            self.items.append({"input_ids": encoded["input_ids"],
                               "attention_mask": encoded["attention_mask"],
                               "labels": aligned})
            self.word_counts.append(sum(x != -100 for x in aligned))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def exact_entity_metrics(gold_sequences, pred_sequences):
    gold_set, pred_set = set(), set()
    token_gold, token_pred = [], []
    for row, (gold, pred) in enumerate(zip(gold_sequences, pred_sequences)):
        token_gold.extend(gold)
        token_pred.extend(pred)
        for target, output, destination in ((gold, gold_set, gold_set), (pred, pred_set, pred_set)):
            active, start = None, None
            for i, tag in enumerate(target + ["O"]):
                if tag == "O":
                    if active is not None:
                        destination.add((row, active, start, i))
                        active, start = None, None
                    continue
                prefix, entity_type = tag.split("-", 1)
                if prefix == "B" or entity_type != active:
                    if active is not None:
                        destination.add((row, active, start, i))
                    active, start = entity_type, i
        # sets above are filled independently from each sequence
    tp = len(gold_set & pred_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    per_type = {}
    entity_types = sorted({item[1] for item in gold_set | pred_set})
    for entity_type in entity_types:
        gold_type = {item for item in gold_set if item[1] == entity_type}
        pred_type = {item for item in pred_set if item[1] == entity_type}
        matched = len(gold_type & pred_type)
        p = matched / len(pred_type) if pred_type else 0.0
        r = matched / len(gold_type) if gold_type else 0.0
        per_type[entity_type] = {
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "support": len(gold_type),
        }
    return {
        "token_accuracy": round(accuracy_score(token_gold, token_pred), 4),
        "token_macro_f1": round(f1_score(token_gold, token_pred, average="macro", zero_division=0), 4),
        "entity_precision": round(precision, 4),
        "entity_recall": round(recall, 4),
        "entity_micro_f1": round(f1, 4),
        "gold_entities": len(gold_set),
        "predicted_entities": len(pred_set),
        "exact_entity_matches": tp,
        "per_entity_type": per_type,
    }


def evaluate(model, loader, id2label, device):
    model.eval()
    gold_all, pred_all = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits.argmax(dim=-1).cpu().tolist()
            labels = labels.tolist()
            for gold_row, pred_row in zip(labels, logits):
                gold_seq, pred_seq = [], []
                for gold_id, pred_id in zip(gold_row, pred_row):
                    if gold_id != -100:
                        gold_seq.append(id2label[gold_id])
                        pred_seq.append(id2label[pred_id])
                if gold_seq:
                    gold_all.append(gold_seq)
                    pred_all.append(pred_seq)
    return exact_entity_metrics(gold_all, pred_all), gold_all, pred_all



def evaluate_test_without_training(model, examples, tokenizer, id2label, device, max_length):
    """Evaluate the frozen checkpoint while preserving gold BIO tags absent from its label head.

    The model cannot predict labels that were not part of its trained classifier.
    Those gold labels are nevertheless retained in the metrics, so the report
    transparently reflects this limitation instead of silently dropping them.
    """
    model.eval()
    gold_all, pred_all = [], []
    with torch.no_grad():
        for example in examples:
            encoded = tokenizer(
                example["words"],
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=True,
                return_tensors="pt",
            )
            word_ids = encoded.word_ids(batch_index=0)
            model_inputs = {
                key: value.to(device)
                for key, value in encoded.items()
                if key in {"input_ids", "attention_mask", "token_type_ids"}
            }
            predicted_ids = model(**model_inputs).logits.argmax(dim=-1)[0].cpu().tolist()

            gold_seq, pred_seq = [], []
            previous_word_id = None
            for position, word_id in enumerate(word_ids):
                if word_id is None or word_id == previous_word_id:
                    previous_word_id = word_id
                    continue
                # Keep the original gold tag as a string, even if the trained
                # classifier has no output class for it.
                gold_seq.append(example["tags"][word_id])
                pred_seq.append(id2label[predicted_ids[position]])
                previous_word_id = word_id

            if gold_seq:
                gold_all.append(gold_seq)
                pred_all.append(pred_seq)

    metrics = exact_entity_metrics(gold_all, pred_all)
    missing_gold_labels = sorted({
        tag
        for sequence in gold_all
        for tag in sequence
        if tag not in set(id2label.values())
    })
    metrics["gold_labels_not_supported_by_classifier"] = missing_gold_labels
    metrics["note"] = (
        "Unsupported gold labels were retained in scoring. The frozen model cannot "
        "predict these labels because they are absent from its classifier; no labels "
        "were added and no training was performed."
    )
    return metrics, gold_all, pred_all


def main():
    parser = argparse.ArgumentParser(description="Fine-tune MARBERTv2 + LoRA for Egyptian Arabic NER.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--allow-cpu", action="store_true", help="Allow slow CPU training; GPU is strongly recommended.")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate the already-selected checkpoint on Test only; performs no training.")
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("CUDA is not available in this Python environment. Install a CUDA-enabled PyTorch build first, then rerun. Use --allow-cpu only for a very slow smoke test.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 3.5:
            raise SystemExit(f"Detected only {vram_gb:.1f} GB VRAM. Use Colab or a smaller encoder; training is likely to run out of memory.")

    try:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                                  DataCollatorForTokenClassification, get_linear_schedule_with_warmup)
    except ImportError as exc:
        raise SystemExit("Missing training packages. Install with: pip install transformers peft accelerate safetensors") from exc

    seed_everything(42)
    data_dir, output_dir = Path(args.data_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.evaluate_test:
        # Evaluation-only path: load the frozen best checkpoint and Test split.
        # No optimizer, training loop, or model-selection step is run here.
        config_path = output_dir / "ner_config.json"
        if not config_path.exists():
            raise SystemExit(f"Missing {config_path}. Train MARBERTv2 first.")
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        if not (output_dir / "adapter_config.json").exists():
            raise SystemExit(f"Missing LoRA adapter in {output_dir}. Check that training completed and saved the best checkpoint.")
        labels = saved_config["labels"]
        label2id = {str(k): int(v) for k, v in saved_config["label2id"].items()}
        id2label = {int(k): str(v) for k, v in saved_config["id2label"].items()}
        tokenizer = AutoTokenizer.from_pretrained(output_dir, use_fast=True)
        test_examples = read_split(data_dir / "test_dataset.csv")

        # Load the exact saved classifier shape. Test gold tags are evaluated as
        # strings, so labels absent from this historical classifier do not crash
        # dataset construction and are not silently discarded.
        base_model = AutoModelForTokenClassification.from_pretrained(
            saved_config.get("model_name", MODEL_NAME), num_labels=len(labels),
            id2label=id2label, label2id=label2id
        )
        model = PeftModel.from_pretrained(base_model, output_dir).to(device).eval()
        test_metrics, _, _ = evaluate_test_without_training(
            model, test_examples, tokenizer, id2label, device,
            int(saved_config.get("max_length", args.max_length))
        )
        test_report = {
            "model": "MARBERTv2 + LoRA Token Classification",
            "base_model": saved_config.get("model_name", MODEL_NAME),
            "device": str(device),
            "selected_epoch": saved_config.get("best_epoch"),
            "selection_metric": "validation entity_micro_f1",
            "validation_entity_f1_at_selection": saved_config.get("validation", {}).get("entity_micro_f1"),
            "test_sentences": len(test_examples),
            "test_metrics": test_metrics,
             "training_performed": False,
            "checkpoint_modified": False,
            "test_used_for_model_selection": False,
            "warning": "This is a one-time final evaluation. Do not use these Test results to tune the model or rules. If this split was previously inspected during development, treat it as diagnostic and create a fresh independent Test set for an unbiased final claim."
        }
        result_path = output_dir / "ner_test_results.json"
        result_path.write_text(json.dumps(test_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(test_report, ensure_ascii=False, indent=2))
        print(f"Saved Test evaluation to: {result_path}")
        return

    # Training/model-selection path deliberately loads Train and Validation only.
    # Test is not touched unless --evaluate-test is explicitly supplied.
    train_examples = read_split(data_dir / "train_dataset.csv")
    val_examples = read_split(data_dir / "validation_dataset.csv")
    labels, label2id, id2label = build_label_maps(train_examples)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    train_ds = NERDataset(train_examples, tokenizer, label2id, args.max_length)
    val_ds = NERDataset(val_examples, tokenizer, label2id, args.max_length)
    collator = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8 if device.type == "cuda" else None)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    base_model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label=id2label, label2id=label2id
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        task_type=TaskType.TOKEN_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        modules_to_save=["classifier"],
    )
    model = get_peft_model(base_model, lora_config).to(device)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.learning_rate, weight_decay=0.01)
    updates_per_epoch = max(1, (len(train_loader) + args.grad_accum - 1) // args.grad_accum)
    total_steps = updates_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    use_fp16 = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_f1, best_epoch, stale_epochs = -1.0, 0, 0
    history = []
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            total_loss += float(loss.detach().cpu()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        val_metrics, val_gold, val_pred = evaluate(model, val_loader, id2label, device)
        record = {"epoch": epoch, "train_loss": round(total_loss / max(1, len(train_loader)), 4),
                  "validation": val_metrics}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))
        if val_metrics["entity_micro_f1"] > best_f1:
            best_f1, best_epoch, stale_epochs = val_metrics["entity_micro_f1"], epoch, 0
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            (output_dir / "ner_config.json").write_text(json.dumps({
                "model_name": MODEL_NAME, "labels": labels, "label2id": label2id,
                "id2label": id2label, "max_length": args.max_length,
                "best_epoch": best_epoch, "validation": val_metrics,
                "selection_metric": "validation entity_micro_f1",
                "test_loaded_or_used": False,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    # Re-evaluate the selected checkpoint for a compact, validation-only error audit.
    best_adapter = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label=id2label, label2id=label2id
    )
    best_model = PeftModel.from_pretrained(best_adapter, output_dir).to(device).eval()
    best_val_metrics, val_gold, val_pred = evaluate(best_model, val_loader, id2label, device)
    error_examples = []
    for example, gold_tags, pred_tags in zip(val_examples, val_gold, val_pred):
        if gold_tags != pred_tags and len(error_examples) < 30:
            error_examples.append({"sentence": " ".join(example["words"]),
                                   "gold_tags": gold_tags, "predicted_tags": pred_tags})

    report = {"model": "MARBERTv2 + LoRA Token Classification",
              "base_model": MODEL_NAME, "device": str(device),
              "training_sentences": len(train_examples), "validation_sentences": len(val_examples),
              "test_used": False, "best_epoch": best_epoch,
              "best_validation_entity_f1": round(best_f1, 4),
              "best_validation_metrics": best_val_metrics,
              "validation_error_examples": error_examples,
              "history": history,
              "notes": ["Test split was not loaded or evaluated.",
                        "Original FeatureHasher model under output/ner/ was not overwritten.",
                        "Subword labels are applied to the first subword only; other pieces are ignored for loss and scoring."]}
    (output_dir / "ner_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved best validation checkpoint to: {output_dir}")


if __name__ == "__main__":
    main()

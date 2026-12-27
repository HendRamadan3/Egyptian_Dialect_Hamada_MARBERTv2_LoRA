"""Train and evaluate the Intent classifier using Mina's normalized text."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

LABELS = ["Booking", "Order", "Inquiry", "Cancellation", "Modification"]


def load_split(data_dir: Path, split: str) -> tuple[list[str], list[str]]:
    path = data_dir / f"{split}_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run Mina's preprocessing first.")
    df = pd.read_csv(path)
    required = {"Sentence", "Intent"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path.name} must contain {sorted(required)}")
    df = df.dropna(subset=["Sentence", "Intent"])
    unknown = sorted(set(df["Intent"].astype(str)) - set(LABELS))
    if unknown:
        raise ValueError(f"Unknown Intent labels in {path.name}: {unknown}")
    return df["Sentence"].astype(str).tolist(), df["Intent"].astype(str).tolist()


def build_baseline() -> Pipeline:
    # Word n-grams capture request phrases; character n-grams handle dialect spelling variants.
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100_000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=150_000)),
    ])
    return Pipeline([("features", features), ("classifier", LinearSVC(class_weight="balanced"))])


def evaluate_predictions(pred: list[str], y: list[str], split: str, output_dir: Path) -> dict:
    report = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y, pred, labels=LABELS)
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(output_dir / f"{split}_confusion_matrix.csv", encoding="utf-8-sig")
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y, pred, labels=LABELS, average="weighted", zero_division=0)), 4),
        "classification_report": report,
    }



def evaluate(model, x: list[str], y: list[str], split: str, output_dir: Path) -> dict:
    return evaluate_predictions(model.predict(x), y, split, output_dir)


def train_marbert(x_train: list[str], y_train: list[str], x_val: list[str], y_val: list[str],
                  model_dir: Path, epochs: int = 3, batch_size: int = 16):
    """Optional MARBERTv2 fine-tuning. Requires torch + transformers + model download access."""
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError as exc:
        raise RuntimeError("MARBERT needs optional packages: pip install torch transformers") from exc

    model_name = "UBC-NLP/MARBERTv2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    label_to_id = {label: i for i, label in enumerate(LABELS)}
    id_to_label = {i: label for label, i in label_to_id.items()}

    class TextDataset(Dataset):
        def __init__(self, texts, labels):
            self.encodings = tokenizer(texts, truncation=True, padding="max_length", max_length=128)
            self.labels = [label_to_id[label] for label in labels]
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, index):
            item = {key: torch.tensor(value[index]) for key, value in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[index])
            return item

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), label2id=label_to_id, id2label=id_to_label
    ).to(device)
    train_loader = DataLoader(TextDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TextDataset(x_val, y_val), batch_size=batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best_f1 = -1.0
    model_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        predictions, actual = [], []
        with torch.no_grad():
            for batch in val_loader:
                labels = batch.pop("labels").numpy().tolist()
                batch = {key: value.to(device) for key, value in batch.items()}
                logits = model(**batch).logits
                predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())
                actual.extend(labels)
        pred_labels = [id_to_label[int(i)] for i in predictions]
        true_labels = [id_to_label[int(i)] for i in actual]
        score = f1_score(true_labels, pred_labels, labels=LABELS, average="macro", zero_division=0)
        print(f"MARBERT epoch {epoch + 1}/{epochs} - validation macro-F1: {score:.4f}")
        if score > best_f1:
            best_f1 = float(score)
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

    # Reload the best validation checkpoint before returning it.
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    return model, tokenizer, device


def predict_marbert(model, tokenizer, device, texts: list[str], batch_size: int = 32) -> list[str]:
    import torch
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], truncation=True, padding=True,
                              max_length=128, return_tensors="pt")
            batch = {key: value.to(device) for key, value in batch.items()}
            ids = model(**batch).logits.argmax(dim=1).cpu().tolist()
            predictions.extend(LABELS[int(i)] for i in ids)
    return predictions

def main() -> None:
    parser = argparse.ArgumentParser(description="Train Heba's Egyptian Arabic Intent classifier.")
    parser.add_argument("--data-dir", default="output/normalized", help="Mina's normalized CSV folder")
    parser.add_argument("--output-dir", default="output/intent", help="Where model and metrics are saved")
    parser.add_argument("--model", choices=["baseline", "marbert", "both"], default="baseline",
                        help="Use the compact ML baseline, MARBERTv2, or compare both")
    parser.add_argument("--epochs", type=int, default=3, help="MARBERT epochs")
    args = parser.parse_args()

    data_dir, output_dir = Path(args.data_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train = load_split(data_dir, "train")
    x_val, y_val = load_split(data_dir, "validation")
    x_test, y_test = load_split(data_dir, "test")

    if set(x_train) & set(x_val) or set(x_train) & set(x_test) or set(x_val) & set(x_test):
        raise ValueError("Duplicate sentences detected across data splits.")
    for split_name, labels in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        if set(labels) != set(LABELS):
            raise ValueError(f"{split_name} does not contain all five Intent labels.")

    results, validation_scores, test_scores = {}, {}, {}
    if args.model in {"baseline", "both"}:
        baseline = build_baseline().fit(x_train, y_train)
        validation_scores["baseline"] = evaluate(baseline, x_val, y_val, "baseline_validation", output_dir)
        test_scores["baseline"] = evaluate(baseline, x_test, y_test, "baseline_test", output_dir)
        joblib.dump(baseline, output_dir / "intent_baseline.joblib")

    if args.model in {"marbert", "both"}:
        marbert, tokenizer, device = train_marbert(
            x_train, y_train, x_val, y_val, output_dir / "marbert_model", epochs=args.epochs
        )
        val_pred = predict_marbert(marbert, tokenizer, device, x_val)
        test_pred = predict_marbert(marbert, tokenizer, device, x_test)
        validation_scores["marbert"] = evaluate_predictions(val_pred, y_val, "marbert_validation", output_dir)
        test_scores["marbert"] = evaluate_predictions(test_pred, y_test, "marbert_test", output_dir)

    # Model selection uses validation macro-F1 only; the test set is never used to select a model.
    selected = max(validation_scores, key=lambda name: validation_scores[name]["macro_f1"])
    config = {
        "model_type": selected,
        "labels": LABELS,
        "input_column": "Sentence",
        "preprocessing": "Mina preprocess_text from text_preprocessing.py",
        "selection_metric": "validation_macro_f1",
        "selected_validation_macro_f1": validation_scores[selected]["macro_f1"],
        "models": {name: {"validation": {k: v for k, v in val.items() if k != "classification_report"},
                          "test": {k: v for k, v in test_scores[name].items() if k != "classification_report"}}
                   for name, val in validation_scores.items()},
    }
    (output_dir / "model_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    results = {"train_rows": len(x_train), "validation_rows": len(x_val), "test_rows": len(x_test),
               "validation": validation_scores, "test": test_scores, "selected_model": selected}
    (output_dir / "intent_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"validation": {k: v["macro_f1"] for k, v in validation_scores.items()},
                      "test": {k: v["macro_f1"] for k, v in test_scores.items()},
                      "selected_model": selected}, ensure_ascii=False, indent=2))
    print(f"Saved intent model artifacts in: {output_dir}")


if __name__ == "__main__":
    main()

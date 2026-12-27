"""Inference interface shared by the backend and frontend integration."""
from __future__ import annotations

import json
from pathlib import Path
import joblib

from text_preprocessing import preprocess_text

DEFAULT_MODEL_DIR = Path("output/intent")


class IntentClassifier:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "model_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Model config not found: {config_path}. Run train_intent.py first.")
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.model_type = self.config["model_type"]
        self.labels = self.config["labels"]

        if self.model_type == "baseline":
            model_path = self.model_dir / "intent_baseline.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Baseline model not found: {model_path}")
            self.model = joblib.load(model_path)
        elif self.model_type == "marbert":
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
            except ImportError as exc:
                raise RuntimeError("Loading MARBERT requires: pip install torch transformers") from exc
            marbert_dir = self.model_dir / "marbert_model"
            self.tokenizer = AutoTokenizer.from_pretrained(marbert_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(marbert_dir)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device).eval()
            self.torch = torch
        else:
            raise ValueError(f"Unsupported saved model type: {self.model_type}")

    def predict(self, text: str) -> dict:
        """Normalize once through Mina's module, then return the predicted Intent."""
        normalized_text = preprocess_text(text)
        if not normalized_text:
            raise ValueError("Input text is empty after preprocessing.")

        if self.model_type == "baseline":
            label = str(self.model.predict([normalized_text])[0])
            values = self.model.decision_function([normalized_text])[0]
            scores = {str(name): round(float(score), 4) for name, score in zip(self.model.classes_, values)}
            score_type = "decision_margin_not_probability"
        else:
            batch = self.tokenizer(normalized_text, truncation=True, padding=True, max_length=128, return_tensors="pt")
            batch = {key: value.to(self.device) for key, value in batch.items()}
            with self.torch.no_grad():
                probabilities = self.torch.softmax(self.model(**batch).logits, dim=1)[0].cpu().tolist()
            scores = {name: round(float(value), 4) for name, value in zip(self.labels, probabilities)}
            label = max(scores, key=scores.get)
            score_type = "softmax_probability"

        return {"intent": label, "normalized_text": normalized_text, "scores": scores, "score_type": score_type}


_default_classifier: IntentClassifier | None = None


def predict_intent(text: str) -> dict:
    """Simple function for Marwan's pipeline and Ahmed's Streamlit app."""
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = IntentClassifier()
    return _default_classifier.predict(text)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predict one Egyptian Arabic request Intent.")
    parser.add_argument("text", help="Egyptian Arabic user message")
    args = parser.parse_args()
    print(predict_intent(args.text))

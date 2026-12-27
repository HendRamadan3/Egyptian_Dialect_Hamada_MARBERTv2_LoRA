"""Hamada NER inference, directly connected to Hend slot filling."""
from __future__ import annotations

from pathlib import Path
import re
import joblib

from text_preprocessing import preprocess_text
from text_normalization import tokenize
from train_ner import token_features, repair_bio, entities_from_tags, decode_bio

DEFAULT_MODEL = Path("output/ner_marbert")
LEGACY_MODEL = Path("output/ner/ner_model.joblib")


class NERModel:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL):
        path = Path(model_path)
        self.backend = "baseline"
        self.device = "cpu"
        self.transformer = None
        self.tokenizer = None
        self.max_length = 128

        # Prefer the new MARBERTv2 adapter when present; otherwise retain the
        # existing FeatureHasher checkpoint as a safe fallback.
        if path == DEFAULT_MODEL and not (path / "adapter_config.json").exists() and LEGACY_MODEL.exists():
            path = LEGACY_MODEL
        if path.is_dir() and (path / "adapter_config.json").exists():
            import json
            import torch
            from peft import PeftModel
            from transformers import AutoModelForTokenClassification, AutoTokenizer

            config = json.loads((path / "ner_config.json").read_text(encoding="utf-8"))
            base_name = config["model_name"]
            self.labels = config["labels"]
            self.max_length = int(config.get("max_length", 128))
            self.tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
            base = AutoModelForTokenClassification.from_pretrained(
                base_name, num_labels=len(self.labels),
                id2label={i: label for i, label in enumerate(self.labels)},
                label2id={label: i for i, label in enumerate(self.labels)},
            )
            self.transformer = PeftModel.from_pretrained(base, path)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.transformer.to(self.device).eval()
            self.backend = "marbertv2_lora"
            self.vectorizer = self.model = None
            self.entity_lexicon = {}
            self.transition_scores = None
            self.transition_weight = 0.0
            return

        if not path.exists():
            raise FileNotFoundError(f"NER model not found: {path}. Train MARBERTv2 with python train_ner.py, or restore {LEGACY_MODEL}.")
        artifact = joblib.load(path)
        self.vectorizer = artifact["vectorizer"]
        self.model = artifact["model"]
        self.labels = artifact["labels"]
        self.entity_lexicon = artifact.get("entity_lexicon", {})
        self.transition_scores = artifact.get("transition_scores")
        self.transition_weight = artifact.get("transition_weight", 0.0)

    def _entity_value(self, tokens: list[str], entity_type: str) -> str:
        """Restore annotated values when Arabic attached prepositions split token boundaries."""
        lexicon = self.entity_lexicon.get(entity_type, {})
        key = tuple(tokens)
        if entity_type in {"PASSENGERS", "GUESTS", "QUANTITY"} and tokens and tokens[0].startswith("ل") and len(tokens[0]) > 1:
            stripped = (tokens[0][1:], *tokens[1:])
            return lexicon.get(stripped, " ".join(stripped))
        if key in lexicon:
            return lexicon[key]
        if tokens and len(tokens[0]) > 1 and tokens[0][0] in "لبوفك":
            stripped = (tokens[0][1:], *tokens[1:])
            if stripped in lexicon:
                return lexicon[stripped]
        value = " ".join(tokens)
        return re.sub(r"\s*([-/:])\s*", r"\1", value)

    @staticmethod
    def _repair_known_patterns(tokens: list[str], tags: list[str]) -> list[str]:
        """Recover high-precision structured patterns and common multi-token boundaries.

        Rules are format/grammar based (not a lookup of held-out entity values), so
        unseen booking IDs and relative-date endings can be recovered safely.
        """
        tags = list(tags)
        # Booking/reference IDs: ZX - 81093, ZX-81093, or ZX 81093.
        for i, token in enumerate(tokens):
            if token.upper() == "ZX":
                j = i + 1
                if j < len(tokens) and tokens[j] in {"-", "–", "—"}:
                    j += 1
                if j < len(tokens) and re.fullmatch(r"\d{4,12}", tokens[j]):
                    tags[i] = "B-REFERENCE"
                    for k in range(i + 1, j + 1):
                        tags[k] = "I-REFERENCE"

        # Attach temporal endings that the model sometimes separates from DATE.
        date_endings = {"الحالي", "الحالية", "القادم", "القادمة", "الجاي", "الجايه", "التالي", "التالية"}
        for i, tag in enumerate(tags):
            if tag.startswith(("B-DATE", "I-DATE")):
                j = i + 1
                while j < len(tokens) and tokens[j] in {"اللي", "بعد", "من"}:
                    tags[j] = "I-DATE"
                    j += 1
                if j < len(tokens) and tokens[j] in date_endings:
                    tags[j] = "I-DATE"

        # Complete frequent domain compounds without changing entity type.
        continuations = {
            "SERVICE": {"دم", "نوم", "متابعة", "المركزي", "المنزلي", "بحرية"},
            "FACILITY": {"المركزي", "المركزية"},
            "PRODUCT": {"دم", "رومي", "مشوية", "جلدي", "لاسلكي"},
            "PREFERENCE": {"كاتشب", "سكر", "شطة", "بصل"},
        }
        for i, tag in enumerate(tags[:-1]):
            if tag.startswith(("B-", "I-")):
                entity_type = tag.split("-", 1)[1]
                nxt = i + 1
                if tags[nxt] == "O" and tokens[nxt] in continuations.get(entity_type, set()):
                    tags[nxt] = "I-" + entity_type

        # Date phrases such as "الخميس بعد القادم" may be split by the token model.
        weekdays = {"السبت", "الاحد", "الأحد", "الاتنين", "الاثنين", "التلات", "الثلاثاء",
                    "الاربع", "الأربعاء", "الخميس", "الجمعة"}
        for i, token in enumerate(tokens[:-1]):
            if token in weekdays and i + 1 < len(tokens) and tokens[i + 1] in {"بعد", "اللي"}:
                end = min(len(tokens), i + 4)
                tags[i] = "I-DATE" if i > 0 and tags[i - 1].endswith("DATE") else "B-DATE"
                for j in range(i + 1, end):
                    if tokens[j] in {"،", ",", "؟", "?"}:
                        break
                    tags[j] = "I-DATE"

        # Strong syntactic cue for a person's name ("باسم فلان فلان").
        for i, token in enumerate(tokens[:-2]):
            if token in {"باسم", "باسمِ"} and i + 2 < len(tokens):
                tags[i + 1] = "B-PERSON"
                tags[i + 2] = "I-PERSON"

        # Route syntax gives a reliable role to a multiword city span.
        for i, token in enumerate(tokens):
            if token == "مدينة":
                end = i + 1
                while end < len(tokens) and end <= i + 4 and tokens[end] not in {"لحد", "الى", "إلى", "من", "في", "،", ",", "؟", "?"}:
                    end += 1
                if end > i + 1 and i > 0 and tokens[i - 1] == "من":
                    tags[i] = "B-ORIGIN"
                    for j in range(i + 1, end): tags[j] = "I-ORIGIN"
                elif end > i + 1:
                    tags[i] = "B-LOCATION"
                    for j in range(i + 1, end): tags[j] = "I-LOCATION"

        # Keep a locative prefix as part of an already detected place span.
        for i, token in enumerate(tokens[:-1]):
            if token in {"ميدان", "منطقة", "شارع"} and tags[i] == "O":
                next_type = tags[i + 1].split("-", 1)[-1] if tags[i + 1] != "O" else ""
                if next_type in {"LOCATION", "ORIGIN", "DESTINATION"}:
                    tags[i] = "B-" + next_type
                    if tags[i + 1].startswith("B-"):
                        tags[i + 1] = "I-" + next_type
        return repair_bio(tags)

    def _predict_normalized(self, normalized: str, intent: str | None = None) -> dict:
        tokens = tokenize(normalized)
        if self.backend == "marbertv2_lora":
            import torch
            encoded = self.tokenizer(tokens, is_split_into_words=True, return_tensors="pt",
                                     truncation=True, max_length=self.max_length)
            word_ids = encoded.word_ids(batch_index=0)
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = self.transformer(**encoded).logits[0]
            tags = ["O"] * len(tokens)
            seen = set()
            for position, word_id in enumerate(word_ids):
                if word_id is not None and word_id not in seen and word_id < len(tags):
                    tags[word_id] = self.labels[int(logits[position].argmax().item())]
                    seen.add(word_id)
            tags = repair_bio(tags)
        else:
            matrix = self.vectorizer.transform([token_features(tokens, i) for i in range(len(tokens))])
            if self.transition_scores is not None:
                tags = decode_bio(self.model.decision_function(matrix), self.labels,
                                  self.transition_scores, self.transition_weight)
            else:
                tags = repair_bio(self.model.predict(matrix).tolist())
        tags = self._repair_known_patterns(tokens, tags)
        entities = [
            {"type": entity_type, "value": self._entity_value(tokens[start:end], entity_type),
             "start": start, "end": end}
            for entity_type, start, end, value in entities_from_tags(tokens, tags)
        ]
        return {"normalized_text": normalized, "tokens": tokens, "bio_tags": tags, "entities": entities}

    def predict_entities(self, text: str, intent: str | None = None) -> dict:
        """Normalize raw text once and return entity spans in Hend's expected format."""
        normalized = preprocess_text(text)
        if not normalized:
            raise ValueError("Input text is empty after preprocessing.")
        return self._predict_normalized(normalized, intent)

    def predict_and_fill(self, text: str, intent: str, domain: str | None = None,
                         context: dict | None = None, reference_date=None) -> dict:
        """Pass Hamada's predicted entities directly into Hend's existing slot filler."""
        from slot_filling import fill_slots
        normalized = preprocess_text(text)
        if not normalized:
            raise ValueError("Input text is empty after preprocessing.")
        ner_result = self._predict_normalized(normalized, intent)
        slots = fill_slots(
            normalized, intent, ner_result["entities"],
            domain=domain, context=context, reference_date=reference_date,
        )
        return {"normalized_text": normalized, "intent": intent,
                "entities": ner_result["entities"], "slot_filling": slots}

    def predict_request(self, text: str, domain: str | None = None,
                        context: dict | None = None, reference_date=None) -> dict:
        """Run Mina -> Heba Intent -> Hamada NER -> Hend Slot Filling."""
        from intent_classifier import predict_intent
        from slot_filling import fill_slots
        normalized = preprocess_text(text)
        if not normalized:
            raise ValueError("Input text is empty after preprocessing.")
        intent_result = predict_intent(normalized)
        ner_result = self._predict_normalized(normalized, intent_result["intent"])
        slot_result = fill_slots(
            normalized, intent_result["intent"], ner_result["entities"],
            domain=domain, context=context, reference_date=reference_date,
        )
        return {"normalized_text": normalized, "intent_result": intent_result,
                "entities": ner_result["entities"], "slot_filling": slot_result}


_default_model = None


def predict_entities(text: str, intent: str | None = None) -> dict:
    global _default_model
    if _default_model is None:
        _default_model = NERModel()
    return _default_model.predict_entities(text, intent)


def predict_and_fill(text: str, intent: str, domain: str | None = None,
                     context: dict | None = None, reference_date=None) -> dict:
    global _default_model
    if _default_model is None:
        _default_model = NERModel()
    return _default_model.predict_and_fill(text, intent, domain, context, reference_date)


def predict_request(text: str, domain: str | None = None,
                    context: dict | None = None, reference_date=None) -> dict:
    global _default_model
    if _default_model is None:
        _default_model = NERModel()
    return _default_model.predict_request(text, domain, context, reference_date)

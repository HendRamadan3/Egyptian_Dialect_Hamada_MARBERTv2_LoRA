"""Dataset preprocessing integrated with Nadia's annotated CSV schema."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import pandas as pd
from text_normalization import normalize_text, tokenize

REQUIRED_COLUMNS = ["Sentence", "Intent", "Domain", "Tokens", "BIO_Tags", "Entities", "Slots", "Offsets"]


def preprocess_text(text: str) -> str:
    """Single entry point for raw user text before Intent and NER models."""
    return normalize_text(text)


def _load_json(value, default):
    if pd.isna(value) or value == "":
        return default
    return json.loads(value) if isinstance(value, str) else value


def _normalize_nested(value):
    if isinstance(value, dict):
        return {k: _normalize_nested(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_nested(v) for v in value]
    if isinstance(value, str):
        return normalize_text(value)
    return value


def _find_entity_spans(sentence: str, entities: list[dict]) -> list[tuple[int,int,dict]]:
    """Find normalized entity values in order; fail loudly rather than corrupt BIO tags."""
    spans, cursor = [], 0
    for entity in entities:
        value = normalize_text(entity["value"])
        start = sentence.find(value, cursor)
        if start < 0:
            start = sentence.find(value)
        if start < 0:
            raise ValueError(f"Entity value not found after normalization: {value!r} in {sentence!r}")
        end = start + len(value)
        spans.append((start, end, entity))
        cursor = end
    return spans


def process_record(row: dict) -> dict:
    sentence = normalize_text(row["Sentence"])
    tokens = tokenize(sentence)
    offsets = []
    cursor = 0
    for token in tokens:
        start = sentence.find(token, cursor)
        if start < 0:
            raise ValueError(f"Token alignment failed: {token!r}")
        end = start + len(token)
        offsets.append([start, end])
        cursor = end

    entities = _normalize_nested(_load_json(row.get("Entities"), []))
    spans = _find_entity_spans(sentence, entities)
    bio = ["O"] * len(tokens)
    rebuilt_entities = []
    for char_start, char_end, entity in spans:
        covered = [i for i, (a,b) in enumerate(offsets) if a < char_end and b > char_start]
        if not covered:
            raise ValueError(f"No token alignment for entity: {entity}")
        # Some source annotations mark a value inside a token attached to a
        # preposition (e.g. "لسوهاج" -> entity value "سوهاج"). Tag the full token.
        tag_type = entity["type"]
        for pos, idx in enumerate(covered):
            if bio[idx] != "O":
                raise ValueError(f"Overlapping entities in sentence: {sentence!r}")
            bio[idx] = ("B-" if pos == 0 else "I-") + tag_type
        rebuilt_entities.append({"type": tag_type, "value": entity["value"], "start": covered[0], "end": covered[-1] + 1})

    slots = _normalize_nested(_load_json(row.get("Slots"), {}))
    result = dict(row)
    result.update({
        "Sentence": sentence,
        "Tokens": json.dumps(tokens, ensure_ascii=False),
        "BIO_Tags": json.dumps(bio, ensure_ascii=False),
        "Entities": json.dumps(rebuilt_entities, ensure_ascii=False),
        "Slots": json.dumps(slots, ensure_ascii=False),
        "Offsets": json.dumps(offsets, ensure_ascii=False),
    })
    return result


def process_csv(input_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input dataset is missing required columns: {missing}")
    processed = pd.DataFrame([process_record(r) for r in df.to_dict(orient="records")])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False, encoding="utf-8-sig")
    return processed


def main():
    parser = argparse.ArgumentParser(description="Normalize Nadia's Egyptian Arabic annotated datasets.")
    parser.add_argument("--input-dir", default="output/clean_data")
    parser.add_argument("--output-dir", default="output/normalized")
    args = parser.parse_args()
    for name in ("train_dataset.csv", "validation_dataset.csv", "test_dataset.csv"):
        src, dst = Path(args.input_dir)/name, Path(args.output_dir)/name
        if src.exists():
            process_csv(src, dst)
            print(f"Processed {src} -> {dst}")
        else:
            print(f"Skipped missing file: {src}")

if __name__ == "__main__":
    main()

"""Evaluate normalization quality and preservation of Intent/NER annotations."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from text_normalization import normalize_text
from text_preprocessing import process_csv


def _json(value):
    return json.loads(value) if isinstance(value, str) else value


def evaluate_pair(original: pd.DataFrame, processed: pd.DataFrame) -> dict:
    if len(original) != len(processed):
        raise AssertionError("Row count changed")
    intent_ok = (original["Intent"].fillna("") == processed["Intent"].fillna("")).all()
    domain_ok = (original["Domain"].fillna("") == processed["Domain"].fillna("")).all()
    entity_count_ok, entity_types_ok, entity_values_ok, bio_alignment_ok = True, True, True, True
    for old, new in zip(original.to_dict("records"), processed.to_dict("records")):
        old_entities, new_entities = _json(old["Entities"]), _json(new["Entities"])
        entity_count_ok &= len(old_entities) == len(new_entities)
        entity_types_ok &= [e["type"] for e in old_entities] == [e["type"] for e in new_entities]
        entity_values_ok &= [normalize_text(e["value"]) for e in old_entities] == [e["value"] for e in new_entities]
        tokens, tags = _json(new["Tokens"]), _json(new["BIO_Tags"])
        offsets, entities = _json(new["Offsets"]), new_entities
        bio_alignment_ok &= len(tokens) == len(tags) == len(offsets)
        for e in entities:
            bio_alignment_ok &= 0 <= e["start"] < e["end"] <= len(tokens)
            if 0 <= e["start"] < e["end"] <= len(tags):
                bio_alignment_ok &= tags[e["start"]] == "B-" + e["type"]
                bio_alignment_ok &= all(t == "I-" + e["type"] for t in tags[e["start"]+1:e["end"]])
    changed = (original["Sentence"].astype(str) != processed["Sentence"].astype(str)).sum()
    return {
        "rows": len(original),
        "sentences_changed": int(changed),
        "sentence_change_rate": round(float(changed / max(len(original), 1)), 6),
        "intent_preserved": bool(intent_ok),
        "domain_preserved": bool(domain_ok),
        "entity_count_preserved": bool(entity_count_ok),
        "entity_types_preserved": bool(entity_types_ok),
        "entity_values_preserved_after_normalization": bool(entity_values_ok),
        "bio_tags_and_offsets_valid": bool(bio_alignment_ok),
        "all_checks_passed": bool(intent_ok and domain_ok and entity_count_ok and entity_types_ok and entity_values_ok and bio_alignment_ok),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="output/clean_data")
    p.add_argument("--output-dir", default="output/normalized")
    p.add_argument("--report", default="output/normalized/evaluation_report.json")
    a = p.parse_args()
    report = {}
    for split in ("train", "validation", "test"):
        name = f"{split}_dataset.csv"
        src, dst = Path(a.input_dir)/name, Path(a.output_dir)/name
        original = pd.read_csv(src)
        processed = process_csv(src, dst)
        report[split] = evaluate_pair(original, processed)
    report["normalization_examples"] = [
        {"input": s, "output": normalize_text(s)} for s in ["عاوز احجز تذكره بكره", "انهارده هطلب ٣ وجبات", "عاااايز اروح دلوقت"]
    ]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not all(report[s]["all_checks_passed"] for s in ("train", "validation", "test")):
        raise SystemExit("Preprocessing evaluation failed")

if __name__ == "__main__":
    main()

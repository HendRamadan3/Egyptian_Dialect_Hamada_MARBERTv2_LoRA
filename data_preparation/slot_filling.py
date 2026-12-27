"""Slot filling and lightweight context handling for the Egyptian dialect pipeline."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import pandas as pd
from date_parser import parse_date
from time_parser import parse_time

ENTITY_TO_SLOT = {
    "PERSON": "person", "SERVICE": "service", "PRODUCT": "product",
    "LOCATION": "location", "FACILITY": "facility", "DATE": "date",
    "TIME": "time", "ORIGIN": "origin", "DESTINATION": "destination",
    "PRICE": "price", "QUANTITY": "quantity", "PASSENGERS": "passengers",
    "GUESTS": "guests", "DURATION": "duration", "SIZE": "size",
    "COLOR": "color", "PREFERENCE": "preference", "REFERENCE": "reference",
    "SPECIALTY": "specialty", "ROOM_NUMBER": "room_number",
}
NUMBERS = {"واحد": 1, "واحدة": 1, "شخص": 1, "فرد": 1, "اتنين": 2, "اثنين": 2, "شخصين": 2, "فردين": 2, "تلاتة": 3,
           "ثلاثة": 3, "اربعة": 4, "أربعة": 4, "خمسة": 5, "ستة": 6,
           "سبعة": 7, "تمانية": 8, "ثمانية": 8, "تسعة": 9, "عشرة": 10}


def _entities(value):
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else []
    if isinstance(value, dict):
        value = value.get("entities", [])
    return value or []


def _number(value):
    text = str(value).strip().translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    if text in NUMBERS:
        return NUMBERS[text]
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:جنيه|جنيهات|جن[يه])?", text)
    if match:
        n = float(match.group(1))
        return int(n) if n.is_integer() else n
    return value


def _requirements(intent, domain, slots):
    intent, domain = str(intent), str(domain or "")
    if intent == "Booking":
        if domain == "Transportation": return ["origin", "destination", "date"]
        if domain == "Appointments": return ["facility_or_service", "date_or_time"]
        if domain == "Accommodation": return ["service", "date"]
        if domain in {"Shopping", "Food"}: return ["product"]
        if domain == "Healthcare": return ["service_or_specialty", "date_or_time"]
    if intent == "Order":
        if domain in {"Food", "Shopping"}: return ["product"]
        return ["service"]
    if intent == "Cancellation":
        return ["reference_or_target"]
    if intent == "Modification":
        return ["reference_or_target", "new_value"]
    return []


def _missing(requirements, slots):
    missing = []
    for requirement in requirements:
        if requirement == "facility_or_service" and not (slots.get("facility") or slots.get("service")):
            missing.append("facility أو service")
        elif requirement == "service_or_specialty" and not (slots.get("service") or slots.get("specialty")):
            missing.append("service أو specialty")
        elif requirement == "date_or_time" and not (slots.get("date") or slots.get("time")):
            missing.append("date أو time")
        elif requirement == "reference_or_target" and not any(slots.get(k) for k in ("reference", "service", "product", "facility", "person")):
            missing.append("reference أو تفاصيل الحجز/الطلب")
        elif requirement == "new_value" and not any(slots.get(k) for k in ("date", "time", "location", "destination", "duration", "size", "color", "quantity", "person")):
            missing.append("القيمة الجديدة المطلوب تعديلها")
        elif requirement not in {"facility_or_service", "service_or_specialty", "date_or_time", "reference_or_target", "new_value"} and not slots.get(requirement):
            missing.append(requirement)
    return missing


def fill_slots(text, intent, entities, domain=None, context=None, reference_date=None):
    """Consume Mina-normalized text, Heba Intent and Hamada NER entities."""
    entities = sorted(_entities(entities), key=lambda e: (e.get("start", 10**9), e.get("end", 10**9)))
    slots, seen = {}, {}
    sentence_text = str(text or "")
    old_capable = {"DATE", "TIME", "LOCATION", "DESTINATION", "DURATION", "SIZE", "COLOR", "QUANTITY"}
    for entity in entities:
        label = str(entity.get("type", entity.get("label", ""))).upper().replace("B-", "").replace("I-", "")
        value = entity.get("value", entity.get("text", ""))
        if label not in ENTITY_TO_SLOT or value in (None, ""):
            continue
        key = ENTITY_TO_SLOT[label]
        seen[label] = seen.get(label, 0) + 1
        repeated = sum(1 for e in entities if str(e.get("type", e.get("label", ""))).upper().replace("B-", "").replace("I-", "") == label) > 1
        # Distinguish common Egyptian patterns: "بدل ما ..." and "من old ونخليه new" are old-first;
        # "خلي ... new بدل old" is new-first.
        old_first = (
            sentence_text.lstrip().startswith("بدل")
            or bool(re.search(r"من .*(?:نخليه|نخلي|ونخليه|ونخلي|واخليه|واخلي|وخليه|وخليها)", sentence_text))
            or any(marker in sentence_text for marker in ("كنت حاجز", "كنت طالب", "مش هنلحق", "مش هلحق", "اتغير", "انقل الحجز", "انقل ميعاد", "انقل حجز", "ننقل", "نفس الحجز", "نفس الطلب", "صححه", "وبقى", "ظبط حجز"))
        )
        old_position = 1 if old_first else 2
        if intent == "Modification" and label in old_capable and repeated and seen[label] == old_position:
            key = "old_" + key
        slots[key] = str(value).strip()

    raw_slots = dict(slots)
    # Context is reused only when the current message explicitly refers to a prior request.
    refers_back = bool(re.search(r"نفس الحجز|نفس الطلب|زي المرة اللي فاتت|الحجز اللي فات|الطلب اللي فات", str(text or "")))
    if refers_back and context:
        prior = context.get("slots", context) if isinstance(context, dict) else {}
        if isinstance(prior, dict):
            for key, value in prior.items():
                if key not in slots and not key.startswith("old_"):
                    slots[key] = value

    normalized, unresolved = {}, []
    for key, value in slots.items():
        if key.endswith("date") or key == "date":
            parsed = parse_date(value, reference_date)
            normalized[key] = parsed or value
            if parsed is None and re.search(r"بكرة|النهارده|بعد بكرة|الخميس|الجمعة|السبت|الاحد|الاتنين|التلات|الاربع|الشهر الجاي|الاسبوع", value):
                unresolved.append({"field": key, "value": value, "reason": "reference_date_required_or_expression_unsupported"})
        elif key.endswith("time") or key == "time":
            normalized[key] = parse_time(value) or value
        elif key in {"quantity", "passengers", "guests", "price", "room_number"}:
            normalized[key] = _number(value)
        else:
            normalized[key] = value

    conflicts = []
    for old_key, new_key in (("old_date", "date"), ("old_time", "time"), ("old_location", "location"),
                             ("old_destination", "destination"), ("old_duration", "duration"),
                             ("old_size", "size"), ("old_color", "color"), ("old_quantity", "quantity")):
        if normalized.get(old_key) and normalized.get(new_key) and normalized[old_key] == normalized[new_key]:
            conflicts.append({"fields": [old_key, new_key], "value": normalized[old_key], "reason": "old_and_new_values_are_identical"})

    missing = _missing(_requirements(intent, domain, normalized), normalized)
    if intent == "Inquiry" and not normalized:
        missing.append("موضوع الاستفسار")
    questions = [f"ممكن توضح {field}؟" for field in missing]
    if unresolved:
        questions.append("ممكن تحدد التاريخ أو تاريخ اليوم المرجعي عشان أحول التعبير لتاريخ فعلي؟")
    if conflicts:
        questions.append("القيمة القديمة والجديدة متطابقتان؛ ممكن توضح التعديل المطلوب؟")
    return {
        "intent": intent, "domain": domain, "slots": normalized, "raw_slots": raw_slots,
        "missing_fields": missing, "unresolved_values": unresolved, "conflicts": conflicts,
        "follow_up_questions": questions, "ready": not (missing or unresolved or conflicts),
    }


def evaluate(data_dir: Path, reference_date="2026-12-26"):
    """Evaluate entity-to-slot mapping against Nadia's gold annotations (oracle NER)."""
    rows, exact, total = 0, 0, 0
    by_split = {}
    for split in ("train", "validation", "test"):
        path = data_dir / f"{split}_dataset.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        correct = count = 0
        for row in df.to_dict("records"):
            gold_entities = _entities(row["Entities"])
            result = fill_slots(row["Sentence"], row["Intent"], gold_entities, row.get("Domain"), reference_date=reference_date)
            gold = _entities(row["Slots"]) if isinstance(row["Slots"], str) and row["Slots"].strip().startswith("[") else json.loads(row["Slots"] or "{}")
            predicted = result["raw_slots"]
            # compare only keys generated from entity annotations; old/new temporal disambiguation is evaluated by value coverage.
            for key, value in gold.items():
                count += 1
                if str(predicted.get(key, "")) == str(value):
                    correct += 1
        by_split[split] = {"slot_value_accuracy": round(correct / count, 4) if count else None,
                           "matched_values": correct, "gold_slot_values": count}
        rows += len(df)
        exact += correct
        total += count
    return {"evaluation_type": "oracle_entities_not_end_to_end_NER", "reference_date": reference_date,
            "overall_slot_value_accuracy": round(exact / total, 4) if total else None,
            "matched_values": exact, "gold_slot_values": total, "rows": rows, "by_split": by_split}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Hend slot filling using gold NER annotations.")
    parser.add_argument("--data-dir", default="output/normalized")
    parser.add_argument("--reference-date", default="2026-12-26")
    parser.add_argument("--output", default="output/slot_filling/slot_filling_report.json")
    args = parser.parse_args()
    report = evaluate(Path(args.data_dir), args.reference_date)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

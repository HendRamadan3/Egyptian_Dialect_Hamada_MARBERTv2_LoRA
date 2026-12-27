"""Deterministic conversion of common Egyptian Arabic time expressions."""
from __future__ import annotations
import re

WORDS = {
    "واحد": 1, "واحدة": 1, "حداشر": 11, "حداش": 11,
    "اتناشر": 12, "اثناشر": 12, "اتنين": 2, "تنين": 2,
    "تلاتة": 3, "ثلاثة": 3, "اربعة": 4, "أربعة": 4,
    "خمسة": 5, "ستة": 6, "سبعة": 7, "تمانية": 8,
    "ثمانية": 8, "تسعة": 9, "عشرة": 10,
}


def parse_time(value: str) -> str | None:
    """Return HH:MM only when the expression is sufficiently unambiguous."""
    text = str(value or "").strip().lower()
    if not text:
        return None
    text = text.replace("١٢", "12")
    match = re.search(r"(\d{1,2})(?::(\d{2}))?", text)
    hour = minute = None
    if match:
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
    else:
        word = next((w for w in sorted(WORDS, key=len, reverse=True) if w in text), None)
        if word is None:
            return None
        hour, minute = WORDS[word], 0
    if hour > 23 or minute > 59:
        return None
    if "ونص" in text or "ونصف" in text:
        minute = 30
    elif "وربع" in text:
        minute = 15
    elif "الا ربع" in text or "إلا ربع" in text:
        minute = 45
        hour = (hour - 1) % 24

    if any(x in text for x in ("الصبح", "صباح", "الفجر")):
        if hour == 12:
            hour = 0
    elif any(x in text for x in ("الضهر", "الظهر", "العصر")):
        if 1 <= hour <= 11:
            hour += 12
    elif any(x in text for x in ("بالليل", "مساء", "المساء")):
        if hour == 12 and "بالليل" in text:
            hour = 0
        elif 1 <= hour <= 11:
            hour += 12
    elif "المغرب" in text and 1 <= hour <= 11:
        hour += 12
    else:
        # Without AM/PM, keep only an already 24-hour value; 1..12 is ambiguous.
        if 1 <= hour <= 12:
            return None
    return f"{hour:02d}:{minute:02d}"

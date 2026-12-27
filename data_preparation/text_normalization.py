"""Conservative Egyptian Arabic text normalization rules."""
from __future__ import annotations
import re
import unicodedata

# Only high-confidence spelling variants. Avoid aggressive semantic rewriting.
WORD_MAP = {
    "عاوز": "عايز", "عاوزة": "عايزة", "عاوزه": "عايزة",
    "عايزه": "عايزة", "بكره": "بكرة", "انهارده": "النهارده",
    "دلوقت": "دلوقتي", "دلوقتى": "دلوقتي", "كدا": "كده",
    "كده": "كده", "علشان": "عشان", "معلشي": "معلش",
    "مشعايز": "مش عايز", "مشعاوزه": "مش عايزة",
    "اتوبس": "اتوبيس", "اتوبيس": "اتوبيس", "تذكره": "تذكرة",
}

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
_TATWEEL = "ـ"


def normalize_text(text: str) -> str:
    """Normalize spelling, Arabic forms, digits and spacing without translating."""
    if text is None:
        return ""
    text = str(text).translate(_ARABIC_DIGITS).replace(_TATWEEL, "")
    text = _DIACRITICS.sub("", text)
    # Drop control characters and decorative symbols (e.g. emoji), but keep
    # letters, numbers, whitespace, punctuation and currency symbols.
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] not in {"C", "S"} or unicodedata.category(ch) == "Sc")
    # Canonicalize alef variants only; preserve ة/ه and ى/ي distinctions.
    text = re.sub(r"[إأآٱ]", "ا", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Apply whole-word mappings, longest keys first.
    for source in sorted(WORD_MAP, key=len, reverse=True):
        target = WORD_MAP[source]
        text = re.sub(rf"(?<![A-Za-z0-9\u0621-\u064A]){re.escape(source)}(?![A-Za-z0-9\u0621-\u064A])", target, text)

    # Collapse accidental character elongation (3+ repeated Arabic letters).
    text = re.sub(r"([\u0621-\u064A])\1{2,}", r"\1", text)
    # Normalize spaces around punctuation while retaining punctuation itself.
    text = re.sub(r"\s+([،؛؟,.!?])", r"\1", text)
    text = re.sub(r"([،؛؟,.!?])(?=\S)", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Tokenize Arabic/Latin words, numbers and punctuation consistently."""
    return re.findall(r"[\u0621-\u064A]+|[A-Za-z]+|\d+(?:\.\d+)?|[^\w\s]", text)

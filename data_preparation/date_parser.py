"""Small deterministic parser for common Egyptian Arabic date expressions."""
from __future__ import annotations
from datetime import date, datetime, timedelta
import calendar
import re

WEEKDAYS = {
    "الاثنين": 0, "الاتنين": 0, "التنين": 0,
    "الثلاثاء": 1, "التلات": 1, "التلاتاء": 1,
    "الاربعاء": 2, "الاربع": 2,
    "الخميس": 3, "الجمعة": 4, "السبت": 5, "الاحد": 6,
}


def parse_date(value: str, reference_date: str | date | datetime | None = None) -> str | None:
    """Return YYYY-MM-DD when safely resolvable; otherwise None."""
    text = str(value or "").strip().lower()
    if not text:
        return None
    base = None
    if isinstance(reference_date, datetime):
        base = reference_date.date()
    elif isinstance(reference_date, date):
        base = reference_date
    elif reference_date:
        try:
            base = date.fromisoformat(str(reference_date)[:10])
        except ValueError:
            return None

    iso = re.search(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", text)
    if iso:
        try:
            return date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3))).isoformat()
        except ValueError:
            return None
    dmy = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", text)
    if dmy:
        try:
            return date(int(dmy.group(3)), int(dmy.group(2)), int(dmy.group(1))).isoformat()
        except ValueError:
            return None
    if base is None:
        return None

    day_match = re.search(r"(?:يوم\s*)?(\d{1,2})\s*(?:في\s*)?الشهر", text)
    if day_match:
        day = int(day_match.group(1))
        year, month = base.year, base.month
        if "الشهر الجاي" in text or "الشهر القادم" in text:
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return None

    if any(x in text for x in ("النهارده", "انهارده", "اليوم")):
        result = base
    elif "بعد بكرة" in text or "بعد غد" in text:
        result = base + timedelta(days=2)
    elif "بكرة" in text or "غدا" in text:
        result = base + timedelta(days=1)
    elif "امبارح" in text or "امس" in text:
        result = base - timedelta(days=1)
    elif "نص الشهر الجاي" in text or "منتصف الشهر القادم" in text:
        year, month = (base.year + 1, 1) if base.month == 12 else (base.year, base.month + 1)
        result = date(year, month, 15)
    elif "اول الشهر الجاي" in text or "بداية الشهر القادم" in text:
        year, month = (base.year + 1, 1) if base.month == 12 else (base.year, base.month + 1)
        result = date(year, month, 1)
    elif "اخر الاسبوع" in text or "نهاية الاسبوع" in text:
        result = base + timedelta(days=(4 - base.weekday()) % 7 or 7)
    else:
        weekday = next((day for name, day in WEEKDAYS.items() if name in text), None)
        if weekday is None:
            return None
        delta = (weekday - base.weekday()) % 7
        if delta == 0:
            delta = 7
        if "بعد القادم" in text or "اللي بعد الجاي" in text or "بعد الجاي" in text:
            delta += 7
        result = base + timedelta(days=delta)
    return result.isoformat()

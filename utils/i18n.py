"""
Internationalization (i18n) utilities for the Brain Tumor Detection web application.
Supports English ('en') and Tamil ('ta'); adding another language (e.g., 'hi', 'te', 'ml')
requires only adding one entry to SUPPORTED and placing i18n/<code>.json.
"""

from datetime import date, datetime
import json
from pathlib import Path
from typing import Any

from flask import has_request_context, request, session
from flask_login import current_user

BASE_DIR = Path(__file__).resolve().parent.parent
I18N_DIR = BASE_DIR / "i18n"

SUPPORTED = {
    "en": "English",
    "ta": "தமிழ்",
}

DEFAULT_LANG = "en"

_TRANSLATIONS: dict[str, dict[str, str]] = {}

TAMIL_MONTHS = {
    1: "ஜனவரி",
    2: "பிப்ரவரி",
    3: "மார்ச்",
    4: "ஏப்ரல்",
    5: "மே",
    6: "ஜூன்",
    7: "ஜூலை",
    8: "ஆகஸ்ட்",
    9: "செப்டம்பர்",
    10: "அக்டோபர்",
    11: "நவம்பர்",
    12: "டிசம்பர்",
}

CLASS_CODE_ALIASES = {
    "glioma": "glioma",
    "meningioma": "meningioma",
    "pituitary": "pituitary",
    "pituitary tumor": "pituitary",
    "pituitary_tumor": "pituitary",
    "notumor": "notumor",
    "no tumor": "notumor",
    "no_tumor": "notumor",
}


def load_translations(force: bool = False) -> dict[str, dict[str, str]]:
    """Load UTF-8 translation JSON catalogs for all supported languages."""
    global _TRANSLATIONS
    if _TRANSLATIONS and not force:
        return _TRANSLATIONS

    loaded: dict[str, dict[str, str]] = {}
    for code in SUPPORTED:
        path = I18N_DIR / f"{code}.json"
        if path.exists():
            loaded[code] = json.loads(path.read_text(encoding="utf-8"))
        else:
            loaded[code] = {}
    _TRANSLATIONS = loaded
    return _TRANSLATIONS


def normalize_class_code(raw_label: str | None) -> str:
    """Convert legacy display labels or dataset folder names to canonical class codes."""
    if not raw_label:
        return "notumor"
    key = raw_label.strip().lower()
    return CLASS_CODE_ALIASES.get(key, key)


def current_lang() -> str:
    """
    Determine active language in priority order:
      1. Logged-in user's saved language
      2. Flask session language
      3. Browser Accept-Language header
      4. Default ('en')
    """
    if has_request_context():
        try:
            if current_user.is_authenticated:
                user_lang = getattr(current_user, "language", None)
                if user_lang in SUPPORTED:
                    return user_lang
        except Exception:
            pass

        sess_lang = session.get("lang")
        if sess_lang in SUPPORTED:
            return sess_lang

        best = request.accept_languages.best_match(list(SUPPORTED.keys()))
        if best in SUPPORTED:
            return best

    return DEFAULT_LANG


def t(key: str, lang: str | None = None, **params: Any) -> str:
    """
    Translate `key` into `lang` (or current_lang()), falling back to English,
    then to the key itself. Formats {placeholder} parameters when supplied.
    """
    catalogs = load_translations()
    active = lang if lang in SUPPORTED else current_lang()
    template = catalogs.get(active, {}).get(key)
    if template is None:
        template = catalogs.get(DEFAULT_LANG, {}).get(key, key)

    if params:
        try:
            return template.format(**params)
        except (KeyError, ValueError):
            return template
    return template


def class_label(raw_code: str | None, lang: str | None = None) -> str:
    code = normalize_class_code(raw_code)
    return t(f"class.{code}.name", lang=lang)


def class_desc(raw_code: str | None, lang: str | None = None) -> str:
    code = normalize_class_code(raw_code)
    return t(f"class.{code}.desc", lang=lang)


def format_date_localized(value: Any, lang: str | None = None) -> str:
    """Format a datetime/date/ISO string according to the active language."""
    if value is None or value == "":
        return "—"
    active = lang if lang in SUPPORTED else current_lang()
    dt_obj: datetime | date | None = None
    if isinstance(value, (datetime, date)):
        dt_obj = value
    elif isinstance(value, str):
        raw = value.strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                dt_obj = datetime.strptime(raw[:19], fmt)
                break
            except ValueError:
                continue
        if dt_obj is None:
            return raw

    if dt_obj is None:
        return str(value)

    if active == "ta":
        month_ta = TAMIL_MONTHS.get(dt_obj.month, str(dt_obj.month))
        if isinstance(dt_obj, datetime) and (dt_obj.hour or dt_obj.minute):
            return f"{dt_obj.day:02d} {month_ta} {dt_obj.year}, {dt_obj.strftime('%H:%M')}"
        return f"{dt_obj.day:02d} {month_ta} {dt_obj.year}"

    if isinstance(dt_obj, datetime) and (dt_obj.hour or dt_obj.minute):
        return dt_obj.strftime("%d %b %Y, %H:%M")
    return dt_obj.strftime("%d %b %Y")


def format_number_localized(value: Any, decimals: int = 2, lang: str | None = None) -> str:
    """Format numeric values cleanly with locale-consistent grouping."""
    if value is None:
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if decimals == 0:
        return f"{int(round(num)):,}"
    return f"{num:,.{decimals}f}"

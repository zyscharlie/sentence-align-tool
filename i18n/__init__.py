#!/usr/bin/env python3
"""i18n: lightweight multi-language support.

Usage:
    from i18n import _
    _("Open Excel…")          # returns translated string
    _("Hello %s", name)       # format interpolation
    set_language("zh")        # switch at runtime
    current_lang()            # "en"
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

_LOCALE_DIR = Path(__file__).resolve().parent

# ── built-in translations ──────────────────────────────────────────
_TRANSLATIONS: Dict[str, Dict[str, str]] = {}

# English is the source language — no file needed
_EN: Dict[str, str] = {}

# Lazy-load on first access
_loaded: set[str] = set()

# Active language
_current: str = "en"


def _load(lang: str):
    if lang == "en":
        _TRANSLATIONS["en"] = _EN
        _loaded.add("en")
        return
    if lang in _loaded:
        return
    path = _LOCALE_DIR / f"{lang}.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            _TRANSLATIONS[lang] = json.load(f)
    else:
        _TRANSLATIONS[lang] = {}
    _loaded.add(lang)


def set_language(lang: str):
    """Switch active language at runtime."""
    global _current
    _load(lang)
    _current = lang


def current_lang() -> str:
    return _current


def _(msg: str, *args: Any, **kwargs: Any) -> str:
    """Translate msg into active language, then format with *args / **kwargs."""
    _load(_current)
    translated = _TRANSLATIONS.get(_current, {}).get(msg, msg)
    if args or kwargs:
        try:
            return translated % args if args else translated.format(**kwargs)
        except (KeyError, TypeError, ValueError):
            pass
    return translated


def available_languages() -> list[dict]:
    """Return list of {code, name, native} for all available languages."""
    return [
        {"code": "en", "name": "English", "native": "English"},
        {"code": "zh", "name": "Chinese", "native": "中文"},
        {"code": "fr", "name": "French", "native": "Français"},
        {"code": "ja", "name": "Japanese", "native": "日本語"},
        {"code": "ru", "name": "Russian", "native": "Русский"},
    ]


# ── Preload English on import ──────────────────────────────────────
_load("en")
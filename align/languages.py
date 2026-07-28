"""Supported languages = LaBSE ∩ scripts we can segment.

LaBSE covers 109 languages. Our segmenter is script-based (Latin / CJK /
punctuation rules), so essentially the full LaBSE set is usable. This module
documents the intersection explicitly for UI + README.
"""

from __future__ import annotations

from typing import Dict, List, Set

# Official LaBSE language list (sentence-transformers / Google research).
# Kept as ISO 639-1 / common codes used by the model card.
LABSE_LANGS: Set[str] = {
    "af", "am", "ar", "as", "az", "be", "bg", "bn", "bo", "bs",
    "ca", "ceb", "co", "cs", "cy", "da", "de", "el", "en", "eo",
    "es", "et", "eu", "fa", "fi", "fr", "fy", "ga", "gd", "gl",
    "gu", "ha", "haw", "he", "hi", "hmn", "hr", "ht", "hu", "hy",
    "id", "ig", "is", "it", "ja", "jv", "ka", "kk", "km", "kn",
    "ko", "ku", "ky", "la", "lb", "lo", "lt", "lv", "mg", "mi",
    "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "no",
    "ny", "or", "pa", "pl", "ps", "pt", "ro", "ru", "sd", "si",
    "sk", "sl", "sm", "sn", "so", "sq", "sr", "st", "su", "sv",
    "sw", "ta", "te", "tg", "th", "tr", "uk", "ur", "uz", "vi",
    "xh", "yi", "yo", "zh", "zu",
}

# Scripts / families our rule-based segmenter handles safely.
SEGMENTER_SCRIPTS: Set[str] = {
    "latin", "cjk", "cyrillic", "greek", "arabic", "hebrew",
    "devanagari", "thai", "other",
}

# Human-readable subset commonly needed in TM / localization work.
# Full set remains LABSE_LANGS; this is for UI hints.
COMMON_PAIRS_HINT: List[str] = [
    "zh", "en", "ja", "ko", "de", "fr", "es", "ru", "pt", "it",
    "ar", "hi", "th", "vi", "id", "tr", "nl", "pl", "sv", "uk",
]

LANG_NAMES: Dict[str, str] = {
    "zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean",
    "de": "German", "fr": "French", "es": "Spanish", "ru": "Russian",
    "pt": "Portuguese", "it": "Italian", "ar": "Arabic", "hi": "Hindi",
    "th": "Thai", "vi": "Vietnamese", "id": "Indonesian", "tr": "Turkish",
    "nl": "Dutch", "pl": "Polish", "sv": "Swedish", "uk": "Ukrainian",
}


def supported_languages() -> List[str]:
    """Languages both embeddable (LaBSE) and segmentable by this tool."""
    return sorted(LABSE_LANGS)


def is_supported(lang: str) -> bool:
    return lang.lower() in LABSE_LANGS

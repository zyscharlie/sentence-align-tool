"""Language tags from the LaBSE model card, independent of splitting quality."""

from __future__ import annotations

from typing import Dict, List, Set

# https://huggingface.co/sentence-transformers/LaBSE/blob/main/README.md
LABSE_LANGS: Set[str] = {
    "af", "am", "ar", "as", "az", "be", "bg", "bn", "bo", "bs",
    "ca", "ceb", "co", "cs", "cy", "da", "de", "el", "en", "eo",
    "es", "et", "eu", "fa", "fi", "fr", "fy", "ga", "gd", "gl",
    "gu", "ha", "haw", "he", "hi", "hmn", "hr", "ht", "hu", "hy",
    "id", "ig", "is", "it", "ja", "jv", "ka", "kk", "km", "kn",
    "ko", "ku", "ky", "la", "lb", "lo", "lt", "lv", "mg", "mi",
    "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "no",
    "ny", "or", "pa", "pl", "pt", "ro", "ru", "rw", "si", "sk",
    "sl", "sm", "sn", "so", "sq", "sr", "st", "su", "sv", "sw",
    "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "ug", "uk",
    "ur", "uz", "vi", "wo", "xh", "yi", "yo", "zh", "zu",
}

# Retain the two old CLI hints for compatibility but label them separately.
EXPERIMENTAL_LANGS = {"ps", "sd"}

# Compatibility hints. Some scripts, especially Thai, often lack explicit stops.
SEGMENTER_SCRIPTS: Set[str] = {
    "latin", "cjk", "cyrillic", "greek", "arabic", "hebrew", "ethiopic",
    "devanagari", "thai", "georgian", "armenian", "khmer", "myanmar",
    "tibetan", "mongolian", "other",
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
    """Language hints, not an accuracy guarantee for any direction."""
    return sorted(LABSE_LANGS | EXPERIMENTAL_LANGS)


def is_supported(lang: str) -> bool:
    return lang.lower() in LABSE_LANGS | EXPERIMENTAL_LANGS

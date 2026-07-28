"""Text cleaning and contentless-token filtering."""

from __future__ import annotations

import re
import unicodedata
from typing import List

# Collapse 2+ newlines to a single newline (LLM extras / formatting noise).
_MULTI_NL = re.compile(r"\n{2,}")
# Normalize Windows / old Mac newlines.
_NL_VARIANTS = re.compile(r"\r\n|\r")
# Trailing spaces on each line.
_LINE_TRAIL = re.compile(r"[ \t]+\n")
# Runs of spaces/tabs (preserve newlines).
_SPACE_RUN = re.compile(r"[ \t]{2,}")
# Contentless: only punctuation / symbols / whitespace / bullets.
_CONTENTLESS = re.compile(
    r"^[\s"
    r"\W"
    r"_]*$",
    re.UNICODE,
)
# Keep CJK / letters / digits as "content".
_HAS_CONTENT = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf"
    r"a-zA-Z0-9"
    r"\u00c0-\u024f"
    r"\u3040-\u30ff\uac00-\ud7af]",
)


def clean_text(text: str | None) -> str:
    """Normalize newlines and whitespace without dropping real content.

    - ``\\r\\n`` / ``\\r`` → ``\\n``
    - ``\\n\\n+`` → ``\\n``
    - collapse runs of spaces/tabs
    - strip leading/trailing whitespace on the whole string
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if text.lower() == "nan":
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = _NL_VARIANTS.sub("\n", text)
    text = _MULTI_NL.sub("\n", text)
    text = _LINE_TRAIL.sub("\n", text)
    text = _SPACE_RUN.sub(" ", text)
    # Trim spaces around newlines but keep paragraph breaks.
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def is_contentless(text: str | None) -> bool:
    """True if text has no letters/digits/CJK (pure punctuation / empty)."""
    if text is None:
        return True
    s = text.strip()
    if not s:
        return True
    return _HAS_CONTENT.search(s) is None


def split_paragraphs(text: str | None, *, drop_contentless: bool = True) -> List[str]:
    """Split cleaned text on single newlines into paragraphs."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    parts = cleaned.split("\n")
    out: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if drop_contentless and is_contentless(p):
            continue
        out.append(p)
    return out


def join_paragraphs(paras: List[str]) -> str:
    """Rejoin paragraphs with single newlines (inverse of split for kept paras)."""
    return "\n".join(p for p in paras if p)


def normalize_for_integrity(text: str | None) -> str:
    """Canonical form used by integrity checks.

    Applies the same clean + contentless paragraph filter used in the pipeline,
    then joins with ``\\n`` and removes all remaining whitespace for a robust
    character-bag comparison that tolerates spacing differences from merges.
    """
    paras = split_paragraphs(text, drop_contentless=True)
    joined = join_paragraphs(paras)
    # Integrity compares content characters, ignoring whitespace.
    return re.sub(r"\s+", "", joined)

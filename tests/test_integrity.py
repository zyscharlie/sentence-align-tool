"""Integrity unit tests (no model required)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from align.clean import clean_text, normalize_for_integrity, split_paragraphs
from align.integrity import audit_document


def test_unequal_paragraphs_normalize():
    src = "a\n\nb\nc"
    tgt = "甲\n乙"
    # Cleaning collapses; integrity bags are independent per column
    assert normalize_for_integrity(src) == "abc"
    assert len(split_paragraphs(src)) == 3
    assert len(split_paragraphs(tgt)) == 2


def test_audit_pass_and_fail():
    original = {"src": "Hello world.", "tgt": "你好世界。"}
    ok = audit_document(
        original,
        {"src": ["Hello", "world."], "tgt": ["你好世界。"]},
    )
    assert ok.ok

    bad = audit_document(
        original,
        {"src": ["Hello"], "tgt": ["你好世界。"]},
    )
    assert not bad.ok


def test_clean_preserves_content():
    raw = "Line1\n\n\nLine2  \nLine3"
    assert clean_text(raw) == "Line1\nLine2\nLine3"


if __name__ == "__main__":
    test_unequal_paragraphs_normalize()
    test_audit_pass_and_fail()
    test_clean_preserves_content()
    print("test_integrity: OK")

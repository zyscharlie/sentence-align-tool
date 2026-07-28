"""Unit tests for clean + segment (incl. legal citations mined from 法律)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from align.clean import clean_text, is_contentless, normalize_for_integrity, split_paragraphs
from align.segment import split_sentences


def test_clean_double_newlines():
    assert clean_text("a\n\n\nb") == "a\nb"
    assert clean_text("a\r\n\r\nb") == "a\nb"


def test_contentless():
    assert is_contentless("...")
    assert is_contentless("•")
    assert is_contentless("  ")
    assert not is_contentless("hello")
    assert not is_contentless("你好")
    assert not is_contentless("4.")


def test_split_paragraphs_drops_junk():
    text = "hello\n\n...\nworld\n•\n"
    assert split_paragraphs(text) == ["hello", "world"]


def test_number_list_not_sentence_end():
    s = "4. Scottish Fold (Popularity Index: 7566). They are gentle."
    parts = split_sentences(s)
    assert len(parts) == 2
    assert parts[0].startswith("4. Scottish Fold")
    assert parts[1] == "They are gentle."


def test_decimal_not_sentence_end():
    s = "The value is 3.14 approximately. Next sentence."
    parts = split_sentences(s)
    assert parts[0] == "The value is 3.14 approximately."
    assert parts[1] == "Next sentence."


def test_abbrev_not_sentence_end():
    s = "Dr. Smith arrived yesterday. He was late."
    parts = split_sentences(s)
    assert parts[0] == "Dr. Smith arrived yesterday."
    assert parts[1] == "He was late."


def test_cjk_terminators():
    s = "这是第一句。这是第二句！还有第三句？"
    parts = split_sentences(s)
    assert parts == ["这是第一句。", "这是第二句！", "还有第三句？"]


def test_integrity_normalize_ignores_extra_newlines():
    a = normalize_for_integrity("hello\n\nworld")
    b = normalize_for_integrity("hello\nworld")
    assert a == b == "helloworld"


def test_footnote_asterisk_kept_with_sentence():
    s = "DHA is the primary building block of brain tissue.* Adequate intake matters.*"
    parts = split_sentences(s)
    assert parts[0].endswith("tissue.*")
    assert parts[1].endswith("matters.*")
    assert all(not p.startswith("*") for p in parts)


def test_leading_exclamation_kept():
    s = "!嗅闻书很好。下一句。"
    parts = split_sentences(s)
    assert parts[0].startswith("!")
    assert len(parts) == 2


def test_legal_citation_tex_crim_app():
    s = "See Goodspeed v. State, 187 S.W.3d 390, 392 (Tex. Crim. App. 2005)."
    assert split_sentences(s) == [s]


def test_legal_citation_l_ed_2d():
    s = "Wiggins v. Smith, 539 U.S. 510, 534, 123 S. Ct. 2527, 156 L. Ed. 2d 471 (2003)."
    assert len(split_sentences(s)) == 1


def test_legal_id_and_code():
    s = "Id. (citing Garcia v. State, 57 S.W.3d 436, 440 (Tex. Crim. App. 2001))."
    assert len(split_sentences(s)) == 1
    s2 = "TEX. CODE CRIM. PROC. ANN. arts. 29.03, 29.08 (Vernon 2006)."
    assert len(split_sentences(s2)) == 1


def test_short_label_colon_stays_with_clause():
    s = "Issue: Whether the court erred. Next point."
    parts = split_sentences(s)
    assert parts[0].startswith("Issue:")
    assert "Whether" in parts[0]
    assert parts[-1] == "Next point."


def test_before_pj_jj():
    s = "Before: GADOLA, P.J., and CAVANAGH and SWARTZLE, JJ."
    assert len(split_sentences(s)) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(name, "OK")
    print("test_segment: OK")

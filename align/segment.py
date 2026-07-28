"""Abbreviation-aware sentence segmentation for CJK and Latin text.

Hardened for legal / citation English mined from the 法律 domain:
  ``... (Tex. Crim. App. 2005)``, ``80 L. Ed. 2d 674``, ``U.S.``, ``Id.``, etc.
Also merges short ``Label:`` / ``标题：`` heads with the following clause.
"""

from __future__ import annotations

import re
from typing import List, Set

from .clean import is_contentless

# ---------------------------------------------------------------------------
# Abbreviation lexicon (general + legal / reporter / citation)
# ---------------------------------------------------------------------------
_ABBREVS: Set[str] = {
    # courtesy / general
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr",
    "st", "ave", "blvd", "rd", "dept", "univ",
    "inc", "ltd", "co", "corp", "etc", "vs", "viz",
    "eg", "e.g", "i.e", "ie", "cf", "approx",
    "no", "nos", "vol", "fig", "eq", "ch", "sec", "para", "paras",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec",
    "u.s", "u.k", "u.n", "e.u", "n.y", "n.j", "d.c",
    # legal / court / reporters (mined from 法律 + common Bluebook-ish)
    "v",  # Plaintiff v. Defendant
    "vv",
    "id", "ibid", "op", "cit", "supra", "infra",
    "art", "arts", "cl", "cls",
    "ct", "cts", "cir", "app", "supp", "stat", "statutes",
    "crim", "civ", "proc", "code", "ann", "rev", "reg", "regs",
    "tex", "cal", "cal2d", "cal3d", "cal4th", "cal5th",
    "ala", "ark", "ariz", "colo", "conn", "del", "fla", "ga",
    "ill", "ind", "kan", "ky", "la", "mass", "md", "me", "mich",
    "minn", "miss", "mo", "mont", "neb", "nev", "nh", "nm",
    "nc", "nd", "ohio", "okla", "or", "pa", "ri", "sc", "sd",
    "tenn", "utah", "vt", "va", "wash", "wis", "wva", "wyo",
    "fed", "f", "f2d", "f3d", "f.2d", "f.3d", "f.supp", "f.supp.2d",
    "s.ct", "l.ed", "l.ed.2d", "led", "led.2d",
    "s.w", "s.w.2d", "s.w.3d", "s.e", "s.e.2d", "n.e", "n.e.2d",
    "n.w", "n.w.2d", "p", "p.2d", "p.3d", "a", "a.2d", "a.3d",
    "so", "so.2d", "so.3d", "n.y.s", "n.y.s.2d",
    "c.f.r", "cfr", "u.s.c", "usc", "u.s.c.a", "usca",
    "pub", "l", "cong", "sess",
    "jj", "jjj", "c.j", "p.j", "j.p", "j.d", "ll.b", "ll.m",
    "hon", "esq", "assn", "assoc", "comm", "comm'n", "div",
    "pl", "plt", "def", "defs", "pet", "resp", "appellant",
    "seq", "et", "al", "et.al",
    "inc", "llc", "llp", "plc",
    "sec", "secs", "ss",
    "ed", "eds", "edn",
    "gov", "govt", "dept", "dist",
    "nov", "dec",  # already have months
    "am", "pm",
    "approx", "ca", "circa",
}

# After a period+space, these Capitalized tokens usually continue a citation,
# not start a new sentence.
_CITATION_CONTINUATIONS: Set[str] = {
    "crim", "app", "ct", "cir", "supp", "stat", "ed", "ann", "proc",
    "code", "tex", "cal", "fed", "id", "see", "see also", "cf",
    "arts", "art", "jj", "sw", "se", "ne", "nw", "so",
    "2d", "3d", "4th", "5th", "th",
}

# Strong sentence terminators (CJK + Latin). Colon is handled separately.
_TERMINATORS = set(".!?。！？；;")

_NUMBER_DOT = re.compile(r"^\d+(?:\.\d+)*\.?$")

# Short heading / label before colon → keep with following text.
_SHORT_LABEL_MAX = 40
_COLON_CHARS = set(":：")


def _word_before(text: str, i: int) -> str:
    j = i - 1
    while j >= 0 and text[j].isspace():
        j -= 1
    end = j + 1
    while j >= 0 and (text[j].isalnum() or text[j] in ".-'"):
        j -= 1
    return text[j + 1 : end].lower()


def _next_word(text: str, i: int) -> str:
    """First whitespace-delimited word starting after index i."""
    k = i + 1
    while k < len(text) and text[k].isspace():
        k += 1
    if k >= len(text):
        return ""
    j = k
    while j < len(text) and (text[j].isalnum() or text[j] in ".-'"):
        j += 1
    return text[k:j].lower()


def _is_initials_period(text: str, i: int) -> bool:
    """True for multi-initial forms: P.J. / U.S. / S.W. / L.Ed. / N.Y."""
    if text[i] != ".":
        return False
    # Look at a short window before the period for Letter.(Letter.)+ pattern
    j = i
    letters = 0
    while j >= 0:
        if text[j] == ".":
            j -= 1
            continue
        if text[j].isalpha() and (j == 0 or not text[j - 1].isalpha()):
            letters += 1
            j -= 1
            # skip optional space between initials: "L. Ed"
            while j >= 0 and text[j].isspace():
                j -= 1
            continue
        break
    return letters >= 1 and bool(
        re.search(r"(?:[A-Za-z]\.){1,4}\s*[A-Za-z]?\.?$", text[max(0, i - 12) : i + 1])
    )


def _is_abbrev_period(text: str, i: int) -> bool:
    if text[i] != ".":
        return False
    w = _word_before(text, i)
    if not w:
        return False
    key = w.rstrip(".")
    if key in _ABBREVS:
        return True
    # dotted compound already in token: s.w / l.ed / e.g
    if key.replace(".", "") and key in _ABBREVS:
        return True
    if re.fullmatch(r"[a-z]", key):
        return True
    if re.fullmatch(r"(?:[a-z]\.){1,4}[a-z]?", key):
        return True
    if _is_initials_period(text, i):
        return True
    return False


def _is_number_period(text: str, i: int) -> bool:
    if text[i] != ".":
        return False
    j = i
    while j >= 0 and (text[j].isdigit() or text[j] == "."):
        j -= 1
    token = text[j + 1 : i + 1]
    if not token or not any(ch.isdigit() for ch in token):
        return False
    if i + 1 < len(text) and text[i + 1].isdigit():
        return True
    before = text[j] if j >= 0 else "\n"
    if before.isspace() or j < 0 or before in "([（【§":
        if _NUMBER_DOT.match(token):
            k = i + 1
            while k < len(text) and text[k] in " \t":
                k += 1
            if k >= len(text):
                return True
            if text[k].isalnum() or "\u4e00" <= text[k] <= "\u9fff":
                return True
            if text[k] == "\n":
                return True
    return False


def _is_citation_continuation(text: str, i: int) -> bool:
    """Period should not end a sentence if what follows continues a legal cite."""
    nxt = _next_word(text, i)
    if not nxt:
        return False
    bare = nxt.rstrip(".")
    if bare in _CITATION_CONTINUATIONS or nxt in _CITATION_CONTINUATIONS:
        return True
    if bare in _ABBREVS:
        return True
    # reporter pages / series: 2d, 3d, 390, (2005)
    if re.fullmatch(r"\d+[a-z]{0,3}", bare):
        return True
    if re.fullmatch(r"\(\d{4}\)?", nxt) or re.fullmatch(r"\d{4}\)?", bare):
        return True
    return False


def _can_break_at(text: str, i: int) -> bool:
    ch = text[i]
    if ch not in _TERMINATORS:
        return False

    if ch == ".":
        if _is_abbrev_period(text, i):
            return False
        if _is_number_period(text, i):
            return False
        if _is_citation_continuation(text, i):
            return False
        if i + 1 < len(text) and text[i + 1] == ".":
            return False

    if ch in ".!;?":
        k = i + 1
        while k < len(text) and text[k] in "\"'”’）)\\]】》":
            k += 1
        if k >= len(text):
            return True
        nxt = text[k]
        if nxt.isspace():
            # Look past whitespace — digit / lowercase / citation → not a break.
            k2 = k
            while k2 < len(text) and text[k2].isspace():
                k2 += 1
            if k2 >= len(text):
                return True
            nxt2 = text[k2]
            if nxt2.isdigit() or nxt2.islower():
                return False
            if nxt2 in ",;:)」』":
                return False
            if _is_citation_continuation(text, i):
                return False
            # Capitalized next word: break only if NOT a known abbrev/continuation.
            if nxt2.isupper():
                w = _next_word(text, i)
                bare = w.rstrip(".").lower()
                if bare in _ABBREVS or bare in _CITATION_CONTINUATIONS:
                    return False
                return True
            return True
        if "\u4e00" <= nxt <= "\u9fff":
            return True
        if nxt.isupper():
            w = _next_word(text, i - 1 if False else i)
            # next_word skips from i, fine
            bare = _next_word(text, i).rstrip(".").lower()
            if bare in _ABBREVS or bare in _CITATION_CONTINUATIONS:
                return False
            return True
        if nxt.isalnum():
            return False
        return True

    return True


def _should_merge_with_next(left: str, right: str) -> bool:
    """Post-pass glue for residual citation / short-label fragments."""
    if not left or not right:
        return False
    l = left.rstrip()
    r = right.lstrip()

    # Short label ending with : / ：
    if l[-1:] in _COLON_CHARS:
        # label length without trailing colon
        body = l[:-1].strip()
        if 0 < len(body) <= _SHORT_LABEL_MAX and "\n" not in body:
            # avoid merging if label itself looks like a full sentence
            if not re.search(r"[.!?。！？]", body):
                return True

    # Left is a bare abbreviation / reporter fragment
    if re.fullmatch(r"[A-Za-z][A-Za-z\.]{0,20}\.?", l) and len(l) <= 16:
        return True
    if l.lower().rstrip(".") in _ABBREVS and len(l) <= 16:
        return True

    # Left ends with citation abbrev period and right continues cite
    if l.endswith("."):
        w = re.search(r"([A-Za-z][A-Za-z\.]{0,15})$", l[:-1])
        key = (w.group(1).lower() if w else "")
        if key.rstrip(".") in _ABBREVS or key in _ABBREVS:
            rw = re.match(r"([A-Za-z0-9\.\(\)]+)", r)
            if rw:
                bare = rw.group(1).rstrip(".").lower()
                if (
                    bare in _CITATION_CONTINUATIONS
                    or bare in _ABBREVS
                    or re.fullmatch(r"\d+[a-z]{0,3}", bare)
                    or re.fullmatch(r"\(?\d{4}\)?", bare)
                ):
                    return True

    # Right is continuation fragment: 2d 674 / Crim. / App. 2005)
    if re.match(r"^(?:\d+[a-z]{0,3}|Crim|App|Ct|Cir|Ed|Id|TEX|CODE|PROC|ANN|arts)\b", r, re.I):
        if len(l) < 200:  # don't glue onto huge previous for no reason — still OK for cites
            return True

    return False


def _merge_fragments(parts: List[str]) -> List[str]:
    if not parts:
        return parts
    out: List[str] = [parts[0]]
    for p in parts[1:]:
        if _should_merge_with_next(out[-1], p):
            # Prefer single space; keep no double spaces
            a, b = out[-1].rstrip(), p.lstrip()
            if a.endswith((":", "：")) or b[:1] in ",;":
                out[-1] = f"{a} {b}".replace("  ", " ")
            else:
                out[-1] = f"{a} {b}".replace("  ", " ")
        else:
            out.append(p)
    return out


def split_sentences(text: str | None, *, drop_contentless: bool = True) -> List[str]:
    """Split a paragraph into sentences; legal abbrevs / short labels stay intact."""
    if text is None:
        return []
    s = text.strip()
    if not s:
        return []

    sentences: List[str] = []
    start = 0
    i = 0
    n = len(s)

    while i < n:
        if _can_break_at(s, i):
            if i == start:
                i += 1
                continue
            end = i + 1
            while end < n and s[end] in "\"'”’）)\\]】》*†‡#":
                end += 1
            piece = s[start:end].strip()
            if piece and not (drop_contentless and is_contentless(piece)):
                sentences.append(piece)
            while end < n and s[end].isspace():
                end += 1
            start = end
            i = end
            continue
        i += 1

    tail = s[start:].strip()
    if tail and not (drop_contentless and is_contentless(tail)):
        sentences.append(tail)

    if not sentences:
        return [] if (drop_contentless and is_contentless(s)) else [s]

    return _merge_fragments(sentences)


def split_all_sentences(paragraphs: List[str], *, drop_contentless: bool = True) -> List[str]:
    out: List[str] = []
    for p in paragraphs:
        out.extend(split_sentences(p, drop_contentless=drop_contentless))
    return out

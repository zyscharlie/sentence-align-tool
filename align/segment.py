"""Multiscript sentence boundaries with abbreviation and citation handling.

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

# Strong stops and questions across scripts, including danda, Ethiopic,
# Arabic, Urdu, Armenian, Myanmar, Khmer, Tibetan and Mongolian punctuation.
_STOPS = frozenset("!?。！？।॥።፧፨؟۔։။៕។།༎᠃᠉｡")
_CLOSERS = frozenset("\"'”’“‘）)]】》」』»›〗〙〕〉〞*†‡#")
# Formatting marks can follow an Arabic or Indic terminator.
_TRAILING = _CLOSERS | frozenset("\u200b\u200c\u200e\u200f\ufeff")
# Some Urdu sources type a hyphen in place of the Arabic full stop.
# Restrict it to common verb endings followed by a space and Arabic text.
_URDU_ENDING = re.compile(r"(?:ہے|ہیں|تھا|تھی|تھے|تھیں)$")
_ARMENIAN = re.compile(r"[Ա-Ֆա-և]")
_GREEK = re.compile(r"[Α-ωΆ-ώ]")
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
    if key in {"me", "so", "or", "am"} and text[i - len(key):i].islower():
        return False
    if key == "no" and not _next_word(text, i)[:1].isdigit():
        return False
    if key in _ABBREVS:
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
    # A leading enumerator ("4. Heading") is different from "It was 2020. Next".
    if text[:j + 1].strip():
        return False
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


def _can_break_at(text: str, i: int) -> bool:
    ch = text[i]
    if ch == "-":
        return bool(_URDU_ENDING.search(text[max(0, i-4):i]) and
                    re.match(r"\s+[\u0620-\u06ff]", text[i+1:i+6]))
    if ch == ":":
        # ASCII colon substitutes for Armenian full stop in some sources.
        return bool(i and _ARMENIAN.search(text[i-1]) and
                    re.match(r"\s+[Ա-Ֆ]", text[i+1:i+6]))
    if ch in ";;":
        # Greek question mark normalizes to a semicolon under NFKC.
        return bool(_GREEK.search(text[max(0, i-16):i]))
    if ch in _STOPS:
        return True
    if ch != ".":
        return False
    if _is_abbrev_period(text, i) or _is_number_period(text, i):
        return False
    k = i + 1
    while k < len(text) and text[k] in _TRAILING:
        k += 1
    if k == len(text):
        return True
    if not text[k].isspace():
        # Domains, dotted identifiers and ellipses stay together.
        return text[k] != "." and (not text[k].isalnum() or "\u4e00" <= text[k] <= "\u9fff")
    while k < len(text) and text[k].isspace():
        k += 1
    if k == len(text):
        return True
    nxt = text[k]
    # Modern Georgian prose normally starts sentences with lowercase letters.
    if nxt.islower() and not "\u10d0" <= nxt <= "\u10ff":
        return False
    return nxt not in ",;:)」』"


def _should_merge_with_next(left: str, right: str) -> bool:
    """Post-pass glue for residual citation / short-label fragments."""
    if not left or not right:
        return False
    l = left.rstrip()
    r = right.lstrip()

    # Short label ending with : / ：
    if l[-1:] in _COLON_CHARS and not _ARMENIAN.search(l):
        # label length without trailing colon
        body = l[:-1].strip()
        if 0 < len(body) <= _SHORT_LABEL_MAX and "\n" not in body:
            # avoid merging if label itself looks like a full sentence
            if not re.search(r"[.!?。！？]", body):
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

    return False


def _merge_fragments(parts: List[str]) -> List[str]:
    if not parts:
        return parts
    out: List[str] = [parts[0]]
    for p in parts[1:]:
        if _should_merge_with_next(out[-1], p):
            # Prefer single space; keep no double spaces
            a, b = out[-1].rstrip(), p.lstrip()
            out[-1] = f"{a} {b}"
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
            while end < n and s[end] in _STOPS:
                end += 1
            while end < n and s[end] in _TRAILING:
                end += 1
            piece = s[start:end].strip()
            # Keep isolated punctuation/emoji inside a real paragraph. If this
            # fragment has no letters, carry it forward to the next sentence.
            if drop_contentless and is_contentless(piece):
                i = end
                continue
            if piece:
                sentences.append(piece)
            while end < n and s[end].isspace():
                end += 1
            start = end
            i = end
            continue
        i += 1

    tail = s[start:].strip()
    if tail:
        if drop_contentless and is_contentless(tail):
            if sentences:
                sentences[-1] += " " + tail
        else:
            sentences.append(tail)

    if not sentences:
        return [] if (drop_contentless and is_contentless(s)) else [s]

    return _merge_fragments(sentences)


def split_all_sentences(paragraphs: List[str], *, drop_contentless: bool = True) -> List[str]:
    out: List[str] = []
    for p in paragraphs:
        out.extend(split_sentences(p, drop_contentless=drop_contentless))
    return out

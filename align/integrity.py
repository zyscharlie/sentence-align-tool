"""Integrity audits: no invent / no drop / no reorder (reconstructibility)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence


def _bag(text: str) -> str:
    """Whitespace-stripped content for comparison."""
    return re.sub(r"\s+", "", text or "")


@dataclass
class ColumnAudit:
    column: str
    ok: bool
    expected_len: int
    actual_len: int
    missing_preview: str = ""
    extra_preview: str = ""


@dataclass
class IntegrityReport:
    ok: bool
    columns: List[ColumnAudit] = field(default_factory=list)
    message: str = ""

    def summary(self) -> str:
        if self.ok:
            return "integrity PASS"
        bad = [c.column for c in self.columns if not c.ok]
        return f"integrity FAIL: {', '.join(bad)} — {self.message}"


def reconstruct_column(cells: Sequence[Optional[str]], sep: str = "") -> str:
    """Concatenate non-empty cells in order (no invented separators for bag check)."""
    parts = []
    for c in cells:
        if c is None:
            continue
        s = str(c).strip()
        if s:
            parts.append(s)
    if sep:
        return sep.join(parts)
    return "".join(parts)


def audit_column(expected_clean: str, output_cells: Sequence[Optional[str]], column: str) -> ColumnAudit:
    """Compare whitespace-stripped bags of expected vs reconstructed output."""
    from .clean import normalize_for_integrity

    exp = normalize_for_integrity(expected_clean)
    # Output cells are already cleaned sentence pieces — bag them directly.
    act = _bag(reconstruct_column(output_cells, sep=""))
    ok = exp == act
    missing = ""
    extra = ""
    if not ok:
        # Simple diff preview: find first mismatch region
        if len(act) < len(exp):
            # find subsequence issues — show prefix of expected not in actual
            for i, ch in enumerate(exp):
                if i >= len(act) or act[i] != ch:
                    missing = exp[i : i + 40]
                    break
        elif len(act) > len(exp):
            for i, ch in enumerate(act):
                if i >= len(exp) or exp[i] != ch:
                    extra = act[i : i + 40]
                    break
        else:
            for i, (a, b) in enumerate(zip(exp, act)):
                if a != b:
                    missing = exp[i : i + 40]
                    extra = act[i : i + 40]
                    break
    return ColumnAudit(
        column=column,
        ok=ok,
        expected_len=len(exp),
        actual_len=len(act),
        missing_preview=missing,
        extra_preview=extra,
    )


def audit_document(
    originals: Dict[str, str],
    output_columns: Dict[str, Sequence[Optional[str]]],
) -> IntegrityReport:
    """Audit all provided columns for one document."""
    cols: List[ColumnAudit] = []
    for name, expected in originals.items():
        cells = output_columns.get(name, [])
        cols.append(audit_column(expected, cells, name))
    ok = all(c.ok for c in cols)
    msg = ""
    if not ok:
        parts = []
        for c in cols:
            if not c.ok:
                parts.append(
                    f"{c.column}(exp={c.expected_len},act={c.actual_len},"
                    f"miss={c.missing_preview!r},extra={c.extra_preview!r})"
                )
        msg = "; ".join(parts)
    return IntegrityReport(ok=ok, columns=cols, message=msg)


def assert_order_preserved(cells: Sequence[Optional[str]], original: str) -> bool:
    """Check that non-empty cells appear as an ordered cover of the cleaned original bag.

    Stronger than bag equality: each cell's bag must be a contiguous subsequence
    advancing through the expected string.
    """
    from .clean import normalize_for_integrity

    exp = normalize_for_integrity(original)
    pos = 0
    for c in cells:
        if not c or not str(c).strip():
            continue
        piece = _bag(str(c))
        if not piece:
            continue
        idx = exp.find(piece, pos)
        if idx < 0:
            return False
        pos = idx + len(piece)
    return pos == len(exp) or _bag("".join(str(c) for c in cells if c)) == exp

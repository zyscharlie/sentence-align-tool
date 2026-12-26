"""End-to-end alignment pipeline: clean → paragraph N:M → sentence align on tgt spine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .clean import clean_text, split_paragraphs
from .dp import DPAligner, join_aligned
from .embed import embed_texts
from .integrity import IntegrityReport, audit_document
from .segment import split_sentences

logger = logging.getLogger(__name__)

ProgressCb = Optional[Callable[[str, float], None]]


@dataclass
class AlignConfig:
    """User-facing column mapping and knobs."""

    src_col: str = "src"
    tgt_col: str = "tgt"
    mt_cols: List[str] = field(default_factory=lambda: ["gemini", "gpt"])
    meta_cols: List[str] = field(default_factory=lambda: ["domain", "name"])
    review_threshold: float = 0.30
    skip_penalty: float = 0.09
    band_margin: int = 12
    model_name: str = "sentence-transformers/LaBSE"
    # Optional LLM micro-fix (BYOK). Off by default.
    use_llm_refine: bool = False
    llm_api_key: Optional[str] = None
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_max_rows: int = 40
    presegmented: bool = False
    precision: bool = False


@dataclass
class DocResult:
    rows: List[Dict[str, Any]]
    integrity: IntegrityReport
    review_rate: float
    n_rows: int


def _s(v: Any) -> str:
    if v is None or pd.isna(v):
        return ""
    return str(v)


def _join(texts: Sequence[str], idxs: Sequence[int], sep: str = " ") -> str:
    return join_aligned(texts, idxs, sep=sep)


def align_units_to_spine(
    spine: Sequence[str],
    other: Sequence[str],
    aligner: DPAligner,
    *,
    spine_vecs=None,
    other_vecs=None,
    sep: str = " ",
) -> List[Dict[str, Any]]:
    """Align `other` units to `spine` units; emit ordered rows covering both fully.

    Each row: {spine, other, type, score, needs_review, spine_idxs, other_idxs}
    """
    if not spine and not other:
        return []
    if not spine:
        return [
            {
                "spine": "",
                "other": t,
                "type": "1:0",
                "score": 0.0,
                "needs_review": True,
                "spine_idxs": (),
                "other_idxs": (i,),
            }
            for i, t in enumerate(other)
        ]
    if not other:
        return [
            {
                "spine": t,
                "other": "",
                "type": "0:1",
                "score": 0.0,
                "needs_review": True,
                "spine_idxs": (i,),
                "other_idxs": (),
            }
            for i, t in enumerate(spine)
        ]

    al = aligner.align(
        list(other),
        list(spine),
        src_vecs=other_vecs,
        tgt_vecs=spine_vecs,
    )
    rows: List[Dict[str, Any]] = []
    for a in al:
        rows.append(
            {
                "spine": _join(spine, a.tgt_indices, sep=sep),
                "other": _join(other, a.src_indices, sep=sep),
                "type": a.align_type,
                "score": float(a.score),
                "needs_review": bool(
                    a.needs_review or a.align_type in ("1:0", "0:1")
                ),
                "spine_idxs": a.tgt_indices,
                "other_idxs": a.src_indices,
            }
        )
    return rows


def _document_vectors(paragraphs: Dict[str, List[str]], model_name: str, *, presegmented=False):
    """Encode each distinct paragraph or sentence once, in document-local batches."""
    sentences = {
        p: ([p] if presegmented else split_sentences(p)) for p in dict.fromkeys(
            p for column in paragraphs.values() for p in column
        )
    }
    units = list(dict.fromkeys([*sentences, *(s for group in sentences.values() for s in group)]))
    lookup = dict(zip(units, embed_texts(units, model_name=model_name))) if units else {}

    def vectors(texts):
        missing = list(dict.fromkeys(t for t in texts if t not in lookup))
        if missing:
            lookup.update(zip(missing, embed_texts(missing, model_name=model_name), strict=True))
        return np.stack([lookup[t] for t in texts]) if texts else None

    return sentences, vectors


def _paragraph_groups(paragraphs, aligner, vectors):
    """Re-align sentences across paragraph breaks that any column bridges.

    A boundary is safe only if no column's link crosses it. Grouping at the
    common boundaries lets a single MT paragraph cover multiple target
    paragraphs without assigning its entire text to the first target.
    """
    spine = paragraphs["tgt"]
    spine_vecs = vectors(spine)
    boundaries = set(range(len(spine) + 1))
    paths = {}
    for key, texts in paragraphs.items():
        if key == "tgt":
            continue
        paths[key] = align_units_to_spine(
            spine, texts, aligner, spine_vecs=spine_vecs, other_vecs=vectors(texts), sep="\n"
        )
        for link in paths[key]:
            boundaries.difference_update(link["spine_idxs"][1:])

    cuts = sorted(boundaries)
    # Even slots hold unmatched paragraphs at a cut, odd slots the shared spans.
    groups = [{k: [] for k in paragraphs} for _ in range(2 * len(cuts) - 1)]
    slots = {}
    for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
        groups[2*i + 1]["tgt"] = spine[start:end]
        for pos in range(start, end):
            slots[pos] = 2*i + 1
    for key, path in paths.items():
        pos = 0
        for link in path:
            slot = slots.get(pos, len(groups))
            if not link["spine_idxs"] and pos in boundaries:
                slot -= 1
            groups[slot][key].extend(paragraphs[key][j] for j in link["other_idxs"])
            pos += len(link["spine_idxs"])
    return [group for group in groups if any(group.values())]


def _attach_mt_to_base(base_rows, mt_rows, mt_name):
    """Project each MT link once, following its start position along the target."""
    events = []
    pos = 0
    for link in mt_rows:
        events.append((pos, link))
        pos += len(link["spine_idxs"])

    out = []
    cursor = 0

    def flush_orphans(boundary):
        nonlocal cursor
        while cursor < len(events):
            pos, link = events[cursor]
            if pos > boundary or link["spine_idxs"]:
                break
            out.append({
                "spine": "", "other": "", "spine_idxs": (), "type": "0:0",
                "score": 0.0, "needs_review": True,
                mt_name: link["other"], f"{mt_name}_type": link["type"],
            })
            cursor += 1

    for base in base_rows:
        row = dict(base)
        idxs = row["spine_idxs"]
        if not idxs:
            # A gap in the base path does not advance the MT cursor.
            row[mt_name], row[f"{mt_name}_type"] = "", "0:0"
        else:
            flush_orphans(idxs[0])
            links = []
            # A gap *inside* a multi-unit base row belongs between its links.
            while cursor < len(events) and events[cursor][0] <= idxs[-1]:
                links.append(events[cursor][1])
                cursor += 1
            row[mt_name] = " ".join(l["other"] for l in links if l["other"])
            row[f"{mt_name}_type"] = "+".join(l["type"] for l in links) or "absorbed"
            if links:
                row["score"] = min(row["score"], *(l["score"] for l in links))
                row["needs_review"] |= any(l["needs_review"] for l in links)
        out.append(row)
    flush_orphans(pos)
    if cursor != len(events):
        raise ValueError("Incomplete target coverage while attaching an MT column")
    return out


def _sentence_rows(columns, aligner, vectors):
    spine = columns["tgt"]
    spine_vecs = vectors(spine)

    def links(texts):
        return align_units_to_spine(
            spine, texts, aligner, spine_vecs=spine_vecs, other_vecs=vectors(texts)
        )

    rows = links(columns["src"])
    names = [k for k in columns if k not in ("src", "tgt")]
    # Keep user headers such as "other" out of the internal path records.
    for num, name in enumerate(names):
        rows = _attach_mt_to_base(rows, links(columns[name]), f"_mt{num}")

    output = []
    for r in rows:
        item = {
            "src": r["other"], "tgt": r["spine"], "src_type": r["type"],
            "score": r["score"], "needs_review": r["needs_review"],
        }
        for num, k in enumerate(names):
            item[k] = r.get(f"_mt{num}", "")
            item[f"{k}_type"] = r.get(f"_mt{num}_type", "0:0")
        output.append(item)
    return output


def align_paragraph_group(
    src_para: str,
    tgt_para: str,
    mt_paras: Dict[str, str],
    aligner: DPAligner,
) -> List[Dict[str, Any]]:
    """Sentence-align one paragraph group with tgt as spine."""
    texts = {"src": src_para, "tgt": tgt_para, **mt_paras}
    paragraphs = {k: split_paragraphs(v) for k, v in texts.items()}
    sentences, vectors = _document_vectors(paragraphs, AlignConfig.model_name)
    columns = {k: [s for p in ps for s in sentences[p]] for k, ps in paragraphs.items()}
    return _sentence_rows(columns, aligner, vectors)


def merge_orphan_rows(rows: List[Dict[str, Any]], mt_keys: Sequence[str]) -> List[Dict[str, Any]]:
    """Fold 1:0 / MT-only orphan rows into the nearest content row (zero-loss).

    Orphans stay as separate rows only when there is no neighbor to absorb them
    (should be rare). This keeps review volume under control while preserving text.
    """
    if not rows:
        return rows

    text_cols = ["src", "tgt", *mt_keys]

    def is_orphan(r: Dict[str, Any]) -> bool:
        return not str(r.get("tgt") or "").strip()

    def absorb(dst: Dict[str, Any], src_row: Dict[str, Any], *, prepend: bool = False) -> None:
        for col in text_cols:
            a = str(dst.get(col) or "").strip()
            b = str(src_row.get(col) or "").strip()
            if not b:
                continue
            if not a:
                dst[col] = b
            elif prepend:
                dst[col] = f"{b} {a}".strip()
            else:
                dst[col] = f"{a} {b}".strip()
        dst["needs_review"] = True
        dst["score"] = min(float(dst.get("score") or 0), float(src_row.get("score") or 0))

    # Special case: no tgt spine at all (missing human translation) — collapse by para_idx
    if all(is_orphan(r) for r in rows):
        collapsed: List[Dict[str, Any]] = []
        by_para: Dict[Any, Dict[str, Any]] = {}
        order: List[Any] = []
        for r in rows:
            key = r.get("para_idx", id(r))
            if key not in by_para:
                by_para[key] = dict(r)
                order.append(key)
            else:
                absorb(by_para[key], r)
        for key in order:
            row = by_para[key]
            row["needs_review"] = True
            collapsed.append(row)
        return collapsed

    out: List[Dict[str, Any]] = []
    pending_leading: List[Dict[str, Any]] = []

    for r in rows:
        if is_orphan(r):
            if out and out[-1].get("para_idx") == r.get("para_idx") and out[-1].get("doc_id") == r.get("doc_id"):
                absorb(out[-1], r, prepend=False)
            else:
                pending_leading.append(r)
            continue
        if pending_leading:
            same = [
                p for p in pending_leading
                if p.get("para_idx") == r.get("para_idx") and p.get("doc_id") == r.get("doc_id")
            ]
            other = [p for p in pending_leading if p not in same]
            for p in reversed(same):
                absorb(r, p, prepend=True)
            # Orphans from other paragraphs stay as standalone rows (reviewable).
            out.extend(other)
            pending_leading.clear()
        out.append(r)

    if pending_leading:
        out.extend(pending_leading)

    return out


def align_document(
    src: str,
    tgt: str,
    mt: Dict[str, str],
    *,
    aligner: Optional[DPAligner] = None,
    meta: Optional[Dict[str, Any]] = None,
    doc_id: Any = 0,
    sheet: str = "",
    model_name: str = AlignConfig.model_name,
    use_llm_refine: bool = False,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    llm_max_rows: int = 40,
    presegmented: bool = False,
    precision: bool = False,
) -> DocResult:
    """Align one parallel document (one Excel row)."""
    aligner = aligner or DPAligner(precision=precision, model_name=model_name)
    meta = meta or {}

    src_c = clean_text(src)
    tgt_c = clean_text(tgt)
    mt_c = {k: clean_text(v) for k, v in mt.items()}

    fields = ["src", "tgt", "sheet", "doc_id", "para_idx", "sent_idx", "score",
              "needs_review", "integrity_ok", "missing_tgt", "src_type",
              *mt, *(f"{k}_type" for k in mt), *meta]
    if len(fields) != len(set(fields)):
        raise ValueError("Extra columns and metadata must have distinct, non-reserved names")
    originals = {"src": src_c, "tgt": tgt_c, **mt_c}
    paragraphs = {k: split_paragraphs(v) for k, v in originals.items()}
    spine_fallback = not paragraphs["tgt"] and bool(paragraphs["src"])
    if spine_fallback:
        paragraphs["tgt"] = paragraphs["src"]

    sentences, vectors = _document_vectors(paragraphs, model_name, presegmented=presegmented)
    # Each nonempty content line is already one unit. Search the full document
    # once and preserve evidence of omissions as separate review rows.
    # The precision model was fitted to sentence groups, not paragraphs.
    coarse = replace(aligner, precision=False) if aligner.precision else aligner
    groups = [paragraphs] if presegmented else _paragraph_groups(paragraphs, coarse, vectors)
    all_rows: List[Dict[str, Any]] = []
    for pidx, group in enumerate(groups, start=1):
        columns = {k: [s for p in ps for s in sentences[p]] for k, ps in group.items()}
        inferred = False
        if aligner.precision and not presegmented and not spine_fallback:
            from .boundaries import recover

            inferred = recover(columns, vectors)
        rows = _sentence_rows(columns, aligner, vectors)
        if inferred:
            for row in rows:
                row["needs_review"] = True
        # Merge only within a paragraph and before clearing the fallback spine.
        if not presegmented:
            if not aligner.precision:
                rows = merge_orphan_rows(rows, list(mt))
            # When one script has too few stops, even the widest legal
            # matches cannot pair all units. A high cosine can hide this.
            sizes = [len(v) for v in columns.values() if v]
            if sizes and max(sizes) > min(sizes) * aligner.max_merge:
                for row in rows:
                    row["needs_review"] = True
        for si, row in enumerate(rows, start=1):
            if spine_fallback:
                if aligner.precision:
                    row["needs_review"] = True
                row["tgt"] = ""
                row["missing_tgt"] = True
            all_rows.append({
                **meta, "sheet": sheet, "doc_id": doc_id,
                "para_idx": pidx, "sent_idx": si, **row,
            })

    # The precision decision applies only to the text that was scored.
    pre_edit = [tuple(r[k] for k in originals) for r in all_rows] if aligner.precision else None
    # Optional BYOK LLM micro-fix on remaining review rows (off by default).
    try:
        from .llm_refine import llm_enabled, refine_review_rows

        do_llm = bool(use_llm_refine or llm_enabled())
        if do_llm:
            all_rows = refine_review_rows(
                all_rows,
                text_cols=["src", "tgt", *mt.keys()],
                api_key=llm_api_key,
                model=llm_model,
                base_url=llm_base_url,
                max_rows=llm_max_rows,
                enabled=True,
            )
    except Exception:
        logger.exception("LLM refine skipped")

    if pre_edit is not None and pre_edit != [tuple(r.get(k) for k in originals) for r in all_rows]:
        for row in all_rows:
            row["needs_review"] = True

    out_cols = {k: [r.get(k, "") for r in all_rows] for k in originals}
    integrity = audit_document(originals, out_cols)
    n = len(all_rows) or 1
    n_review = sum(1 for r in all_rows if r.get("needs_review"))
    return DocResult(
        rows=all_rows,
        integrity=integrity,
        review_rate=n_review / n,
        n_rows=len(all_rows),
    )


def align_dataframe(
    df: pd.DataFrame,
    config: AlignConfig,
    *,
    sheet: str = "",
    progress: ProgressCb = None,
    aligner: Optional[DPAligner] = None,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Align every row of a DataFrame. Returns (result_df, stats)."""
    aligner = aligner or DPAligner(
        skip_penalty=config.skip_penalty,
        band_margin=config.band_margin,
        review_threshold=config.review_threshold,
        precision=config.precision,
        model_name=config.model_name,
    )

    for req in (config.src_col, config.tgt_col):
        if req not in df.columns:
            raise KeyError(
                f"Required column {req!r} not in sheet columns: {list(df.columns)}"
            )
    mt_cols = [c for c in config.mt_cols if c and c in df.columns]
    meta_cols = [c for c in config.meta_cols if c and c in df.columns]

    chosen = [config.src_col, config.tgt_col, *mt_cols, *meta_cols]
    if len(set(chosen)) != len(chosen):
        raise ValueError("Each input column must have only one role")

    all_rows: List[Dict[str, Any]] = []
    n_fail = 0
    review_rows = 0
    total_out = 0
    n_docs = len(df)

    for i, (_, row) in enumerate(df.iterrows()):
        if progress:
            progress(f"{sheet or 'sheet'} doc {i + 1}/{n_docs}", (i + 1) / max(n_docs, 1))
        src = _s(row.get(config.src_col, ""))
        tgt = _s(row.get(config.tgt_col, ""))
        mt = {c: _s(row.get(c, "")) for c in mt_cols}
        meta = {c: _s(row.get(c, "")) for c in meta_cols}

        result = align_document(
            src,
            tgt,
            mt,
            aligner=aligner,
            meta=meta,
            doc_id=i + 1,
            sheet=sheet,
            model_name=config.model_name,
            presegmented=config.presegmented,
            use_llm_refine=config.use_llm_refine,
            llm_api_key=config.llm_api_key,
            llm_model=config.llm_model,
            llm_base_url=config.llm_base_url,
            llm_max_rows=config.llm_max_rows,
        )
        if not result.integrity.ok:
            n_fail += 1
            logger.warning("Doc %s integrity fail: %s", i + 1, result.integrity.summary())
            for r in result.rows:
                r["needs_review"] = True
                r["integrity_ok"] = False
        else:
            for r in result.rows:
                r["integrity_ok"] = True
        all_rows.extend(result.rows)
        review_rows += sum(1 for r in result.rows if r.get("needs_review"))
        total_out += result.n_rows

    out_df = pd.DataFrame(all_rows)
    preferred = [
        "sheet",
        "doc_id",
        "para_idx",
        "sent_idx",
        *meta_cols,
        "src",
        "tgt",
        *mt_cols,
        "src_type",
        *[f"{c}_type" for c in mt_cols],
        "score",
        "needs_review",
        "integrity_ok",
    ]
    if out_df.empty:
        out_df = pd.DataFrame(columns=preferred)
    else:
        cols = [c for c in preferred if c in out_df.columns] + [
            c for c in out_df.columns if c not in preferred
        ]
        out_df = out_df[cols]
        if "missing_tgt" in out_df:
            out_df["missing_tgt"] = out_df["missing_tgt"].eq(True)

    stats = {
        "n_docs": n_docs,
        "n_rows": total_out,
        "review_rows": review_rows,
        "review_rate": (review_rows / total_out) if total_out else 0.0,
        "integrity_failures": n_fail,
        "mt_cols": mt_cols,
        "meta_cols": meta_cols,
    }
    return out_df, stats


def align_workbook(
    path: str,
    sheets: Sequence[str],
    config: AlignConfig,
    *,
    progress: ProgressCb = None,
) -> tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Align selected sheets from an Excel workbook."""
    aligner = DPAligner(
        skip_penalty=config.skip_penalty,
        band_margin=config.band_margin,
        review_threshold=config.review_threshold,
        precision=config.precision,
        model_name=config.model_name,
    )

    results: Dict[str, pd.DataFrame] = {}
    all_stats: Dict[str, Any] = {"sheets": {}}
    for sheet in sheets:
        df = pd.read_excel(path, sheet_name=sheet, keep_default_na=False, dtype=str)
        out, stats = align_dataframe(
            df, config, sheet=sheet, progress=progress, aligner=aligner
        )
        results[sheet] = out
        all_stats["sheets"][sheet] = stats

    tr = sum(s["n_rows"] for s in all_stats["sheets"].values())
    rr = sum(s["review_rows"] for s in all_stats["sheets"].values())
    all_stats["n_rows"] = tr
    all_stats["review_rows"] = rr
    all_stats["review_rate"] = (rr / tr) if tr else 0.0
    all_stats["integrity_failures"] = sum(
        s["integrity_failures"] for s in all_stats["sheets"].values()
    )
    return results, all_stats

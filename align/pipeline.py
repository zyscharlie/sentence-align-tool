"""End-to-end alignment pipeline: clean → paragraph N:M → sentence align on tgt spine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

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
    skip_penalty: float = 0.30
    band_margin: int = 12
    model_name: str = "sentence-transformers/LaBSE"
    # Optional LLM micro-fix (BYOK). Off by default.
    use_llm_refine: bool = False
    llm_api_key: Optional[str] = None
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_max_rows: int = 40


@dataclass
class DocResult:
    rows: List[Dict[str, Any]]
    integrity: IntegrityReport
    review_rate: float
    n_rows: int


def _s(v: Any) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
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


def _attach_mt_to_base(
    base_rows: List[Dict[str, Any]],
    spine: Sequence[str],
    mt_name: str,
    mt_units: Sequence[str],
    aligner: DPAligner,
    *,
    spine_vecs=None,
    sep: str = " ",
) -> List[Dict[str, Any]]:
    """Attach one MT column onto base spine-aligned rows without dropping MT text.

    MT alignments that cover the same spine idxs are merged into that base row.
    MT 1:0 orphans become extra rows (empty spine/src) inserted in order.
    """
    mt_vecs = embed_texts(list(mt_units)) if mt_units else None
    mt_rows = align_units_to_spine(
        spine, mt_units, aligner, spine_vecs=spine_vecs, other_vecs=mt_vecs, sep=sep
    )

    # Map first spine idx → MT text/type
    mt_by_first: Dict[int, Dict[str, Any]] = {}
    mt_orphans: List[Tuple[int, Dict[str, Any]]] = []
    next_spine = 0
    for ev in mt_rows:
        if not ev["spine_idxs"]:
            mt_orphans.append((next_spine, ev))
            continue
        first = ev["spine_idxs"][0]
        mt_by_first[first] = ev
        next_spine = max(ev["spine_idxs"]) + 1

    # Also index every spine idx → owning first
    owner: Dict[int, int] = {}
    for ev in mt_rows:
        if not ev["spine_idxs"]:
            continue
        first = ev["spine_idxs"][0]
        for idx in ev["spine_idxs"]:
            owner[idx] = first

    out: List[Dict[str, Any]] = []
    orphan_i = 0

    def flush(before: int):
        nonlocal orphan_i
        while orphan_i < len(mt_orphans) and mt_orphans[orphan_i][0] <= before:
            ev = mt_orphans[orphan_i][1]
            orphan_i += 1
            row = {
                "spine": "",
                "other": "",  # src empty
                "type": "0:0",
                "score": 0.0,
                "needs_review": True,
                "spine_idxs": (),
                "other_idxs": (),
                mt_name: ev["other"],
                f"{mt_name}_type": ev["type"],
                "_is_mt_orphan": True,
            }
            out.append(row)

    for br in base_rows:
        # insertion point = first spine idx or end
        before = br["spine_idxs"][0] if br["spine_idxs"] else (
            max((max(r["spine_idxs"]) for r in base_rows if r["spine_idxs"]), default=-1) + 1
        )
        # For 1:0 base orphans, insert MT orphans that belong before current next_spine.
        # Use next expected spine from previous rows — approximate with before.
        flush(before if br["spine_idxs"] else before)

        row = dict(br)
        if br["spine_idxs"]:
            first = br["spine_idxs"][0]
            spine_set = set(br["spine_idxs"])
            # Gather MT texts whose SPAN START lies in this base row (avoid duplicating
            # a 1:2 MT block onto every absorbed spine row).
            owners: List[int] = []
            seen: set[int] = set()
            for idx in br["spine_idxs"]:
                ow = owner.get(idx)
                if ow is None or ow in seen:
                    continue
                if ow in spine_set:
                    seen.add(ow)
                    owners.append(ow)
            texts = []
            types = []
            scores = []
            review = False
            for ow in owners:
                ev = mt_by_first[ow]
                if ev["other"]:
                    texts.append(ev["other"])
                types.append(ev["type"])
                scores.append(ev["score"])
                review = review or ev["needs_review"]
            if sep == "\n":
                row[mt_name] = "\n".join(texts)
            else:
                row[mt_name] = " ".join(texts)
            row[f"{mt_name}_type"] = (
                types[0] if len(types) == 1 else ("+".join(types) if types else "0:1")
            )
            if not texts:
                covered_elsewhere = any(
                    owner.get(idx) is not None and owner[idx] not in spine_set
                    for idx in br["spine_idxs"]
                )
                if covered_elsewhere:
                    row[f"{mt_name}_type"] = "absorbed"
                else:
                    row[f"{mt_name}_type"] = "0:1"
                    row["needs_review"] = True
            else:
                row["needs_review"] = row.get("needs_review", False) or review
                if scores:
                    base_score = float(row.get("score") or 0)
                    row["score"] = min(base_score, min(scores)) if base_score else min(scores)
        else:
            row[mt_name] = ""
            row[f"{mt_name}_type"] = "0:0"
        out.append(row)

    flush(10**9)
    return out


def align_paragraph_group(
    src_para: str,
    tgt_para: str,
    mt_paras: Dict[str, str],
    aligner: DPAligner,
) -> List[Dict[str, Any]]:
    """Sentence-align one paragraph group with tgt as spine."""
    tgt_sents = split_sentences(tgt_para) if tgt_para else []
    src_sents = split_sentences(src_para) if src_para else []
    mt_sents = {k: (split_sentences(v) if v else []) for k, v in mt_paras.items()}

    spine_vecs = embed_texts(tgt_sents) if tgt_sents else None
    src_vecs = embed_texts(src_sents) if src_sents else None

    base = align_units_to_spine(
        tgt_sents,
        src_sents,
        aligner,
        spine_vecs=spine_vecs,
        other_vecs=src_vecs,
        sep=" ",
    )

    # Normalize base keys for output
    rows = []
    for br in base:
        rows.append(
            {
                "src": br["other"],
                "tgt": br["spine"],
                "src_type": br["type"],
                "score": br["score"],
                "needs_review": br["needs_review"],
                "spine_idxs": br["spine_idxs"],
                "other_idxs": br["other_idxs"],
            }
        )

    # Attach MT columns one by one (may insert orphan rows)
    working = rows
    for k, sents in mt_sents.items():
        # Convert working back to base-like for attach, then map fields
        base_like = [
            {
                "spine": r["tgt"],
                "other": r["src"],
                "type": r["src_type"],
                "score": r["score"],
                "needs_review": r["needs_review"],
                "spine_idxs": r.get("spine_idxs", ()),
                "other_idxs": r.get("other_idxs", ()),
                **{mk: r[mk] for mk in r if mk.endswith("_type") or mk in mt_paras},
            }
            for r in working
        ]
        attached = _attach_mt_to_base(
            base_like,
            tgt_sents,
            k,
            sents,
            aligner,
            spine_vecs=spine_vecs,
            sep=" ",
        )
        new_working = []
        for r in attached:
            item = {
                "src": r.get("other", r.get("src", "")),
                "tgt": r.get("spine", r.get("tgt", "")),
                "src_type": r.get("type", r.get("src_type", "")),
                "score": r.get("score", 0.0),
                "needs_review": r.get("needs_review", False),
                "spine_idxs": r.get("spine_idxs", ()),
                "other_idxs": r.get("other_idxs", ()),
            }
            # preserve previously attached MT cols
            for prev_k in mt_paras:
                if prev_k == k:
                    item[prev_k] = r.get(k, "")
                    item[f"{prev_k}_type"] = r.get(f"{prev_k}_type", "")
                else:
                    item[prev_k] = r.get(prev_k, "")
                    item[f"{prev_k}_type"] = r.get(f"{prev_k}_type", "")
            new_working.append(item)
        working = new_working

    # Ensure all mt keys exist
    for r in working:
        for k in mt_paras:
            r.setdefault(k, "")
            r.setdefault(f"{k}_type", "")
        r.pop("spine_idxs", None)
        r.pop("other_idxs", None)
    return working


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

    for r in out:
        low = 0 < float(r.get("score") or 0) < 0.30
        orphan_type = r.get("src_type") in ("1:0", "0:1")
        r["needs_review"] = bool(low or orphan_type)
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
    use_llm_refine: bool = False,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    llm_max_rows: int = 40,
) -> DocResult:
    """Align one parallel document (one Excel row)."""
    aligner = aligner or DPAligner()
    meta = meta or {}

    src_c = clean_text(src)
    tgt_c = clean_text(tgt)
    mt_c = {k: clean_text(v) for k, v in mt.items()}

    # Missing human tgt → fall back to src as structural spine; leave tgt blank on emit.
    spine_fallback = False
    if not split_paragraphs(tgt_c) and split_paragraphs(src_c):
        spine_fallback = True
        tgt_for_align = src_c
    else:
        tgt_for_align = tgt_c

    src_paras = split_paragraphs(src_c)
    tgt_paras = split_paragraphs(tgt_for_align)
    mt_paras_list = {k: split_paragraphs(v) for k, v in mt_c.items()}

    src_pvecs = embed_texts(src_paras) if src_paras else None
    tgt_pvecs = embed_texts(tgt_paras) if tgt_paras else None

    # Paragraph-level: align src paragraphs to tgt paragraphs
    para_base = align_units_to_spine(
        tgt_paras,
        src_paras,
        aligner,
        spine_vecs=tgt_pvecs,
        other_vecs=src_pvecs,
        sep="\n",
    )

    # Attach MT at paragraph level similarly
    working_paras = [
        {
            "src": br["other"],
            "tgt": br["spine"],
            "src_type": br["type"],
            "spine_idxs": br["spine_idxs"],
            "score": br["score"],
            "needs_review": br["needs_review"],
        }
        for br in para_base
    ]

    for k, paras in mt_paras_list.items():
        base_like = [
            {
                "spine": r["tgt"],
                "other": r["src"],
                "type": r.get("src_type", "1:1"),
                "score": r.get("score", 0.0),
                "needs_review": r.get("needs_review", False),
                "spine_idxs": r.get("spine_idxs", ()),
                "other_idxs": (),
                **{pk: r.get(pk, "") for pk in mt if pk != k},
                **{f"{pk}_type": r.get(f"{pk}_type", "") for pk in mt if pk != k},
            }
            for r in working_paras
        ]
        attached = _attach_mt_to_base(
            base_like,
            tgt_paras,
            k,
            paras,
            aligner,
            spine_vecs=tgt_pvecs,
            sep="\n",
        )
        new_wp = []
        for r in attached:
            item = {
                "src": r.get("other", ""),
                "tgt": r.get("spine", ""),
                "src_type": r.get("type", ""),
                "spine_idxs": r.get("spine_idxs", ()),
                "score": r.get("score", 0.0),
                "needs_review": r.get("needs_review", False),
            }
            for pk in mt:
                if pk == k:
                    item[pk] = r.get(k, "")
                else:
                    item[pk] = r.get(pk, "")
            new_wp.append(item)
        working_paras = new_wp

    all_rows: List[Dict[str, Any]] = []
    for pidx, prep in enumerate(working_paras, start=1):
        mt_text = {k: prep.get(k, "") for k in mt}
        sent_rows = align_paragraph_group(
            prep.get("src", ""),
            prep.get("tgt", ""),
            mt_text,
            aligner,
        )
        for si, r in enumerate(sent_rows, start=1):
            row = {
                **meta,
                "sheet": sheet,
                "doc_id": doc_id,
                "para_idx": pidx,
                "sent_idx": si,
                "src": r.get("src", ""),
                "tgt": r.get("tgt", ""),
                "src_type": r.get("src_type", ""),
                "score": float(r.get("score") or 0.0),
                "needs_review": bool(r.get("needs_review", False)),
            }
            for k in mt:
                row[k] = r.get(k, "")
                row[f"{k}_type"] = r.get(f"{k}_type", "")
            if spine_fallback:
                # Spine was src; keep text in src, leave human tgt blank.
                if not row.get("src"):
                    row["src"] = row.get("tgt", "")
                row["tgt"] = ""
                row["needs_review"] = True
            all_rows.append(row)

    all_rows = merge_orphan_rows(all_rows, list(mt.keys()))
    if spine_fallback and all_rows:
        # Empty tgt is obvious in the grid — don't inflate the review budget.
        for r in all_rows:
            r["needs_review"] = False
            r["missing_tgt"] = True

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

    out_cols = {
        "src": [r["src"] for r in all_rows],
        "tgt": [r["tgt"] for r in all_rows],
    }
    # Integrity against the *real* tgt (may be empty), not the fallback spine.
    originals = {"src": src_c, "tgt": tgt_c}
    for k, v in mt_c.items():
        out_cols[k] = [r.get(k, "") for r in all_rows]
        originals[k] = v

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
    )

    for req in (config.src_col, config.tgt_col):
        if req not in df.columns:
            raise KeyError(
                f"Required column {req!r} not in sheet columns: {list(df.columns)}"
            )
    mt_cols = [c for c in config.mt_cols if c and c in df.columns]
    meta_cols = [c for c in config.meta_cols if c and c in df.columns]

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
    if len(out_df):
        cols = [c for c in preferred if c in out_df.columns] + [
            c for c in out_df.columns if c not in preferred
        ]
        out_df = out_df[cols]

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
    )
    embed_texts(["warmup"])

    results: Dict[str, pd.DataFrame] = {}
    all_stats: Dict[str, Any] = {"sheets": {}}
    for sheet in sheets:
        df = pd.read_excel(path, sheet_name=sheet)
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

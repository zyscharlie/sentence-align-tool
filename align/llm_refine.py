"""Optional LLM micro-refinement (BYOK). Off by default.

Uses an OpenAI-compatible Chat Completions API (e.g. SiliconFlow).
Never ships with a baked-in key — set SILICONFLOW_API_KEY / LLM_API_KEY in the
environment, pass ``api_key=``, or use the CLI ``--llm-api-key`` flag.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V3"


def llm_enabled() -> bool:
    return os.environ.get("ALIGN_LLM_REFINE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _client(api_key: Optional[str] = None, base_url: Optional[str] = None):
    key = api_key or os.environ.get("SILICONFLOW_API_KEY") or os.environ.get("LLM_API_KEY")
    if not key:
        raise RuntimeError(
            "LLM refine is on but no API key found. "
            "Pass --llm-api-key / api_key= or set SILICONFLOW_API_KEY / LLM_API_KEY (BYOK)."
        )
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError(
            "openai package required for LLM refine: pip install openai"
        ) from e
    return OpenAI(
        api_key=key,
        base_url=base_url
        or os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
    )


def refine_review_rows(
    rows: List[Dict[str, Any]],
    *,
    text_cols: List[str],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_rows: int = 40,
    enabled: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Ask the LLM to suggest merge/keep for a small batch of needs_review rows.

    Conservative: only merges adjacent review rows when the model returns
    explicit merge instructions; never invents wording.

    ``enabled``: if None, fall back to env ``ALIGN_LLM_REFINE``; if False, no-op;
    if True, run even when the env flag is unset (CLI ``--llm``).
    """
    if enabled is None:
        enabled = llm_enabled()
    if not enabled:
        return rows

    review_idxs = [i for i, r in enumerate(rows) if r.get("needs_review")]
    if not review_idxs:
        return rows

    sample = review_idxs[:max_rows]
    payload = []
    for i in sample:
        item = {"i": i}
        for c in text_cols:
            item[c] = (rows[i].get(c) or "")[:500]
        payload.append(item)

    client = _client(api_key=api_key, base_url=base_url)
    model_name = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
    prompt = (
        "You help fix sentence alignment. Given numbered rows that may be "
        "over-segmented (esp. legal abbreviations), reply JSON only:\n"
        '{"merges":[[i,j],...]} meaning merge row i with row j (j=i+1 only).\n'
        "Only merge when j is clearly a citation/label continuation of i. "
        "Do not rewrite text. If unsure, return {\"merges\":[]}.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "Return strict JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        content = resp.choices[0].message.content or "{}"
        content = content.strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:].strip()
        data = json.loads(content)
        merges = data.get("merges") or []
    except Exception:
        logger.exception("LLM refine failed; leaving rows unchanged")
        return rows

    drop = set()
    for pair in sorted(merges, key=lambda p: p[0], reverse=True):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        i, j = int(pair[0]), int(pair[1])
        if j != i + 1 or i in drop or j in drop:
            continue
        if i < 0 or j >= len(rows):
            continue
        for c in text_cols:
            a = str(rows[i].get(c) or "").strip()
            b = str(rows[j].get(c) or "").strip()
            if a and b:
                rows[i][c] = f"{a} {b}"
            elif b:
                rows[i][c] = b
        rows[i]["needs_review"] = False
        drop.add(j)

    if drop:
        rows = [r for k, r in enumerate(rows) if k not in drop]
    return rows

"""Banded dynamic-programming N:M aligner with Gale-Church length prior."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .embed import cosine_matrix, embed_texts


@dataclass
class Alignment:
    """One alignment link between source-side and target-side spans."""

    src_indices: Tuple[int, ...]
    tgt_indices: Tuple[int, ...]
    align_type: str  # 1:1, 2:1, 1:2, 1:0, 0:1, 2:2
    score: float
    needs_review: bool = False

    @property
    def src_n(self) -> int:
        return len(self.src_indices)

    @property
    def tgt_n(self) -> int:
        return len(self.tgt_indices)


def _estimate_tokens(text: str) -> float:
    """Rough length for Gale-Church; CJK chars weighted higher than whitespace-split words."""
    cjk = len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text))
    non_cjk = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf]", "", text)
    latin = len(non_cjk.split())
    return cjk * 1.5 + latin * 1.3


def _gale_church(src_len: float, tgt_len: float, c: float = 1.0, s2: float = 6.8) -> float:
    """Log-likelihood-ish length score; higher is better (less negative)."""
    if src_len <= 0 or tgt_len <= 0:
        return -10.0
    mean = src_len * c
    var = max(s2 * src_len, 1e-6)
    delta = (tgt_len - mean) / math.sqrt(var)
    return -0.5 * delta * delta


def _mean_embed(vecs: np.ndarray, idxs: Sequence[int]) -> np.ndarray:
    if not idxs:
        return np.zeros(vecs.shape[1], dtype=np.float32)
    m = vecs[list(idxs)].mean(axis=0)
    n = np.linalg.norm(m) + 1e-9
    return (m / n).astype(np.float32)


@dataclass
class DPAligner:
    """Banded DP supporting 1:1, 2:1, 1:2, 2:2, 1:0, 0:1."""

    skip_penalty: float = 0.35
    w_len: float = 0.08
    band_margin: int = 8
    max_merge: int = 3
    review_threshold: float = 0.30
    deletion_cost_scale: float = 1.0

    def align(
        self,
        src_texts: Sequence[str],
        tgt_texts: Sequence[str],
        *,
        src_vecs: Optional[np.ndarray] = None,
        tgt_vecs: Optional[np.ndarray] = None,
    ) -> List[Alignment]:
        n, m = len(src_texts), len(tgt_texts)
        if n == 0 and m == 0:
            return []
        if n == 0:
            return [
                Alignment((), (j,), "0:1", 0.0, needs_review=True)
                for j in range(m)
            ]
        if m == 0:
            return [
                Alignment((i,), (), "1:0", 0.0, needs_review=True)
                for i in range(n)
            ]

        if src_vecs is None:
            src_vecs = embed_texts(list(src_texts))
        if tgt_vecs is None:
            tgt_vecs = embed_texts(list(tgt_texts))

        src_lens = [_estimate_tokens(t) for t in src_texts]
        tgt_lens = [_estimate_tokens(t) for t in tgt_texts]
        sim = cosine_matrix(src_vecs, tgt_vecs)

        # DP tables
        NEG = -1e9
        dp = np.full((n + 1, m + 1), NEG, dtype=np.float64)
        dp[0, 0] = 0.0
        bt: dict[tuple[int, int], tuple[int, int, str, float]] = {}

        def in_band(i: int, j: int) -> bool:
            if n == 0 or m == 0:
                return True
            # Map expected j ≈ i * m / n
            expected = i * m / max(n, 1)
            return abs(j - expected) <= self.band_margin + abs(n - m)

        # Initialize deletions / insertions along axes
        for i in range(1, n + 1):
            dp[i, 0] = dp[i - 1, 0] - self.skip_penalty * self.deletion_cost_scale
            bt[(i, 0)] = (i - 1, 0, "1:0", 0.0)
        for j in range(1, m + 1):
            dp[0, j] = dp[0, j - 1] - self.skip_penalty * self.deletion_cost_scale
            bt[(0, j)] = (0, j - 1, "0:1", 0.0)

        def local_score(si: Tuple[int, ...], tj: Tuple[int, ...]) -> float:
            sv = _mean_embed(src_vecs, si)
            tv = _mean_embed(tgt_vecs, tj)
            cos = float(sv @ tv)
            sl = sum(src_lens[k] for k in si)
            tl = sum(tgt_lens[k] for k in tj)
            # Heuristic c≈1 after token estimation equalizes CJK/Latin.
            gc = _gale_church(sl, tl)
            # Map gc from (-inf,0] into roughly [0,1] contribution.
            gc_n = math.exp(gc)  # (0,1]
            return (1.0 - self.w_len) * cos + self.w_len * gc_n

        for i in range(n + 1):
            for j in range(m + 1):
                if i == 0 and j == 0:
                    continue
                if not in_band(i, j) and i > 0 and j > 0:
                    continue
                candidates: List[Tuple[float, int, int, str, float]] = []

                # 1:0 deletion
                if i >= 1:
                    sc = -self.skip_penalty * self.deletion_cost_scale
                    candidates.append((dp[i - 1, j] + sc, i - 1, j, "1:0", 0.0))
                # 0:1 insertion
                if j >= 1:
                    sc = -self.skip_penalty * self.deletion_cost_scale
                    candidates.append((dp[i, j - 1] + sc, i, j - 1, "0:1", 0.0))

                # 1:1
                if i >= 1 and j >= 1:
                    ls = float(sim[i - 1, j - 1])
                    sl = src_lens[i - 1]
                    tl = tgt_lens[j - 1]
                    gc_n = math.exp(_gale_church(sl, tl))
                    ls = (1.0 - self.w_len) * ls + self.w_len * gc_n
                    candidates.append((dp[i - 1, j - 1] + ls, i - 1, j - 1, "1:1", ls))

                # 2:1, 1:2, 2:2, and optionally 3:1 / 1:3
                if self.max_merge >= 2:
                    if i >= 2 and j >= 1:
                        ls = local_score((i - 2, i - 1), (j - 1,))
                        candidates.append((dp[i - 2, j - 1] + ls, i - 2, j - 1, "2:1", ls))
                    if i >= 1 and j >= 2:
                        ls = local_score((i - 1,), (j - 2, j - 1))
                        candidates.append((dp[i - 1, j - 2] + ls, i - 1, j - 2, "1:2", ls))
                    if i >= 2 and j >= 2:
                        ls = local_score((i - 2, i - 1), (j - 2, j - 1))
                        candidates.append((dp[i - 2, j - 2] + ls, i - 2, j - 2, "2:2", ls))
                if self.max_merge >= 3:
                    if i >= 3 and j >= 1:
                        ls = local_score((i - 3, i - 2, i - 1), (j - 1,))
                        candidates.append((dp[i - 3, j - 1] + ls, i - 3, j - 1, "3:1", ls))
                    if i >= 1 and j >= 3:
                        ls = local_score((i - 1,), (j - 3, j - 2, j - 1))
                        candidates.append((dp[i - 1, j - 3] + ls, i - 1, j - 3, "1:3", ls))

                if not candidates:
                    continue
                best = max(candidates, key=lambda x: x[0])
                # Only update if better (or unset)
                if best[0] >= dp[i, j]:
                    dp[i, j] = best[0]
                    bt[(i, j)] = (best[1], best[2], best[3], best[4])

        # Backtrack — never silently drop
        alignments: List[Alignment] = []
        i, j = n, m
        while i > 0 or j > 0:
            if (i, j) not in bt:
                # Banding hole: force-align remaining as orphans.
                while i > 0:
                    alignments.append(
                        Alignment((i - 1,), (), "1:0", 0.0, needs_review=True)
                    )
                    i -= 1
                while j > 0:
                    alignments.append(
                        Alignment((), (j - 1,), "0:1", 0.0, needs_review=True)
                    )
                    j -= 1
                break
            pi, pj, atype, loc = bt[(i, j)]
            if atype == "1:0":
                alignments.append(Alignment((i - 1,), (), "1:0", 0.0, needs_review=True))
            elif atype == "0:1":
                alignments.append(Alignment((), (j - 1,), "0:1", 0.0, needs_review=True))
            elif atype == "1:1":
                alignments.append(
                    Alignment(
                        (i - 1,),
                        (j - 1,),
                        "1:1",
                        loc,
                        needs_review=loc < self.review_threshold,
                    )
                )
            elif atype == "2:1":
                alignments.append(
                    Alignment(
                        (i - 2, i - 1),
                        (j - 1,),
                        "2:1",
                        loc,
                        needs_review=loc < self.review_threshold,
                    )
                )
            elif atype == "1:2":
                alignments.append(
                    Alignment(
                        (i - 1,),
                        (j - 2, j - 1),
                        "1:2",
                        loc,
                        needs_review=loc < self.review_threshold,
                    )
                )
            elif atype == "2:2":
                alignments.append(
                    Alignment(
                        (i - 2, i - 1),
                        (j - 2, j - 1),
                        "2:2",
                        loc,
                        needs_review=loc < self.review_threshold,
                    )
                )
            elif atype == "3:1":
                alignments.append(
                    Alignment(
                        (i - 3, i - 2, i - 1),
                        (j - 1,),
                        "3:1",
                        loc,
                        needs_review=loc < self.review_threshold,
                    )
                )
            elif atype == "1:3":
                alignments.append(
                    Alignment(
                        (i - 1,),
                        (j - 3, j - 2, j - 1),
                        "1:3",
                        loc,
                        needs_review=loc < self.review_threshold,
                    )
                )
            else:
                # Unknown — treat as orphans
                if i > pi:
                    for k in range(pi, i):
                        alignments.append(Alignment((k,), (), "1:0", 0.0, needs_review=True))
                if j > pj:
                    for k in range(pj, j):
                        alignments.append(Alignment((), (k,), "0:1", 0.0, needs_review=True))
            i, j = pi, pj

        alignments.reverse()
        # needs_review already set from score < review_threshold and orphans.
        # Do not percentile-flag: that over-marks short docs and blows the 5% budget.
        return alignments


def join_aligned(texts: Sequence[str], indices: Sequence[int], sep: str = " ") -> str:
    """Concatenate texts at indices once (no duplication)."""
    parts = [texts[i] for i in indices if 0 <= i < len(texts)]
    return sep.join(parts)

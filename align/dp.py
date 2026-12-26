"""Monotone, banded alignment with length and local similarity evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .embed import embed_texts


@dataclass
class Alignment:
    """One alignment link between source-side and target-side spans."""

    src_indices: Tuple[int, ...]
    tgt_indices: Tuple[int, ...]
    align_type: str
    score: float
    needs_review: bool = False

    @property
    def src_n(self) -> int:
        return len(self.src_indices)

    @property
    def tgt_n(self) -> int:
        return len(self.tgt_indices)


@dataclass
class _Spans:
    """Arrays indexed by span start, for one fixed width."""

    vectors: np.ndarray
    lengths: np.ndarray
    neighbors: np.ndarray
    neighbor_count: np.ndarray


def _spans(texts: Sequence[str], vecs: np.ndarray, limit: int) -> dict[int, _Spans]:
    """Pool each candidate once. Short fragments carry less weight than full clauses."""
    vecs = np.asarray(vecs, dtype=np.float32)
    if vecs.ndim != 2 or len(vecs) != len(texts) or not np.isfinite(vecs).all():
        raise ValueError("Expected a finite 2D embedding matrix with one row per unit")
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    lengths = np.array([max(1, len(t.strip())) for t in texts], dtype=np.float64)
    weights = (lengths ** 0.75).astype(np.float32)
    # Relative lengths adapt to each document's language pair and translation direction.
    lengths /= lengths.sum()
    result = {}
    total = np.zeros_like(vecs)
    size = np.zeros_like(lengths)
    for width in range(1, min(limit, len(texts)) + 1):
        count = len(texts) - width + 1
        total[:count] += vecs[width - 1:] * weights[width - 1:, None]
        size[:count] += lengths[width - 1:]
        norm = np.linalg.norm(total[:count], axis=1, keepdims=True)
        pooled = total[:count] / np.maximum(norm, 1e-9)
        # Only immediate neighbors OUTSIDE the candidate can compete with it.
        neighbors = np.zeros_like(pooled)
        neighbors[1:] += vecs[:-width]
        neighbors[:-1] += vecs[width:]
        available = np.full(count, 2, dtype=np.float32)
        available[0] -= 1
        available[-1] -= 1
        result[width] = _Spans(pooled, size[:count].copy(), neighbors, available)
    return result


def _link_scores(src: _Spans, tgt: _Spans, i: int, js: slice, w_len: float) -> np.ndarray:
    """Path rewards. Centering avoids rewarding a path just for having more links."""
    cosine = tgt.vectors[js] @ src.vectors[i]
    # Per-neighbor baseline and weights selected on MAC-Dev with LaBSE.
    # Missing neighbors contribute zero evidence, including for one-sentence inputs.
    background = 0.15
    competitors = (tgt.neighbors[js] @ src.vectors[i]
                   + tgt.vectors[js] @ src.neighbors[i]
                   - background * (src.neighbor_count[i] + tgt.neighbor_count[js]))
    a, b = src.lengths[i], tgt.lengths[js]
    length_mismatch = 1 - np.minimum(a, b) / np.maximum(a, b)
    return cosine - background - 0.35 * competitors / 4 - w_len * length_mismatch


def _weak_match_scale(left: np.ndarray, right: np.ndarray) -> float:
    """Estimate shared signal when both cross-language cosines and peaks are low.

    Sample in both directions, bounding temporary space by 32 times the
    longer document. A flat matrix provides no evidence for this adjustment.
    """
    background = float(left.mean(axis=0) @ right.mean(axis=0))
    if background >= 0.17:
        return 0.0

    def peaks(a, b):
        indices = np.linspace(0, len(a) - 1, min(32, len(a)), dtype=int)
        return (a[indices] @ b.T).max(axis=1)

    peak = float(np.median(np.concatenate([peaks(left, right), peaks(right, left)])))
    if peak < 0.17 or peak - background < 0.08:
        return 0.0
    return min(1.0, (0.17 - background) / 0.06) * max(0.0, min(1.0, (0.55 - peak) / 0.17))


@dataclass
class DPAligner:
    """Search contiguous N:M spans, plus single-unit insertions and deletions."""

    skip_penalty: float = 0.09
    w_len: float = 0.18
    band_margin: int = 8
    max_merge: int = 5
    review_threshold: float = 0.30
    deletion_cost_scale: float = 1.0
    adaptive: bool = True
    precision: bool = False
    model_name: str = "sentence-transformers/LaBSE"

    def align(
        self,
        src_texts: Sequence[str],
        tgt_texts: Sequence[str],
        *,
        src_vecs: Optional[np.ndarray] = None,
        tgt_vecs: Optional[np.ndarray] = None,
    ) -> List[Alignment]:
        n, m = len(src_texts), len(tgt_texts)
        if not n or not m:
            return [Alignment((i,), (), "1:0", 0.0, True) for i in range(n)] + [
                Alignment((), (j,), "0:1", 0.0, True) for j in range(m)
            ]
        if src_vecs is None:
            src_vecs = embed_texts(list(src_texts), model_name=self.model_name)
        if tgt_vecs is None:
            tgt_vecs = embed_texts(list(tgt_texts), model_name=self.model_name)

        limit = max(1, self.max_merge)
        if self.precision and self.max_merge != 5:
            raise ValueError("Precision mode uses a five-unit first pass and its own wider search")
        src = _spans(src_texts, src_vecs, limit)
        tgt = _spans(tgt_texts, tgt_vecs, limit)
        # Retain 2:2 when configured for two-unit merges. Bound the joint
        # span to avoid swallowing long runs of weakly related sentences.
        steps = [(a, b) for a in src for b in tgt if a + b <= max(4, limit + 1)]
        gap = self.skip_penalty * self.deletion_cost_scale
        length_weight = self.w_len
        offset = 0.0
        if self.adaptive and min(n, m) >= 4:
            # A length ratio is more informative for longer translation units.
            # Use the shorter side's median, so a single long line cannot
            # override the policy for short dialogue or headings.
            typical = min(float(np.median([len(s.strip()) for s in side]))
                          for side in (src_texts, tgt_texts))
            strength = min(1.0, max(0.0, (typical - 40) / 50))
            # With weak but distinct translation peaks, a fixed centering
            # penalty favors merging adjacent pairs. Lower that penalty
            # without inflating the cosine shown to reviewers.
            weak = _weak_match_scale(src[1].vectors, tgt[1].vectors)
            offset = 0.18 * weak
            length_weight *= 1 + (2 / 3) * strength + 0.5 * weak
            gap *= 1 - (4 / 9) * strength
        margin = max(1, self.band_margin) + abs(n - m)
        # Keep only reachable columns and the preceding rows needed by a move.
        # Backpointers are pairs of span widths, including (1,0) and (0,1).
        first_end = min(m, margin) + 1
        history = {0: (0, -gap * np.arange(first_end, dtype=float))}
        trace = []
        for i in range(1, n + 1):
            center = round(i * m / n)
            lo, hi = max(0, center - margin), min(m, center + margin) + 1
            best = np.full(hi - lo, -np.inf)
            moves = np.zeros((hi - lo, 2), dtype=np.int32)
            for a, b in [(1, 0), *steps]:
                if a > i:
                    continue
                start, prev = history[i - a]
                left = max(lo, start + b)
                right = min(hi, start + len(prev) + b)
                if right <= left:
                    continue
                target = slice(left - b, right - b)
                reward = (_link_scores(src[a], tgt[b], i - a, target, length_weight) + offset
                          if b else -gap)
                values = prev[left - b - start:right - b - start] + reward
                cells = slice(left - lo, right - lo)
                better = values > best[cells]
                best[cells][better] = values[better]
                moves[cells][better] = (a, b)

            # A run of target-only gaps costs gap per step. Prefix maxima
            # implement best[j] = max(best[j], best[j-1] - gap) within the band.
            offsets = gap * np.arange(len(best))
            running = np.maximum.accumulate(best + offsets)
            moves[running > best + offsets] = (0, 1)
            history[i] = lo, running - offsets
            history.pop(i - limit, None)
            trace.append((lo, moves))

        result = []
        i, j = n, m
        while i or j:
            if i:
                lo, moves = trace[i - 1]
                a, b = map(int, moves[j - lo])
            else:
                a, b = 0, 1
            if not (a or b):
                raise RuntimeError(f"Unreachable alignment state at ({i}, {j})")
            # Review thresholds operate on unpenalized semantic similarity.
            score = float(src[a].vectors[i-a] @ tgt[b].vectors[j-b]) if a and b else 0.0
            result.append(Alignment(
                tuple(range(i - a, i)), tuple(range(j - b, j)), f"{a}:{b}",
                score, not a or not b or score < self.review_threshold,
            ))
            i -= a
            j -= b
        result.reverse()
        if self.precision:
            from .precision import refine
            if self.model_name != "sentence-transformers/LaBSE":
                raise ValueError("Precision mode requires LaBSE")
            return refine((src_texts, tgt_texts), (src_vecs, tgt_vecs),
                          result, self.review_threshold, embed_texts)
        return result


def join_aligned(texts: Sequence[str], indices: Sequence[int], sep: str = " ") -> str:
    """Concatenate texts at indices once (no duplication)."""
    parts = [texts[i] for i in indices if 0 <= i < len(texts)]
    return sep.join(parts)

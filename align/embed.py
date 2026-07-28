"""LaBSE embedding wrapper (MPS / CUDA / CPU)."""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_MODEL = None
_DEVICE = None


def _pick_device() -> str:
    try:
        import torch

        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def get_model(model_name: str = "sentence-transformers/LaBSE", device: Optional[str] = None):
    """Load and cache the SentenceTransformer model."""
    global _MODEL, _DEVICE
    if _MODEL is not None:
        return _MODEL
    from sentence_transformers import SentenceTransformer

    _DEVICE = device or _pick_device()
    logger.info("Loading %s on %s ...", model_name, _DEVICE)
    _MODEL = SentenceTransformer(model_name, device=_DEVICE)
    return _MODEL


def embed_texts(
    texts: Sequence[str],
    *,
    model_name: str = "sentence-transformers/LaBSE",
    batch_size: int = 64,
    normalize: bool = True,
    device: Optional[str] = None,
) -> np.ndarray:
    """Embed texts → (N, D) float32 matrix. Empty input → (0, D) with D=768."""
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)
    model = get_model(model_name, device=device)
    # Replace empties so the model never sees blank strings.
    safe = [t if (t and t.strip()) else "[EMPTY]" for t in texts]
    vecs = model.encode(
        safe,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return np.asarray(vecs, dtype=np.float32)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity. Assumes L2-normalized rows → just matmul."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    return (a @ b.T).astype(np.float32)

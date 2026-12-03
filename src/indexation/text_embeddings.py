"""Encodeur textuel multilingue basé sur BGE-M3 (BAAI/bge-m3)."""

from __future__ import annotations

import hashlib
import os
from typing import List, Optional, Sequence

import numpy as np

DEFAULT_TEXT_MODEL = "BAAI/bge-m3"
DEFAULT_TEXT_DIM = 1024


def resolve_device(device: Optional[str] = None) -> str:
    import torch

    requested = (device or os.getenv("EMBEDDING_DEVICE", "auto")).lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


class BGEM3Embedder:
    """Wrapper d'inférence pour BAAI/bge-m3 produisant des vecteurs normalisés L2 (1024 dim)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or os.getenv("TEXT_EMBEDDING_MODEL", DEFAULT_TEXT_MODEL)
        self.device = resolve_device(device)
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.dimension = int(self.model.get_sentence_embedding_dimension() or DEFAULT_TEXT_DIM)

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        """Encode un lot de passages ou questions en vecteurs normalisés L2."""
        import torch

        if not texts:
            return []
        with torch.inference_mode():
            vectors = self.model.encode(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vectors.astype(np.float32).tolist()

    def encode_query(self, query: str) -> List[float]:
        return self.encode_texts([query])[0]


class DeterministicHashTextEmbedder:
    """Encodeur déterministe léger (unigrammes + trigrammes) pour tests unitaires sans téléchargement."""

    model_name = "deterministic-hash-bge-mock"

    def __init__(self, dimension: int = DEFAULT_TEXT_DIM) -> None:
        self.dimension = dimension

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        del batch_size
        results: List[List[float]] = []
        for text in texts:
            vec = np.zeros(self.dimension, dtype=np.float32)
            cleaned = (text or "").lower().strip()
            tokens = cleaned.split()
            grams = list(tokens)
            for tok in tokens:
                for i in range(max(1, len(tok) - 2)):
                    grams.append(tok[i : i + 3])
            for g in grams:
                digest = hashlib.sha256(g.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dimension
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[idx] += sign
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
            else:
                vec[0] = 1.0
            results.append(vec.tolist())
        return results

    def encode_query(self, query: str) -> List[float]:
        return self.encode_texts([query])[0]

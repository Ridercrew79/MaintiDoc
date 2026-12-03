"""Orchestrateur d'indexation texte (BGE-M3) et visuelle (CLIP multilingue) vers Qdrant."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from src.indexation.image_embeddings import (
    DeterministicHashCLIPEmbedder,
    MultilingualCLIPEmbedder,
)
from src.indexation.qdrant_client import MaintiDocQdrant
from src.indexation.text_embeddings import (
    BGEM3Embedder,
    DeterministicHashTextEmbedder,
)
from src.ingestion.metadata import ExtractedElement

TEXT_ELEMENT_TYPES = {"texte", "tableau", "ocr"}
VISUAL_ELEMENT_TYPES = {"figure", "photo"}


@dataclass
class IndexingStats:
    """Statistiques et traçabilité d'une exécution d'indexation."""

    text_indexed: int
    visual_indexed: int
    elapsed_seconds: float
    text_model: str
    clip_model: str
    qdrant_mode: str


class MultimodalIndexer:
    """Indexe les éléments extraits dans les deux collections Qdrant."""

    def __init__(
        self,
        qdrant: Optional[MaintiDocQdrant] = None,
        text_embedder=None,
        clip_embedder=None,
        mock_embeddings: bool = False,
    ) -> None:
        self.qdrant = qdrant or MaintiDocQdrant()
        if mock_embeddings:
            self.text_embedder = text_embedder or DeterministicHashTextEmbedder()
            self.clip_embedder = clip_embedder or DeterministicHashCLIPEmbedder()
        else:
            self.text_embedder = text_embedder or BGEM3Embedder()
            self.clip_embedder = clip_embedder or MultilingualCLIPEmbedder()

        self.qdrant.ensure_collections(
            text_dim=self.text_embedder.dimension,
            visual_dim=self.clip_embedder.dimension,
        )

    def index_elements(
        self,
        elements: Sequence[ExtractedElement],
        batch_size: int = 32,
        clean_existing_docs: bool = True,
    ) -> IndexingStats:
        """Indexe tous les éléments dans Qdrant en séparant texte (BGE-M3) et visuel (CLIP)."""
        t0 = time.perf_counter()

        if clean_existing_docs:
            seen_docs = {el.document_id for el in elements}
            for doc_id in seen_docs:
                self.qdrant.delete_document_points(doc_id)

        text_elems: List[ExtractedElement] = [
            el for el in elements if el.type_element in TEXT_ELEMENT_TYPES and el.contenu.strip()
        ]
        visual_elems: List[ExtractedElement] = [
            el for el in elements if el.type_element in VISUAL_ELEMENT_TYPES and el.image_path
        ]

        text_count = 0
        if text_elems:
            for start in range(0, len(text_elems), batch_size):
                batch = text_elems[start : start + batch_size]
                vectors = self.text_embedder.encode_texts([el.contenu for el in batch], batch_size=batch_size)
                ids = [el.identifiant for el in batch]
                payloads = [el.to_payload() for el in batch]
                text_count += self.qdrant.upsert_points(
                    self.qdrant.text_collection,
                    ids=ids,
                    vectors=vectors,
                    payloads=payloads,
                    batch_size=batch_size,
                )

        visual_count = 0
        if visual_elems:
            v_ids: List[str] = []
            v_vecs: List[List[float]] = []
            v_payloads: List[Dict[str, object]] = []
            for el in visual_elems:
                try:
                    vec = self.clip_embedder.encode_image(el.image_path)
                except Exception:
                    continue
                v_ids.append(el.identifiant)
                v_vecs.append(vec)
                v_payloads.append(el.to_payload())

            if v_ids:
                visual_count = self.qdrant.upsert_points(
                    self.qdrant.visual_collection,
                    ids=v_ids,
                    vectors=v_vecs,
                    payloads=v_payloads,
                    batch_size=batch_size,
                )

        elapsed = time.perf_counter() - t0
        clip_desc = getattr(self.clip_embedder, "model_name", "clip")
        if getattr(self.clip_embedder, "pretrained", None):
            clip_desc = f"{clip_desc} ({self.clip_embedder.pretrained})"

        return IndexingStats(
            text_indexed=text_count,
            visual_indexed=visual_count,
            elapsed_seconds=elapsed,
            text_model=getattr(self.text_embedder, "model_name", "bge-m3"),
            clip_model=clip_desc,
            qdrant_mode=self.qdrant.mode,
        )

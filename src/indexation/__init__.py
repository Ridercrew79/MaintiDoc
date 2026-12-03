"""Module d'indexation vectorielle MaintiDoc (BGE-M3 + CLIP multilingue + Qdrant)."""

from src.indexation.image_embeddings import (
    DeterministicHashCLIPEmbedder,
    MultilingualCLIPEmbedder,
    benchmark_clip_models,
)
from src.indexation.indexer import IndexingStats, MultimodalIndexer
from src.indexation.qdrant_client import MaintiDocQdrant, deterministic_point_id
from src.indexation.text_embeddings import BGEM3Embedder, DeterministicHashTextEmbedder

__all__ = [
    "BGEM3Embedder",
    "DeterministicHashCLIPEmbedder",
    "DeterministicHashTextEmbedder",
    "IndexingStats",
    "MaintiDocQdrant",
    "MultilingualCLIPEmbedder",
    "MultimodalIndexer",
    "benchmark_clip_models",
    "deterministic_point_id",
]

"""Recherche vectorielle textuelle (BGE-M3) avec filtrage d'accès préalable dans Qdrant."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.acces.access_control import build_qdrant_access_filter
from src.indexation.qdrant_client import MaintiDocQdrant


def search_text_index(
    query: str,
    user_id: str,
    qdrant: MaintiDocQdrant,
    text_embedder,
    limit: int = 10,
    config_users_path: Optional[Path | str] = None,
    extra_conditions: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """Recherche les passages textuels, tableaux et textes OCR autorisés pour l'utilisateur."""
    if not query or not query.strip():
        return []

    access_filter = build_qdrant_access_filter(
        user_id=user_id,
        config_path=config_users_path,
        extra_conditions=extra_conditions,
    )
    query_vec = text_embedder.encode_query(query.strip())
    return qdrant.search_vectors(
        collection_name=qdrant.text_collection,
        query_vector=query_vec,
        query_filter=access_filter,
        limit=limit,
    )

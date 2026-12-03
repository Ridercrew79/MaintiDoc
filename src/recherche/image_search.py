"""Recherche visuelle (CLIP multilingue : question texte->image et photo->image) avec contrôle d'accès."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.acces.access_control import build_qdrant_access_filter
from src.indexation.qdrant_client import MaintiDocQdrant


def search_images_by_text(
    query: str,
    user_id: str,
    qdrant: MaintiDocQdrant,
    clip_embedder,
    limit: int = 10,
    config_users_path: Optional[Path | str] = None,
    extra_conditions: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """Retrouve des figures/schémas/photos à partir d'une question textuelle (FR/EN/AR)."""
    if not query or not query.strip():
        return []

    access_filter = build_qdrant_access_filter(
        user_id=user_id,
        config_path=config_users_path,
        extra_conditions=extra_conditions,
    )
    query_vec = clip_embedder.encode_query(query.strip())
    return qdrant.search_vectors(
        collection_name=qdrant.visual_collection,
        query_vector=query_vec,
        query_filter=access_filter,
        limit=limit,
    )


def search_images_by_photo(
    photo_path: Path | str,
    user_id: str,
    qdrant: MaintiDocQdrant,
    clip_embedder,
    limit: int = 10,
    config_users_path: Optional[Path | str] = None,
    extra_conditions: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """Retrouve des figures ou photos similaires à partir d'une photo fournie."""
    path = Path(photo_path)
    if not path.is_file():
        raise FileNotFoundError(f"Photo de requête introuvable : {path}")

    access_filter = build_qdrant_access_filter(
        user_id=user_id,
        config_path=config_users_path,
        extra_conditions=extra_conditions,
    )
    query_vec = clip_embedder.encode_image(path)
    return qdrant.search_vectors(
        collection_name=qdrant.visual_collection,
        query_vector=query_vec,
        query_filter=access_filter,
        limit=limit,
    )

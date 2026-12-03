"""Fusion de rangs réciproque (Reciprocal Rank Fusion - RRF) pour recherche multimodale."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Tuple[str, List[Dict[str, Any]], float]],
    k: int = 60,
    top_k: Optional[int] = 5,
) -> List[Dict[str, Any]]:
    """Fusionne plusieurs listes ordonnées via RRF : sum(weight / (k + rank)).

    Chaque élément de `ranked_lists` est un triplet (nom_canal, resultats, poids).
    """
    if k < 1:
        raise ValueError("Le paramètre k de RRF doit être >= 1.")

    scores: Dict[str, float] = {}
    items: Dict[str, Dict[str, Any]] = {}
    channels: Dict[str, List[str]] = {}
    raw_scores: Dict[str, Dict[str, float]] = {}

    for channel_name, results, weight in ranked_lists:
        for rank, item in enumerate(results, start=1):
            ident = str(item.get("identifiant") or f"{item.get('document_id')}:{item.get('page')}:{rank}")
            rrf_contrib = weight / (k + rank)
            scores[ident] = scores.get(ident, 0.0) + rrf_contrib

            if ident not in items:
                items[ident] = dict(item)
                channels[ident] = []
                raw_scores[ident] = {}

            channels[ident].append(channel_name)
            raw_scores[ident][channel_name] = float(item.get("score", 0.0))

    fused: List[Dict[str, Any]] = []
    for ident, total_score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        entry = dict(items[ident])
        entry["score"] = round(total_score, 6)
        entry["canaux"] = channels[ident]
        entry["scores_canaux"] = raw_scores[ident]
        fused.append(entry)

    if top_k is not None:
        return fused[:top_k]
    return fused

"""Tests unitaires pour la recherche multimodale, RRF et métriques Recall@5 / MRR@10."""

from __future__ import annotations

from pathlib import Path

from scripts.evaluer_recherche import compute_metrics, find_first_relevant_rank, parse_expected_elements
from src.indexation.indexer import MultimodalIndexer
from src.indexation.qdrant_client import MaintiDocQdrant
from src.ingestion.metadata import ExtractedElement
from src.recherche.rrf import reciprocal_rank_fusion
from src.recherche.search_service import SearchService


def test_rrf_combines_text_and_visual_ranks():
    txt_list = [
        {"identifiant": "docA:texte:1:0", "score": 0.9, "document_id": "docA", "page": 1},
        {"identifiant": "docB:texte:2:0", "score": 0.7, "document_id": "docB", "page": 2},
    ]
    vis_list = [
        {"identifiant": "docB:texte:2:0", "score": 0.85, "document_id": "docB", "page": 2},
        {"identifiant": "docC:figure:3:1", "score": 0.8, "document_id": "docC", "page": 3},
    ]
    fused = reciprocal_rank_fusion(
        [("texte", txt_list, 1.0), ("visuel", vis_list, 1.0)],
        k=60,
        top_k=3,
    )
    # docB apparaît dans les deux listes (rang 2 + rang 1) -> doit être 1er après fusion RRF
    assert fused[0]["identifiant"] == "docB:texte:2:0"
    assert len(fused) == 3


def test_multimodal_search_with_photo_retrieves_matching_species(tmp_path: Path):
    qdrant = MaintiDocQdrant(in_memory=True)
    indexer = MultimodalIndexer(qdrant=qdrant, mock_embeddings=True)

    pigeon_path = Path("corpus/images/Pigeon_ramier.jpg")
    sanglier_path = Path("corpus/images/Sanglier.jpg")
    if not pigeon_path.is_file() or not sanglier_path.is_file():
        return

    elements = [
        ExtractedElement(
            identifiant="gibier_pigeon_ramier:photo:1:0",
            document_id="gibier_pigeon_ramier",
            titre="Photo espèce Pigeon ramier",
            version="v1.0",
            page=1,
            type_element="photo",
            equipement_id="FAUNE_PIGEON",
            famille="faune_gibier",
            groupes_acces=["faune_gibier", "commun"],
            contenu="Photo espèce Pigeon ramier",
            source_path=str(pigeon_path),
            image_path=str(pigeon_path),
            page_image_path=str(pigeon_path),
        ),
        ExtractedElement(
            identifiant="gibier_sanglier:photo:1:0",
            document_id="gibier_sanglier",
            titre="Photo espèce Sanglier",
            version="v1.0",
            page=1,
            type_element="photo",
            equipement_id="FAUNE_SANGLIER",
            famille="faune_gibier",
            groupes_acces=["faune_gibier", "commun"],
            contenu="Photo espèce Sanglier",
            source_path=str(sanglier_path),
            image_path=str(sanglier_path),
            page_image_path=str(sanglier_path),
        ),
    ]
    indexer.index_elements(elements)

    service = SearchService(qdrant=qdrant, mock_embeddings=True)
    results = service.search(
        question="Identifier cette espèce d'oiseau",
        user_id="agent_anef",
        photo_path=pigeon_path,
        mode="multimodal",
        top_k=2,
    )
    assert len(results) >= 1
    assert results[0]["document_id"] == "gibier_pigeon_ramier"


def test_recall_at_5_and_mrr_at_10_metrics():
    is_refused, targets = parse_expected_elements("gibier_pigeon_ramier p.1 ; anef_note_chasse p.2")
    assert not is_refused
    assert len(targets) == 2

    mock_results = [
        {"document_id": "autre_doc", "page": 1},
        {"document_id": "gibier_pigeon_ramier", "page": 1},
    ]
    rank = find_first_relevant_rank(mock_results, targets, is_refused)
    assert rank == 2

    metrics = compute_metrics([1, 2, None])
    assert metrics["recall_at_5"] == round(2 / 3, 4)
    assert metrics["mrr_at_10"] == round((1.0 + 0.5 + 0.0) / 3, 4)

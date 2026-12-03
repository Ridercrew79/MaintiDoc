"""Tests unitaires pour le module d'ingestion (inventaire, découpage, extraction PyMuPDF)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.chunker import decouper_texte_bge
from src.ingestion.metadata import load_inventory
from src.ingestion.pdf_extractor import extract_document, extract_page_number_from_name


def test_load_inventory_has_required_metadata():
    docs = load_inventory(Path("corpus/inventaire.csv"))
    assert len(docs) >= 30
    doc_ids = {d.document_id for d in docs}
    assert "anef_arrete_2026_2027_fr" in doc_ids
    assert "benelli_m4_tactical" in doc_ids
    assert "gibier_pigeon_ramier" in doc_ids
    for d in docs:
        assert d.document_id
        assert d.version
        assert d.equipement_id
        assert d.famille
        assert len(d.groupes_acces) >= 1


def test_chunker_respects_overlap_and_size():
    sample = " ".join(f"mot{i}" for i in range(500))
    chunks = decouper_texte_bge(sample, taille=300, chevauchement=50)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= 300
    with pytest.raises(ValueError):
        decouper_texte_bge(sample, taille=100, chevauchement=120)


def test_extract_page_number_from_name():
    assert extract_page_number_from_name("page_003_image_42.png") == 3
    assert extract_page_number_from_name("sans_numero.png") == -1


def test_extract_real_pdf_with_pymupdf(tmp_path: Path):
    pytest.importorskip("pymupdf")
    docs = load_inventory(Path("corpus/inventaire.csv"))
    # Sélectionner un petit PDF natif du corpus (ex. Remington HiViz notice)
    target = next(d for d in docs if d.document_id == "remington_hiviz_sight")
    elements = extract_document(
        doc_meta=target,
        corpus_dir=Path("corpus"),
        processed_dir=tmp_path / "processed",
        max_pages=2,
    )
    assert len(elements) >= 1
    assert all(el.document_id == "remington_hiviz_sight" for el in elements)
    assert all(el.page >= 1 for el in elements)
    assert all(el.groupes_acces == ["armurerie_remington"] for el in elements)

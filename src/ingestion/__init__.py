"""Module d'ingestion documentaire MaintiDoc (PyMuPDF, OCR local, découpage, métadonnées)."""

from src.ingestion.chunker import decouper_texte_bge, decouper_texte_clip
from src.ingestion.metadata import (
    ExtractedElement,
    InventoryDocument,
    compute_file_sha256,
    load_elements_jsonl,
    load_inventory,
    make_element_id,
    save_elements_jsonl,
)
from src.ingestion.ocr_benchmark import benchmark_ocr_engines, run_ocr_on_image
from src.ingestion.pdf_extractor import extract_document, extract_page_number_from_name

__all__ = [
    "ExtractedElement",
    "InventoryDocument",
    "benchmark_ocr_engines",
    "compute_file_sha256",
    "decouper_texte_bge",
    "decouper_texte_clip",
    "extract_document",
    "extract_page_number_from_name",
    "load_elements_jsonl",
    "load_inventory",
    "make_element_id",
    "run_ocr_on_image",
    "save_elements_jsonl",
]

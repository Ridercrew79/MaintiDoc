"""Extraction multimodale des PDF (PyMuPDF), images autonomes et documents Word."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from src.ingestion.chunker import decouper_texte_bge
from src.ingestion.metadata import ExtractedElement, InventoryDocument, make_element_id
from src.ingestion.ocr_benchmark import run_ocr_on_image


def extract_page_number_from_name(path: Path | str) -> int:
    """Extrait le numéro de page d'un nom de fichier contenant `page_<N>` (cf. notebook)."""
    match = re.search(r"page_(\d+)", Path(path).stem)
    return int(match.group(1)) if match else -1


def _format_table_markdown(rows: List[List[Optional[str]]]) -> str:
    """Convertit un tableau extrait par PyMuPDF en Markdown lisible."""
    cleaned_rows = [
        [(cell or "").replace("\n", " ").strip() for cell in row]
        for row in rows
        if row and any((c or "").strip() for c in row)
    ]
    if not cleaned_rows:
        return ""
    header = "| " + " | ".join(cleaned_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in cleaned_rows[0]) + " |"
    body = ["| " + " | ".join(r) + " |" for r in cleaned_rows[1:]]
    return "\n".join([header, sep, *body])


def extract_pdf_document(
    doc_meta: InventoryDocument,
    pdf_path: Path,
    processed_dir: Path = Path("data/processed"),
    ocr_engine: str = "paddleocr",
    min_native_chars: int = 30,
    max_pages: Optional[int] = None,
) -> List[ExtractedElement]:
    """Extrait texte, tableaux, OCR (si scanné) et images originales d'un PDF via PyMuPDF."""
    import pymupdf

    pages_dir = processed_dir / "pages" / doc_meta.document_id
    images_dir = processed_dir / "images" / doc_meta.document_id
    ocr_dir = processed_dir / "ocr" / doc_meta.document_id
    chunks_dir = processed_dir / "chunks" / doc_meta.document_id
    for d in (pages_dir, images_dir, ocr_dir, chunks_dir):
        d.mkdir(parents=True, exist_ok=True)

    elements: List[ExtractedElement] = []
    source_str = str(pdf_path)

    with pymupdf.open(pdf_path) as document:
        for page_num, page in enumerate(document, start=1):
            if max_pages is not None and page_num > max_pages:
                break

            # Rendu PNG de la page pour lien traçable (semaine 3 / VLM)
            page_png = pages_dir / f"page_{page_num:03d}.png"
            if not page_png.is_file():
                pix = page.get_pixmap(dpi=150)
                pix.save(str(page_png))

            # 1. Extraction du texte natif (sort=True comme dans le notebook)
            raw_text = page.get_text("text", sort=True) or ""
            is_scanned_doc = doc_meta.format == "pdf_scanne"
            needs_ocr = is_scanned_doc or len(raw_text.strip()) < min_native_chars

            if raw_text.strip():
                for idx, chunk in enumerate(decouper_texte_bge(raw_text)):
                    elements.append(
                        ExtractedElement(
                            identifiant=make_element_id(doc_meta.document_id, "texte", page_num, idx),
                            document_id=doc_meta.document_id,
                            titre=doc_meta.titre,
                            version=doc_meta.version,
                            page=page_num,
                            type_element="texte",
                            equipement_id=doc_meta.equipement_id,
                            famille=doc_meta.famille,
                            groupes_acces=doc_meta.groupes_acces,
                            contenu=chunk,
                            source_path=source_str,
                            page_image_path=str(page_png),
                            langue=doc_meta.langue,
                        )
                    )

            # 2. OCR si document scanné ou page sans texte natif
            if needs_ocr:
                ocr_res = run_ocr_on_image(
                    page_png, lang=doc_meta.langue, preferred_engine=ocr_engine
                )
                if ocr_res.text.strip():
                    (ocr_dir / f"page_{page_num:03d}.txt").write_text(
                        ocr_res.text, encoding="utf-8"
                    )
                    for idx, chunk in enumerate(decouper_texte_bge(ocr_res.text)):
                        elements.append(
                            ExtractedElement(
                                identifiant=make_element_id(
                                    doc_meta.document_id, "ocr", page_num, idx
                                ),
                                document_id=doc_meta.document_id,
                                titre=doc_meta.titre,
                                version=doc_meta.version,
                                page=page_num,
                                type_element="ocr",
                                equipement_id=doc_meta.equipement_id,
                                famille=doc_meta.famille,
                                groupes_acces=doc_meta.groupes_acces,
                                contenu=chunk,
                                source_path=source_str,
                                page_image_path=str(page_png),
                                langue=doc_meta.langue,
                                extra={"ocr_engine": ocr_res.engine, "confidence": ocr_res.confidence},
                            )
                        )

            # 3. Extraction des tableaux via PyMuPDF
            try:
                tables = page.find_tables()
                for t_idx, table in enumerate(tables.tables):
                    md_table = _format_table_markdown(table.extract())
                    if md_table:
                        elements.append(
                            ExtractedElement(
                                identifiant=make_element_id(
                                    doc_meta.document_id, "tableau", page_num, t_idx
                                ),
                                document_id=doc_meta.document_id,
                                titre=doc_meta.titre,
                                version=doc_meta.version,
                                page=page_num,
                                type_element="tableau",
                                equipement_id=doc_meta.equipement_id,
                                famille=doc_meta.famille,
                                groupes_acces=doc_meta.groupes_acces,
                                contenu=md_table,
                                source_path=source_str,
                                page_image_path=str(page_png),
                                langue=doc_meta.langue,
                            )
                        )
            except Exception:
                pass

            # 4. Extraction des images intégrées (déduplication par xref comme dans le notebook)
            images_vues = set()
            for image_info in page.get_images(full=True):
                xref = image_info[0]
                if xref in images_vues:
                    continue
                images_vues.add(xref)

                try:
                    img_dict = document.extract_image(xref)
                    if not img_dict:
                        continue
                    ext = img_dict.get("ext", "png")
                    width = int(img_dict.get("width", 0))
                    height = int(img_dict.get("height", 0))
                    # Ignorer les très petites icônes décoratives (< 48px)
                    if width < 48 or height < 48:
                        continue

                    img_file = images_dir / f"page_{page_num:03d}_image_{xref}.{ext}"
                    img_file.write_bytes(img_dict["image"])

                    elements.append(
                        ExtractedElement(
                            identifiant=make_element_id(
                                doc_meta.document_id, "figure", page_num, xref
                            ),
                            document_id=doc_meta.document_id,
                            titre=doc_meta.titre,
                            version=doc_meta.version,
                            page=page_num,
                            type_element="figure",
                            equipement_id=doc_meta.equipement_id,
                            famille=doc_meta.famille,
                            groupes_acces=doc_meta.groupes_acces,
                            contenu=f"Figure extraite de {doc_meta.titre} (page {page_num})",
                            source_path=source_str,
                            image_path=str(img_file),
                            page_image_path=str(page_png),
                            langue=doc_meta.langue,
                            extra={"width": width, "height": height, "xref": xref},
                        )
                    )
                except Exception:
                    continue

    return elements


def extract_standalone_image(
    doc_meta: InventoryDocument,
    image_path: Path,
) -> List[ExtractedElement]:
    """Indexe une image autonome du corpus (ex: corpus/images/Pigeon_ramier.jpg)."""
    return [
        ExtractedElement(
            identifiant=make_element_id(doc_meta.document_id, "photo", 1, 0),
            document_id=doc_meta.document_id,
            titre=doc_meta.titre,
            version=doc_meta.version,
            page=1,
            type_element="photo",
            equipement_id=doc_meta.equipement_id,
            famille=doc_meta.famille,
            groupes_acces=doc_meta.groupes_acces,
            contenu=doc_meta.titre,
            source_path=str(image_path),
            image_path=str(image_path),
            page_image_path=str(image_path),
            langue=doc_meta.langue,
        )
    ]


def extract_docx_document(
    doc_meta: InventoryDocument,
    docx_path: Path,
) -> List[ExtractedElement]:
    """Extrait le texte d'un fichier .docx (ex: décrets FRMC)."""
    try:
        from docx import Document
    except ImportError:
        return []

    document = Document(str(docx_path))
    full_text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
    elements: List[ExtractedElement] = []
    for idx, chunk in enumerate(decouper_texte_bge(full_text)):
        elements.append(
            ExtractedElement(
                identifiant=make_element_id(doc_meta.document_id, "texte", 1, idx),
                document_id=doc_meta.document_id,
                titre=doc_meta.titre,
                version=doc_meta.version,
                page=1,
                type_element="texte",
                equipement_id=doc_meta.equipement_id,
                famille=doc_meta.famille,
                groupes_acces=doc_meta.groupes_acces,
                contenu=chunk,
                source_path=str(docx_path),
                langue=doc_meta.langue,
            )
        )
    return elements


def extract_document(
    doc_meta: InventoryDocument,
    corpus_dir: Path,
    processed_dir: Path = Path("data/processed"),
    ocr_engine: str = "paddleocr",
    max_pages: Optional[int] = None,
) -> List[ExtractedElement]:
    """Point d'entrée unique d'extraction selon le format déclaré dans inventaire.csv."""
    target = doc_meta.resolve_path(corpus_dir)
    if not target.is_file():
        return []

    fmt = doc_meta.format.lower()
    if fmt in ("pdf_natif", "pdf_scanne") or target.suffix.lower() == ".pdf":
        return extract_pdf_document(
            doc_meta,
            target,
            processed_dir=processed_dir,
            ocr_engine=ocr_engine,
            max_pages=max_pages,
        )
    if fmt == "image" or target.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        return extract_standalone_image(doc_meta, target)
    if fmt == "docx" or target.suffix.lower() == ".docx":
        return extract_docx_document(doc_meta, target)
    return []

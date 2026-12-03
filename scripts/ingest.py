"""Script unique d'ingestion et d'indexation MaintiDoc.

Usage :
    python scripts/ingest.py --corpus corpus/
    python scripts/ingest.py --corpus corpus/ --limit 5 --max-pages 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.database.minio import MinIOStorage
from src.database.postgres import MetadataDatabase
from src.indexation.indexer import MultimodalIndexer
from src.indexation.qdrant_client import MaintiDocQdrant
from src.ingestion.metadata import ExtractedElement, load_inventory, save_elements_jsonl
from src.ingestion.pdf_extractor import extract_document


def run_ingestion(
    corpus_dir: Path,
    inventaire_path: Path,
    processed_dir: Path,
    elements_jsonl_path: Path,
    ocr_engine: str = "paddleocr",
    limit: int | None = None,
    max_pages: int | None = None,
    mock_embeddings: bool = False,
    local_qdrant: bool = False,
    skip_db: bool = False,
) -> None:
    docs = load_inventory(inventaire_path)
    if limit is not None:
        docs = docs[:limit]

    print(f"[Ingestion] {len(docs)} document(s) à traiter depuis {corpus_dir}")
    all_elements: List[ExtractedElement] = []

    minio_storage = None if skip_db else MinIOStorage()

    for idx, doc in enumerate(docs, start=1):
        target = doc.resolve_path(corpus_dir)
        if not target.is_file():
            print(f"  ({idx}/{len(docs)}) [ABSENT] {doc.document_id} -> {target}")
            continue

        elems = extract_document(
            doc_meta=doc,
            corpus_dir=corpus_dir,
            processed_dir=processed_dir,
            ocr_engine=ocr_engine,
            max_pages=max_pages,
        )

        # Téléversement vers MinIO si connecté
        if minio_storage and minio_storage.is_connected:
            try:
                minio_storage.upload_file(
                    target,
                    object_name=f"{doc.document_id}/{target.name}",
                    bucket=minio_storage.bucket_originals,
                )
                for el in elems:
                    if el.image_path and Path(el.image_path).is_file():
                        uri = minio_storage.upload_file(
                            el.image_path,
                            object_name=f"{doc.document_id}/{Path(el.image_path).name}",
                            bucket=minio_storage.bucket_figures,
                        )
                        el.extra["minio_object"] = uri
            except Exception as exc:
                print(f"    [MinIO avertissement] {doc.document_id}: {exc}")

        all_elements.extend(elems)
        print(f"  ({idx}/{len(docs)}) [OK] {doc.document_id} : {len(elems)} éléments extraits")

    saved_count = save_elements_jsonl(all_elements, elements_jsonl_path)
    print(f"[Métadonnées] {saved_count} éléments sauvegardés dans {elements_jsonl_path}")

    if not skip_db:
        db = MetadataDatabase()
        db.upsert_documents(docs)
        db.upsert_elements(all_elements)
        print(f"[Base de métadonnées] Backend='{db.backend}', {len(docs)} docs, {len(all_elements)} éléments.")

    qdrant = MaintiDocQdrant(
        local_path=Path("data/qdrant_local") if local_qdrant else None
    )
    indexer = MultimodalIndexer(qdrant=qdrant, mock_embeddings=mock_embeddings)
    stats = indexer.index_elements(all_elements)
    print(
        f"[Indexation Qdrant ({stats.qdrant_mode})] "
        f"Texte={stats.text_indexed} ({stats.text_model}), "
        f"Visuel={stats.visual_indexed} ({stats.clip_model}), "
        f"Temps={stats.elapsed_seconds:.2f} s"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingestion et indexation complète MaintiDoc (L2)")
    parser.add_argument("--corpus", type=Path, default=Path("corpus"), help="Dossier du corpus")
    parser.add_argument(
        "--inventaire",
        type=Path,
        default=None,
        help="Chemin vers inventaire.csv (défaut: <corpus>/inventaire.csv)",
    )
    parser.add_argument("--processed", type=Path, default=Path("data/processed"), help="Dossier des sorties")
    parser.add_argument(
        "--elements-out",
        type=Path,
        default=Path("data/metadata/elements.jsonl"),
        help="Fichier JSONL de sortie des éléments",
    )
    parser.add_argument("--ocr-engine", choices=["paddleocr", "tesseract"], default="paddleocr")
    parser.add_argument("--limit", type=int, default=None, help="Limiter aux N premiers documents (test rapide)")
    parser.add_argument("--max-pages", type=int, default=None, help="Limiter au N premières pages par PDF")
    parser.add_argument("--mock-embeddings", action="store_true", help="Utiliser des embeddings déterministes hors ligne")
    parser.add_argument("--local-qdrant", action="store_true", help="Forcer Qdrant local sur disque")
    parser.add_argument("--skip-db", action="store_true", help="Ignorer PostgreSQL et MinIO")
    return parser.parse_args()


if __name__ == "__main__":
    load_dotenv()
    args = parse_args()
    inv_path = args.inventaire or (args.corpus / "inventaire.csv")
    run_ingestion(
        corpus_dir=args.corpus,
        inventaire_path=inv_path,
        processed_dir=args.processed,
        elements_jsonl_path=args.elements_out,
        ocr_engine=args.ocr_engine,
        limit=args.limit,
        max_pages=args.max_pages,
        mock_embeddings=args.mock_embeddings,
        local_qdrant=args.local_qdrant,
        skip_db=args.skip_db,
    )

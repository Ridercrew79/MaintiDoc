"""Script de benchmarking des outils non fixés (OCR local et encodeur texte-image CLIP).

Usage :
    python scripts/benchmark_outils.py --out eval/benchmark_outils.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.indexation.image_embeddings import benchmark_clip_models
from src.ingestion.ocr_benchmark import benchmark_ocr_engines


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark OCR local & Encodeur texte-image CLIP")
    parser.add_argument("--out", type=Path, default=Path("eval/benchmark_outils.csv"))
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--skip-clip", action="store_true")
    args = parser.parse_args()

    all_rows: List[Dict[str, str]] = []

    if not args.skip_ocr:
        page_samples: List[Dict[str, str]] = []
        pages_root = Path("data/processed/pages")
        if pages_root.is_dir():
            for doc_id, lang in [
                ("anef_arrete_2026_2027_fr", "fr"),
                ("frmc_animaux_nuisibles_ar", "ar"),
            ]:
                doc_dir = pages_root / doc_id
                if doc_dir.is_dir():
                    for p in sorted(doc_dir.glob("page_*.png"))[:2]:
                        page_samples.append({"image_path": str(p), "lang": lang})

        if page_samples:
            ocr_rows = benchmark_ocr_engines(page_samples)
            for r in ocr_rows:
                all_rows.append(
                    {
                        "Composant": r.composant,
                        "Option": r.option,
                        "Qualité": r.qualite,
                        "Temps": r.temps,
                        "Mémoire": r.memoire,
                        "Licence": r.licence,
                        "Décision": r.decision,
                    }
                )
        else:
            print("[OCR] Aucune page rendue trouvée dans data/processed/pages/. Exécutez d'abord ingest.py.")

    if not args.skip_clip:
        image_pairs = [
            {"image_path": "corpus/images/Pigeon_ramier.jpg", "query_fr": "Un pigeon ramier dans la nature"},
            {"image_path": "corpus/images/Sanglier.jpg", "query_fr": "Un sanglier sauvage"},
            {"image_path": "corpus/images/Bécasse.jpg", "query_fr": "Une bécasse des bois"},
            {"image_path": "corpus/images/Canard colvert.jpg", "query_fr": "Un canard colvert sur l'eau"},
            {"image_path": "corpus/images/Lièvre.jpg", "query_fr": "Un lièvre dans les herbes"},
        ]
        valid_pairs = [p for p in image_pairs if Path(p["image_path"]).is_file()]
        if valid_pairs:
            all_rows.extend(benchmark_clip_models(valid_pairs))

    if all_rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["Composant", "Option", "Qualité", "Temps", "Mémoire", "Licence", "Décision"],
            )
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"[Benchmark] {len(all_rows)} ligne(s) enregistrée(s) dans {args.out}")


if __name__ == "__main__":
    main()

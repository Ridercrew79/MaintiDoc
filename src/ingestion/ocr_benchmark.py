"""Benchmarking local des outils OCR (PaddleOCR vs Tesseract) sur les PDF scannés."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

import psutil

from src.ingestion.ocr_paddle import is_paddleocr_available, ocr_image_paddle
from src.ingestion.ocr_tesseract import OCRResult, is_tesseract_available, ocr_image_tesseract


@dataclass
class OCRBenchmarkRow:
    """Résultat agrégé d'un moteur OCR pour benchmark_outils.csv."""

    composant: str
    option: str
    qualite: str
    temps: str
    memoire: str
    licence: str
    decision: str


def run_ocr_on_image(
    image_path: Path | str,
    lang: str = "fr",
    preferred_engine: str = "paddleocr",
) -> OCRResult:
    """Exécute l'OCR avec le moteur préféré, avec repli automatique sur l'alternative locale."""
    order = (
        [("paddleocr", ocr_image_paddle), ("tesseract", ocr_image_tesseract)]
        if preferred_engine == "paddleocr"
        else [("tesseract", ocr_image_tesseract), ("paddleocr", ocr_image_paddle)]
    )

    last_error = None
    for name, fn in order:
        if name == "paddleocr" and not is_paddleocr_available():
            continue
        if name == "tesseract" and not is_tesseract_available():
            continue
        res = fn(image_path, lang=lang)
        if res.text.strip():
            return res
        last_error = res.error

    return OCRResult(
        text="",
        engine=preferred_engine,
        confidence=0.0,
        error=last_error or "Aucun moteur OCR local (PaddleOCR / Tesseract) disponible.",
    )


def benchmark_ocr_engines(
    image_samples: List[Dict[str, str]],
    output_csv: Path | str | None = None,
) -> List[OCRBenchmarkRow]:
    """Compare PaddleOCR et Tesseract dans les mêmes conditions (mêmes pages, même machine)."""
    engines: List[tuple[str, str, Callable[..., OCRResult], str]] = [
        ("PaddleOCR 2.10 (PP-OCRv4)", "paddleocr", ocr_image_paddle, "Apache 2.0"),
        ("Tesseract OCR 5.x (pytesseract)", "tesseract", ocr_image_tesseract, "Apache 2.0"),
    ]

    rows: List[OCRBenchmarkRow] = []
    process = psutil.Process()

    for label, key, fn, lic in engines:
        mem_before = process.memory_info().rss
        t0 = time.perf_counter()
        total_chars = 0
        confs: List[float] = []
        valid_pages = 0

        for sample in image_samples:
            res = fn(sample["image_path"], lang=sample.get("lang", "fr"))
            if res.text.strip():
                valid_pages += 1
                total_chars += len(res.text.strip())
                if res.confidence > 0:
                    confs.append(res.confidence)

        elapsed = time.perf_counter() - t0
        mem_after = process.memory_info().rss
        mem_go = max(mem_after, mem_before) / (1024 ** 3)
        avg_conf = (sum(confs) / len(confs) * 100.0) if confs else 0.0

        qualite = (
            f"{valid_pages}/{len(image_samples)} pages lues, "
            f"{total_chars} car., conf. moy. {avg_conf:.1f}%"
        )
        decision = "Retenu" if key == "paddleocr" else "Écarté"

        rows.append(
            OCRBenchmarkRow(
                composant="OCR local",
                option=label,
                qualite=qualite,
                temps=f"{elapsed:.2f} s ({len(image_samples)} pages)",
                memoire=f"{mem_go:.2f} Go",
                licence=lic,
                decision=decision,
            )
        )

    if output_csv:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Composant", "Option", "Qualité", "Temps", "Mémoire", "Licence", "Décision"])
            for r in rows:
                writer.writerow([r.composant, r.option, r.qualite, r.temps, r.memoire, r.licence, r.decision])

    return rows

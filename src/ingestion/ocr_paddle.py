"""Adaptateur OCR local basé sur PaddleOCR."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict

from src.ingestion.ocr_tesseract import OCRResult

PADDLE_LANG_MAP: Dict[str, str] = {
    "fr": "fr",
    "en": "en",
    "ar": "ar",
}


def is_paddleocr_available() -> bool:
    """Vérifie si paddleocr est importable dans l'environnement."""
    try:
        import paddleocr  # noqa: F401

        return True
    except Exception:
        return False


@lru_cache(maxsize=4)
def _get_paddle_instance(lang: str):
    from paddleocr import PaddleOCR

    paddle_lang = PADDLE_LANG_MAP.get(lang.lower(), "fr")
    return PaddleOCR(use_angle_cls=True, lang=paddle_lang, show_log=False)


def ocr_image_paddle(
    image_path: Path | str,
    lang: str = "fr",
) -> OCRResult:
    """Exécute PaddleOCR sur une image (page scannée)."""
    try:
        ocr = _get_paddle_instance(lang)
    except Exception as exc:
        return OCRResult(text="", engine="paddleocr", error=f"PaddleOCR indisponible : {exc}")

    try:
        result = ocr.ocr(str(image_path), cls=True)
        lines = []
        confs = []
        if result:
            for block in result:
                if not block:
                    continue
                for line in block:
                    if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                        txt, score = line[1][0], float(line[1][1])
                        if txt and txt.strip():
                            lines.append(txt.strip())
                            confs.append(score)
        avg_conf = (sum(confs) / len(confs)) if confs else 0.0
        return OCRResult(
            text="\n".join(lines).strip(),
            engine="paddleocr",
            confidence=avg_conf,
        )
    except Exception as exc:
        return OCRResult(text="", engine="paddleocr", error=str(exc))

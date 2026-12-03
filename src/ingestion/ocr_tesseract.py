"""Adaptateur OCR local basé sur Tesseract (pytesseract)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image

LANG_MAP = {
    "fr": "fra",
    "en": "eng",
    "ar": "ara",
    "fr+en": "fra+eng",
    "fr+ar": "fra+ara",
}


@dataclass
class OCRResult:
    """Résultat d'OCR sur une image de page."""

    text: str
    engine: str
    confidence: float = 0.0
    error: Optional[str] = None


def is_tesseract_available() -> bool:
    """Vérifie la disponibilité de pytesseract et du binaire tesseract."""
    try:
        import pytesseract

        cmd = os.getenv("TESSERACT_CMD")
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_image_tesseract(
    image_path: Path | str,
    lang: str = "fr",
) -> OCRResult:
    """Exécute Tesseract OCR sur une image (page scannée)."""
    try:
        import pytesseract
    except ImportError as exc:
        return OCRResult(text="", engine="tesseract", error=f"pytesseract absent : {exc}")

    cmd = os.getenv("TESSERACT_CMD")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd

    tess_lang = LANG_MAP.get(lang.lower(), "fra+eng")
    try:
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            data = pytesseract.image_to_data(
                rgb, lang=tess_lang, output_type=pytesseract.Output.DICT
            )
            words = [w for w in data.get("text", []) if w and w.strip()]
            confs = [
                float(c)
                for c in data.get("conf", [])
                if str(c).lstrip("-").isdigit() and int(c) >= 0
            ]
            avg_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0
            full_text = pytesseract.image_to_string(rgb, lang=tess_lang).strip()
            if not full_text and words:
                full_text = " ".join(words)
            return OCRResult(text=full_text, engine="tesseract", confidence=avg_conf)
    except Exception as exc:
        return OCRResult(text="", engine="tesseract", error=str(exc))

"""Chargement et validation des métadonnées depuis inventaire.csv et export elements.jsonl."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.acces.permissions import parse_access_groups

REQUIRED_INVENTORY_COLUMNS = {
    "document_id",
    "chemin",
    "version",
    "format",
    "equipement_id",
    "famille",
    "groupes_acces",
}


@dataclass
class InventoryDocument:
    """Entrée normalisée de corpus/inventaire.csv."""

    document_id: str
    chemin: str
    titre: str
    version: str
    format: str
    langue: str
    equipement_id: str
    famille: str
    groupes_acces: List[str]

    def resolve_path(self, corpus_dir: Path) -> Path:
        return (corpus_dir / self.chemin).resolve()


@dataclass
class ExtractedElement:
    """Élément indexable (passage texte, tableau, OCR, figure ou photo) avec traçabilité."""

    identifiant: str
    document_id: str
    titre: str
    version: str
    page: int
    type_element: str  # "texte" | "tableau" | "ocr" | "figure" | "photo"
    equipement_id: str
    famille: str
    groupes_acces: List[str]
    contenu: str = ""
    source_path: str = ""
    image_path: Optional[str] = None
    page_image_path: Optional[str] = None
    langue: str = "fr"
    extra: Dict[str, object] = field(default_factory=dict)

    def to_payload(self) -> Dict[str, object]:
        """Convertit l'élément en charge utile (payload) Qdrant/PostgreSQL."""
        return {
            "identifiant": self.identifiant,
            "document_id": self.document_id,
            "titre": self.titre,
            "version": self.version,
            "page": self.page,
            "type_element": self.type_element,
            "equipement_id": self.equipement_id,
            "famille": self.famille,
            "groupes_acces": list(self.groupes_acces),
            "contenu": self.contenu,
            "source_path": self.source_path,
            "image_path": self.image_path,
            "page_image_path": self.page_image_path,
            "langue": self.langue,
            "extra": self.extra,
        }


def compute_file_sha256(path: Path, length: int = 24) -> str:
    """Calcule l'empreinte SHA-256 abrégée d'un fichier (inspiré du notebook)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:length]


def make_element_id(document_id: str, type_element: str, page: int, index: int | str) -> str:
    """Construit un identifiant déterministe {document_id}:{type}:{page}:{index}."""
    return f"{document_id}:{type_element}:{page}:{index}"


def load_inventory(inventaire_path: Path | str = Path("corpus/inventaire.csv")) -> List[InventoryDocument]:
    """Charge et valide corpus/inventaire.csv."""
    path = Path(inventaire_path)
    if not path.is_file():
        raise FileNotFoundError(f"Inventaire introuvable : {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Inventaire vide : {path}")
        missing = REQUIRED_INVENTORY_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Colonnes manquantes dans {path} : {sorted(missing)}")

        docs: List[InventoryDocument] = []
        for row in reader:
            doc_id = (row.get("document_id") or "").strip()
            if not doc_id:
                continue
            docs.append(
                InventoryDocument(
                    document_id=doc_id,
                    chemin=(row.get("chemin") or "").strip(),
                    titre=(row.get("titre") or doc_id).strip(),
                    version=(row.get("version") or "v1.0").strip(),
                    format=(row.get("format") or "pdf_natif").strip().lower(),
                    langue=(row.get("langue") or "fr").strip().lower(),
                    equipement_id=(row.get("equipement_id") or "GEN").strip(),
                    famille=(row.get("famille") or "general").strip(),
                    groupes_acces=parse_access_groups(row.get("groupes_acces") or "commun"),
                )
            )
    return docs


def save_elements_jsonl(elements: Iterable[ExtractedElement], output_path: Path | str) -> int:
    """Enregistre tous les éléments extraits dans data/metadata/elements.jsonl."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for elem in elements:
            fh.write(json.dumps(asdict(elem), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_elements_jsonl(input_path: Path | str) -> List[ExtractedElement]:
    """Recharge les éléments extraits depuis elements.jsonl."""
    path = Path(input_path)
    if not path.is_file():
        return []
    elements: List[ExtractedElement] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            elements.append(ExtractedElement(**data))
    return elements

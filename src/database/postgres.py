"""Client PostgreSQL (SQLAlchemy) pour les métadonnées des documents et éléments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from sqlalchemy import Column, Integer, String, Text, create_engine, select
from sqlalchemy.orm import declarative_base, sessionmaker

from src.acces.permissions import parse_access_groups
from src.ingestion.metadata import ExtractedElement, InventoryDocument

Base = declarative_base()


class DocumentRecord(Base):
    __tablename__ = "documents"

    document_id = Column(String(128), primary_key=True)
    titre = Column(String(512), nullable=False)
    version = Column(String(64), nullable=False)
    format = Column(String(32), nullable=False)
    langue = Column(String(16), nullable=False)
    equipement_id = Column(String(128), nullable=False)
    famille = Column(String(128), nullable=False)
    groupes_acces = Column(Text, nullable=False)
    chemin = Column(Text, nullable=False)


class ElementRecord(Base):
    __tablename__ = "elements"

    identifiant = Column(String(256), primary_key=True)
    document_id = Column(String(128), index=True, nullable=False)
    titre = Column(String(512), nullable=False)
    version = Column(String(64), nullable=False)
    page = Column(Integer, nullable=False)
    type_element = Column(String(32), index=True, nullable=False)
    equipement_id = Column(String(128), nullable=False)
    famille = Column(String(128), nullable=False)
    groupes_acces = Column(Text, nullable=False)
    contenu = Column(Text, nullable=True)
    source_path = Column(Text, nullable=True)
    image_path = Column(Text, nullable=True)
    page_image_path = Column(Text, nullable=True)
    minio_object = Column(Text, nullable=True)


class MetadataDatabase:
    """Gestionnaire PostgreSQL avec repli SQLite local pour exécution hors Docker."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        url = database_url or os.getenv("DATABASE_URL", "")
        self.backend = "sqlite"
        if url.startswith("postgresql"):
            try:
                engine = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 3})
                with engine.connect():
                    pass
                self.engine = engine
                self.backend = "postgresql"
            except Exception:
                self.engine = self._create_sqlite_engine()
        else:
            self.engine = self._create_sqlite_engine()

        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    @staticmethod
    def _create_sqlite_engine():
        db_path = Path("data/metadata/maintidoc.sqlite3")
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(f"sqlite:///{db_path.as_posix()}")

    def upsert_documents(self, docs: Iterable[InventoryDocument]) -> int:
        count = 0
        with self.Session() as session:
            for doc in docs:
                session.merge(
                    DocumentRecord(
                        document_id=doc.document_id,
                        titre=doc.titre,
                        version=doc.version,
                        format=doc.format,
                        langue=doc.langue,
                        equipement_id=doc.equipement_id,
                        famille=doc.famille,
                        groupes_acces=json.dumps(doc.groupes_acces, ensure_ascii=False),
                        chemin=doc.chemin,
                    )
                )
                count += 1
            session.commit()
        return count

    def upsert_elements(self, elements: Iterable[ExtractedElement]) -> int:
        count = 0
        with self.Session() as session:
            for elem in elements:
                session.merge(
                    ElementRecord(
                        identifiant=elem.identifiant,
                        document_id=elem.document_id,
                        titre=elem.titre,
                        version=elem.version,
                        page=elem.page,
                        type_element=elem.type_element,
                        equipement_id=elem.equipement_id,
                        famille=elem.famille,
                        groupes_acces=json.dumps(elem.groupes_acces, ensure_ascii=False),
                        contenu=elem.contenu,
                        source_path=elem.source_path,
                        image_path=elem.image_path,
                        page_image_path=elem.page_image_path,
                        minio_object=str(elem.extra.get("minio_object", "")) if elem.extra else None,
                    )
                )
                count += 1
            session.commit()
        return count

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self.Session() as session:
            row = session.execute(
                select(DocumentRecord).where(DocumentRecord.document_id == document_id)
            ).scalar_one_or_none()
            if not row:
                return None
            return {
                "document_id": row.document_id,
                "titre": row.titre,
                "version": row.version,
                "format": row.format,
                "langue": row.langue,
                "equipement_id": row.equipement_id,
                "famille": row.famille,
                "groupes_acces": parse_access_groups(json.loads(row.groupes_acces)),
                "chemin": row.chemin,
            }

    def get_element(self, identifiant: str) -> Optional[Dict[str, Any]]:
        with self.Session() as session:
            row = session.execute(
                select(ElementRecord).where(ElementRecord.identifiant == identifiant)
            ).scalar_one_or_none()
            if not row:
                return None
            return {
                "identifiant": row.identifiant,
                "document_id": row.document_id,
                "titre": row.titre,
                "version": row.version,
                "page": row.page,
                "type_element": row.type_element,
                "equipement_id": row.equipement_id,
                "famille": row.famille,
                "groupes_acces": parse_access_groups(json.loads(row.groupes_acces)),
                "contenu": row.contenu,
                "source_path": row.source_path,
                "image_path": row.image_path,
                "page_image_path": row.page_image_path,
                "minio_object": row.minio_object,
            }

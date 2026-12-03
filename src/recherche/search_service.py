"""Service unifié de recherche multimodale et vérification d'accès aux pages/images."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.acces.access_control import authorize_document_access
from src.acces.permissions import get_user_groups
from src.indexation.image_embeddings import (
    DeterministicHashCLIPEmbedder,
    MultilingualCLIPEmbedder,
)
from src.indexation.qdrant_client import MaintiDocQdrant
from src.indexation.text_embeddings import (
    BGEM3Embedder,
    DeterministicHashTextEmbedder,
)
from src.ingestion.metadata import InventoryDocument, load_inventory
from src.recherche.image_search import search_images_by_photo, search_images_by_text
from src.recherche.rrf import reciprocal_rank_fusion
from src.recherche.text_search import search_text_index


class SearchService:
    """Service principal de recherche multimodale avec contrôle d'accès pré-recherche."""

    def __init__(
        self,
        qdrant: Optional[MaintiDocQdrant] = None,
        text_embedder=None,
        clip_embedder=None,
        config_users_path: Optional[Path | str] = None,
        inventaire_path: Path | str = Path("corpus/inventaire.csv"),
        processed_dir: Path | str = Path("data/processed"),
        mock_embeddings: bool = False,
    ) -> None:
        self.qdrant = qdrant or MaintiDocQdrant()
        self.config_users_path = config_users_path
        self.inventaire_path = Path(inventaire_path)
        self.processed_dir = Path(processed_dir)

        if mock_embeddings:
            self.text_embedder = text_embedder or DeterministicHashTextEmbedder()
            self.clip_embedder = clip_embedder or DeterministicHashCLIPEmbedder()
        else:
            self.text_embedder = text_embedder or BGEM3Embedder()
            self.clip_embedder = clip_embedder or MultilingualCLIPEmbedder()

        self._inventory_by_id: Optional[Dict[str, InventoryDocument]] = None

    def _get_inventory_map(self) -> Dict[str, InventoryDocument]:
        if self._inventory_by_id is None:
            if self.inventaire_path.is_file():
                self._inventory_by_id = {
                    d.document_id: d for d in load_inventory(self.inventaire_path)
                }
            else:
                self._inventory_by_id = {}
        return self._inventory_by_id

    @staticmethod
    def _format_result(item: Dict[str, Any], rank: int) -> Dict[str, Any]:
        contenu = str(item.get("contenu") or "")
        extrait = contenu[:400] + ("..." if len(contenu) > 400 else "")
        return {
            "rang": rank,
            "identifiant": item.get("identifiant", ""),
            "document_id": item.get("document_id", ""),
            "titre": item.get("titre", ""),
            "version": item.get("version", ""),
            "page": int(item.get("page", -1)),
            "type_element": item.get("type_element", "texte"),
            "equipement_id": item.get("equipement_id", ""),
            "famille": item.get("famille", ""),
            "groupes_acces": item.get("groupes_acces", []),
            "extrait": extrait,
            "image_path": item.get("image_path"),
            "page_image_path": item.get("page_image_path"),
            "score": float(item.get("score", 0.0)),
            "canaux": item.get("canaux", []),
        }

    def search(
        self,
        question: Optional[str],
        user_id: str,
        photo_path: Optional[Path | str] = None,
        mode: str = "multimodal",
        top_k: int = 5,
        candidate_limit: int = 15,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        """Exécute la recherche multimodale ou texte seul en respectant le contrôle d'accès.

        1. Valide l'utilisateur et ses groupes AVANT toute recherche.
        2. Recherche textuelle (BGE-M3) et visuelle (CLIP FR->image + photo->image) sur Qdrant filtré.
        3. Fusionne les listes via RRF et renvoie les `top_k` (défaut 5) meilleurs résultats.
        """
        question_clean = (question or "").strip()
        if not question_clean and photo_path is None:
            raise ValueError("Fournissez une question textuelle, une photo, ou les deux.")
        if top_k < 1:
            raise ValueError("top_k doit être supérieur ou égal à 1.")
        if mode not in ("multimodal", "text_only"):
            raise ValueError("mode doit être 'multimodal' ou 'text_only'.")

        # Vérifie l'utilisateur et lève UnknownUserError s'il n'existe pas
        user_groups = get_user_groups(user_id, config_path=self.config_users_path)

        ranked_lists = []
        if question_clean:
            txt_hits = search_text_index(
                query=question_clean,
                user_id=user_id,
                qdrant=self.qdrant,
                text_embedder=self.text_embedder,
                limit=max(candidate_limit, top_k),
                config_users_path=self.config_users_path,
            )
            ranked_lists.append(("texte_bge_m3", txt_hits, 1.0))

            if mode == "multimodal":
                vis_txt_hits = search_images_by_text(
                    query=question_clean,
                    user_id=user_id,
                    qdrant=self.qdrant,
                    clip_embedder=self.clip_embedder,
                    limit=max(candidate_limit, top_k),
                    config_users_path=self.config_users_path,
                )
                ranked_lists.append(("visuel_clip_texte", vis_txt_hits, 0.85))

        if photo_path is not None and mode == "multimodal":
            vis_photo_hits = search_images_by_photo(
                photo_path=photo_path,
                user_id=user_id,
                qdrant=self.qdrant,
                clip_embedder=self.clip_embedder,
                limit=max(candidate_limit, top_k),
                config_users_path=self.config_users_path,
            )
            # Pondération forte quand une photo est fournie pour retrouver les figures/espèces similaires
            ranked_lists.append(("visuel_clip_photo", vis_photo_hits, 1.2))

        if mode == "text_only":
            raw_text = ranked_lists[0][1] if ranked_lists else []
            final_items = raw_text[:top_k]
        else:
            final_items = reciprocal_rank_fusion(ranked_lists, k=rrf_k, top_k=top_k)

        # Double vérification de défense en profondeur
        user_group_set = set(user_groups)
        verified = [
            self._format_result(item, idx)
            for idx, item in enumerate(final_items, start=1)
            if set(item.get("groupes_acces", [])) & user_group_set
        ]
        return verified

    def authorize_and_get_page_path(
        self,
        document_id: str,
        page: int,
        user_id: str,
    ) -> Path:
        """Vérifie le droit d'accès avant de retourner le chemin PNG d'une page."""
        inv = self._get_inventory_map()
        if document_id not in inv:
            raise FileNotFoundError(f"Document inconnu : {document_id}")

        doc = inv[document_id]
        authorize_document_access(
            user_id=user_id,
            doc_groups=doc.groupes_acces,
            document_id=document_id,
            config_path=self.config_users_path,
        )

        page_png = self.processed_dir / "pages" / document_id / f"page_{page:03d}.png"
        if page_png.is_file():
            return page_png
        if doc.format == "image":
            img = Path("corpus") / doc.chemin
            if img.is_file():
                return img
        raise FileNotFoundError(f"Page {page} introuvable pour '{document_id}'.")

    def authorize_and_get_element_image(
        self,
        identifiant: str,
        user_id: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Vérifie le droit d'accès avant d'ouvrir l'image d'un élément extrait."""
        meta = payload if payload is not None else self.qdrant.find_element_payload(identifiant)
        if meta is None:
            doc_id = identifiant.split(":", 1)[0]
            inv = self._get_inventory_map()
            if doc_id in inv:
                authorize_document_access(
                    user_id=user_id,
                    doc_groups=inv[doc_id].groupes_acces,
                    document_id=doc_id,
                    config_path=self.config_users_path,
                )
            raise FileNotFoundError(f"Élément introuvable : {identifiant}")

        authorize_document_access(
            user_id=user_id,
            doc_groups=meta.get("groupes_acces", []),
            document_id=str(meta.get("document_id", "")),
            config_path=self.config_users_path,
        )

        target = meta.get("image_path") or meta.get("page_image_path")
        if not target or not Path(str(target)).is_file():
            raise FileNotFoundError(f"Fichier image introuvable pour '{identifiant}'.")
        return Path(str(target))

"""Routes FastAPI pour la recherche multimodale et l'accès protégé aux pages/images."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.acces.access_control import AccessDeniedError
from src.acces.permissions import UnknownUserError
from src.recherche.search_service import SearchService

router = APIRouter()

_search_service: Optional[SearchService] = None


def get_search_service() -> SearchService:
    global _search_service
    if _search_service is None:
        _search_service = SearchService()
    return _search_service


def set_search_service(service: SearchService) -> None:
    """Permet d'injecter un service configuré (tests unitaires ou mode mock)."""
    global _search_service
    _search_service = service


class SearchResultItem(BaseModel):
    rang: int
    identifiant: str
    document_id: str
    titre: str
    version: str
    page: int
    type_element: str
    equipement_id: str
    famille: str
    extrait: str
    image_path: Optional[str] = None
    page_image_path: Optional[str] = None
    score: float
    canaux: List[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    utilisateur: str
    mode: str
    total: int
    resultats: List[SearchResultItem]


@router.get("/health")
def healthcheck() -> Dict[str, str]:
    return {"status": "ok", "service": "maintidoc-rag-api"}


@router.post("/search", response_model=SearchResponse)
async def search_endpoint(
    request: Request,
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
) -> SearchResponse:
    """Point d'entrée POST /search (JSON ou multipart/form-data avec photo)."""
    content_type = (request.headers.get("content-type") or "").lower()
    temp_photo: Optional[Path] = None

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            question = str(form.get("question") or "")
            utilisateur = str(form.get("utilisateur") or x_user_id or "")
            mode = str(form.get("mode") or "multimodal")
            top_k = int(form.get("top_k") or 5)
            photo_upload = form.get("photo")
            if photo_upload is not None and hasattr(photo_upload, "read"):
                raw_bytes = await photo_upload.read()
                if raw_bytes:
                    suffix = Path(getattr(photo_upload, "filename", "photo.jpg") or "photo.jpg").suffix or ".jpg"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(raw_bytes)
                        temp_photo = Path(tmp.name)
            photo_path: Optional[Path | str] = temp_photo
        else:
            body = await request.json()
            question = str(body.get("question") or "")
            utilisateur = str(body.get("utilisateur") or x_user_id or "")
            mode = str(body.get("mode") or "multimodal")
            top_k = int(body.get("top_k") or 5)
            photo_path = body.get("photo_path")

        service = get_search_service()
        results = service.search(
            question=question,
            user_id=utilisateur,
            photo_path=photo_path,
            mode=mode,
            top_k=top_k,
        )
        return SearchResponse(
            utilisateur=utilisateur,
            mode=mode,
            total=len(results),
            resultats=[SearchResultItem(**r) for r in results],
        )
    except (UnknownUserError, AccessDeniedError) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        if temp_photo is not None and temp_photo.is_file():
            try:
                temp_photo.unlink()
            except OSError:
                pass


@router.get("/documents/{document_id}/pages/{page}")
def get_document_page(
    document_id: str,
    page: int,
    utilisateur: Optional[str] = Query(default=None),
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
) -> FileResponse:
    """Retourne l'image d'une page si et seulement si l'utilisateur a accès au document."""
    uid = utilisateur or x_user_id or ""
    service = get_search_service()
    try:
        path = service.authorize_and_get_page_path(document_id=document_id, page=page, user_id=uid)
        return FileResponse(path)
    except (UnknownUserError, AccessDeniedError) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/elements/{identifiant:path}/image")
def get_element_image(
    identifiant: str,
    utilisateur: Optional[str] = Query(default=None),
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
) -> FileResponse:
    """Retourne l'image originale d'une figure si l'utilisateur a accès au document parent."""
    uid = utilisateur or x_user_id or ""
    service = get_search_service()
    try:
        path = service.authorize_and_get_element_image(identifiant=identifiant, user_id=uid)
        return FileResponse(path)
    except (UnknownUserError, AccessDeniedError) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

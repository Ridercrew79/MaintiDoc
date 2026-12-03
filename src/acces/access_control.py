"""Contrôle d'accès pré-recherche (filtres Qdrant) et protection des fichiers/pages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

try:
    from qdrant_client.models import FieldCondition, Filter, MatchAny
except ImportError:  # Permet les tests hors ligne sans qdrant-client installé
    @dataclass
    class MatchAny:  # type: ignore[no-redef]
        any: List[str]

    @dataclass
    class FieldCondition:  # type: ignore[no-redef]
        key: str
        match: Any

    @dataclass
    class Filter:  # type: ignore[no-redef]
        must: List[FieldCondition]

from src.acces.permissions import (
    UserProfile,
    get_user_groups,
    get_user_profile,
    parse_access_groups,
)


class AccessDeniedError(PermissionError):
    """Levée lorsqu'un utilisateur tente d'accéder à un document/page/image non autorisé."""


def build_qdrant_access_filter(
    user_id: str,
    config_path: Optional[Path | str] = None,
    extra_conditions: Optional[Sequence[FieldCondition]] = None,
) -> Filter:
    """Construit le filtre Qdrant appliqué AVANT la recherche vectorielle.

    Un point est éligible uniquement si son champ payload `groupes_acces`
    contient au moins un groupe de l'utilisateur.
    """
    user_groups = get_user_groups(user_id, config_path=config_path)
    if not user_groups:
        # Aucun groupe autorisé => filtre impossible à satisfaire
        user_groups = ["__aucun_groupe_autorise__"]

    must_conditions: List[FieldCondition] = [
        FieldCondition(
            key="groupes_acces",
            match=MatchAny(any=user_groups),
        )
    ]
    if extra_conditions:
        must_conditions.extend(extra_conditions)

    return Filter(must=must_conditions)


def has_document_access(
    user_groups: Iterable[str],
    doc_groups: str | Sequence[str],
) -> bool:
    """Vérifie s'il existe une intersection non vide entre groupes utilisateur et document."""
    u_set = {g.strip() for g in user_groups if g and g.strip()}
    d_set = set(parse_access_groups(doc_groups))
    return bool(u_set & d_set)


def authorize_document_access(
    user_id: str,
    doc_groups: str | Sequence[str],
    document_id: str = "",
    config_path: Optional[Path | str] = None,
) -> UserProfile:
    """Vérifie l'accès d'un utilisateur à un document, page ou image ; lève AccessDeniedError sinon."""
    profile = get_user_profile(user_id, config_path=config_path)
    if not has_document_access(profile.groupes, doc_groups):
        raise AccessDeniedError(
            f"Accès refusé pour '{user_id}' au document '{document_id or 'inconnu'}' "
            f"(groupes requis : {parse_access_groups(doc_groups)})."
        )
    return profile


def filter_records_by_access(
    user_id: str,
    records: Iterable[Dict[str, Any]],
    config_path: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """Filtre une séquence de métadonnées d'éléments selon les droits de l'utilisateur."""
    user_groups = get_user_groups(user_id, config_path=config_path)
    return [
        rec
        for rec in records
        if has_document_access(user_groups, rec.get("groupes_acces", []))
    ]

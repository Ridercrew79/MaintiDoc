"""Gestion des utilisateurs, rôles et groupes d'accès depuis config/utilisateurs.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml

DEFAULT_USERS_CONFIG = Path("config/utilisateurs.yaml")


@dataclass(frozen=True)
class UserProfile:
    """Profil d'un utilisateur fictif MaintiDoc."""

    user_id: str
    nom_complet: str
    role: str
    groupes: List[str]


class UnknownUserError(PermissionError):
    """Levée lorsqu'un utilisateur n'existe pas dans la configuration."""


def load_users_config(config_path: Optional[Path | str] = None) -> Dict[str, UserProfile]:
    """Charge la table des utilisateurs et de leurs groupes depuis YAML."""
    path = Path(
        config_path
        or os.getenv("CONFIG_USERS_PATH", str(DEFAULT_USERS_CONFIG))
    )
    if not path.is_file():
        raise FileNotFoundError(f"Fichier utilisateurs introuvable : {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    users_raw = raw.get("utilisateurs", {})
    profiles: Dict[str, UserProfile] = {}
    for uid, info in users_raw.items():
        groupes = [str(g).strip() for g in info.get("groupes", []) if str(g).strip()]
        profiles[str(uid)] = UserProfile(
            user_id=str(uid),
            nom_complet=str(info.get("nom_complet", uid)),
            role=str(info.get("role", "lecteur")),
            groupes=groupes,
        )
    return profiles


def get_user_profile(
    user_id: str,
    config_path: Optional[Path | str] = None,
) -> UserProfile:
    """Retourne le profil d'un utilisateur ou lève UnknownUserError."""
    if not user_id or not isinstance(user_id, str):
        raise UnknownUserError("Identifiant utilisateur manquant ou invalide.")
    profiles = load_users_config(config_path)
    if user_id not in profiles:
        raise UnknownUserError(f"Utilisateur inconnu : '{user_id}'. Accès refusé.")
    return profiles[user_id]


def get_user_groups(
    user_id: str,
    config_path: Optional[Path | str] = None,
) -> List[str]:
    """Retourne la liste des groupes autorisés pour un utilisateur donné."""
    return list(get_user_profile(user_id, config_path=config_path).groupes)


def parse_access_groups(raw_groups: str | Sequence[str]) -> List[str]:
    """Normalise une chaîne (séparée par ';' ou ',') ou séquence de groupes."""
    if isinstance(raw_groups, str):
        normalized = raw_groups.replace(",", ";")
        return [g.strip() for g in normalized.split(";") if g.strip()]
    return [str(g).strip() for g in raw_groups if str(g).strip()]

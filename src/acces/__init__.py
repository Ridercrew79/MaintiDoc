"""Module de contrôle d'accès MaintiDoc."""

from src.acces.access_control import (
    AccessDeniedError,
    authorize_document_access,
    build_qdrant_access_filter,
    filter_records_by_access,
    has_document_access,
)
from src.acces.permissions import (
    UnknownUserError,
    UserProfile,
    get_user_groups,
    get_user_profile,
    load_users_config,
    parse_access_groups,
)

__all__ = [
    "AccessDeniedError",
    "UnknownUserError",
    "UserProfile",
    "authorize_document_access",
    "build_qdrant_access_filter",
    "filter_records_by_access",
    "get_user_groups",
    "get_user_profile",
    "has_document_access",
    "load_users_config",
    "parse_access_groups",
]

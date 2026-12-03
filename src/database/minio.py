"""Client MinIO pour le stockage des documents originaux, pages et figures extraites."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


class MinIOStorage:
    """Client MinIO avec repli transparent sur le stockage disque local si MinIO est arrêté."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        secure: Optional[bool] = None,
    ) -> None:
        self.endpoint = endpoint or os.getenv("MINIO_ENDPOINT", "localhost:9000")
        self.access_key = access_key or os.getenv("MINIO_ACCESS_KEY", "maintidoc_minio")
        self.secret_key = secret_key or os.getenv("MINIO_SECRET_KEY", "changeme_minio_secret")
        self.secure = (
            secure
            if secure is not None
            else os.getenv("MINIO_SECURE", "false").lower() == "true"
        )
        self.bucket_originals = os.getenv("MINIO_BUCKET_ORIGINALS", "maintidoc-originals")
        self.bucket_figures = os.getenv("MINIO_BUCKET_FIGURES", "maintidoc-figures")
        self.client = self._connect()

    def _connect(self):
        try:
            from minio import Minio

            client = Minio(
                self.endpoint,
                access_key=self.access_key,
                secret_key=self.secret_key,
                secure=self.secure,
            )
            for bucket in (self.bucket_originals, self.bucket_figures):
                if not client.bucket_exists(bucket):
                    client.make_bucket(bucket)
            return client
        except Exception:
            return None

    @property
    def is_connected(self) -> bool:
        return self.client is not None

    def upload_file(
        self,
        local_path: Path | str,
        object_name: str,
        bucket: Optional[str] = None,
    ) -> str:
        """Téléverse un fichier vers MinIO ou retourne le chemin local en repli."""
        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"Fichier à téléverser introuvable : {path}")

        target_bucket = bucket or self.bucket_figures
        if self.client is None:
            return str(path)

        self.client.fput_object(target_bucket, object_name, str(path))
        return f"minio://{target_bucket}/{object_name}"

    def download_bytes(self, object_name: str, bucket: Optional[str] = None) -> bytes:
        """Récupère les octets d'un objet MinIO."""
        if self.client is None:
            raise ConnectionError("MinIO n'est pas connecté.")
        target_bucket = bucket or self.bucket_figures
        response = self.client.get_object(target_bucket, object_name)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

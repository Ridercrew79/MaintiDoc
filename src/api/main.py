"""Point d'entrée de l'API FastAPI MaintiDoc (Livrable 2)."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI

from src.api.routes import router

load_dotenv()

app = FastAPI(
    title="MaintiDoc — API RAG Multimodal (Livrable 2)",
    description=(
        "Ingestion PyMuPDF + OCR, indexation BGE-M3 & CLIP multilingue dans Qdrant, "
        "recherche multimodale RRF et contrôle d'accès par groupes."
    ),
    version="0.2.0",
)

app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=False,
    )

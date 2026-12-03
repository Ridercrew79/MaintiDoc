"""Tests automatiques de contrôle d'accès MaintiDoc (Livrable 2 — section 2.4).

Vérifie qu'un utilisateur :
1. ne voit jamais un document d'un autre groupe lors d'une recherche (même ciblée) ;
2. voit ses requêtes filtrées AVANT la recherche vectorielle dans Qdrant ;
3. se voit refuser l'ouverture directe d'une page ou d'une image non autorisée ;
4. est rejeté s'il n'est pas déclaré dans config/utilisateurs.yaml.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.acces.access_control import AccessDeniedError, build_qdrant_access_filter
from src.acces.permissions import UnknownUserError
from src.indexation.indexer import MultimodalIndexer
from src.indexation.qdrant_client import MaintiDocQdrant
from src.ingestion.metadata import ExtractedElement
from src.recherche.search_service import SearchService


@pytest.fixture()
def isolated_search_service(tmp_path: Path) -> SearchService:
    """Construit un index Qdrant en mémoire avec des éléments multi-groupes."""
    img_benelli = tmp_path / "benelli_fig.png"
    img_remington = tmp_path / "remington_fig.png"
    img_anef = tmp_path / "anef_page.png"

    from PIL import Image

    for p, color in [
        (img_benelli, (200, 30, 30)),
        (img_remington, (30, 200, 30)),
        (img_anef, (30, 30, 200)),
    ]:
        Image.new("RGB", (64, 64), color=color).save(p)

    # Crée aussi une fausse page rendue pour tester l'ouverture directe
    processed_dir = tmp_path / "processed"
    rem_page_dir = processed_dir / "pages" / "remington_870_manual"
    rem_page_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 100), color=(120, 120, 120)).save(rem_page_dir / "page_001.png")

    elements = [
        ExtractedElement(
            identifiant="benelli_m4_tactical:texte:4:0",
            document_id="benelli_m4_tactical",
            titre="Manuel Benelli M4 Tactical",
            version="v1.0",
            page=4,
            type_element="texte",
            equipement_id="FUSIL_BENELLI_M4",
            famille="fusil_benelli",
            groupes_acces=["armurerie_benelli"],
            contenu="Système ARGO à double piston gaz du fusil Benelli M4 Tactical démontage canon.",
            source_path="corpus/documents/BENELLI/M4 Tactical Shotgun Product Manual.pdf",
        ),
        ExtractedElement(
            identifiant="benelli_m4_tactical:figure:4:10",
            document_id="benelli_m4_tactical",
            titre="Manuel Benelli M4 Tactical",
            version="v1.0",
            page=4,
            type_element="figure",
            equipement_id="FUSIL_BENELLI_M4",
            famille="fusil_benelli",
            groupes_acces=["armurerie_benelli"],
            contenu="Schéma éclaté Benelli M4 ARGO",
            source_path="corpus/documents/BENELLI/M4 Tactical Shotgun Product Manual.pdf",
            image_path=str(img_benelli),
            page_image_path=str(img_benelli),
        ),
        ExtractedElement(
            identifiant="remington_870_manual:texte:7:0",
            document_id="remington_870_manual",
            titre="Manuel Remington Model 870",
            version="REV-0926",
            page=7,
            type_element="texte",
            equipement_id="FUSIL_REM_870",
            famille="fusil_remington",
            groupes_acces=["armurerie_remington"],
            contenu="Remington 870 disassembly trigger mechanism and magazine tube maintenance.",
            source_path="corpus/documents/Remington/870-Manual-RD7058-REV-0926.pdf",
            page_image_path=str(rem_page_dir / "page_001.png"),
        ),
        ExtractedElement(
            identifiant="remington_870_manual:figure:7:12",
            document_id="remington_870_manual",
            titre="Manuel Remington Model 870",
            version="REV-0926",
            page=7,
            type_element="figure",
            equipement_id="FUSIL_REM_870",
            famille="fusil_remington",
            groupes_acces=["armurerie_remington"],
            contenu="Schéma mécanisme de détente Remington 870",
            source_path="corpus/documents/Remington/870-Manual-RD7058-REV-0926.pdf",
            image_path=str(img_remington),
            page_image_path=str(rem_page_dir / "page_001.png"),
        ),
        ExtractedElement(
            identifiant="beretta_semiauto_2026:texte:10:0",
            document_id="beretta_semiauto_2026",
            titre="Manuel Beretta Semi-Auto Fév 2026 (FR)",
            version="2026-02",
            page=10,
            type_element="texte",
            equipement_id="FUSIL_BERETTA_SA",
            famille="fusil_beretta",
            groupes_acces=["armurerie_beretta"],
            contenu="Réglage du choke et nettoyage du verrou Beretta Semi-Auto 2026.",
            source_path="corpus/documents/Beretta/FR_SEMIAUTO_FEB_2026_A4_cleaned.pdf",
        ),
        ExtractedElement(
            identifiant="anef_arrete_2026_2027_fr:ocr:2:0",
            document_id="anef_arrete_2026_2027_fr",
            titre="Arrêté annuel de la chasse 2026-2027 (FR)",
            version="2026-2027",
            page=2,
            type_element="ocr",
            equipement_id="REG_ANEF_2026",
            famille="reglementation",
            groupes_acces=["reglementation_chasse", "commun"],
            contenu="Dates d'ouverture et de clôture de la chasse au sanglier et au pigeon ramier.",
            source_path="corpus/documents/Agence Nationale des Eaux et Forêts (ANEF)/Arrete-2026-2027-FR.pdf",
            page_image_path=str(img_anef),
        ),
    ]

    qdrant = MaintiDocQdrant(in_memory=True)
    indexer = MultimodalIndexer(qdrant=qdrant, mock_embeddings=True)
    indexer.index_elements(elements)

    return SearchService(
        qdrant=qdrant,
        config_users_path=Path("config/utilisateurs.yaml"),
        inventaire_path=Path("corpus/inventaire.csv"),
        processed_dir=processed_dir,
        mock_embeddings=True,
    )


def test_benelli_user_never_sees_remington_even_when_targeted(isolated_search_service: SearchService):
    """Test 1 : tech_benelli interroge directement le Remington 870 -> aucun résultat Remington."""
    results = isolated_search_service.search(
        question="Remington 870 disassembly trigger mechanism",
        user_id="tech_benelli",
        mode="multimodal",
        top_k=5,
    )
    doc_ids = {r["document_id"] for r in results}
    assert "remington_870_manual" not in doc_ids
    for r in results:
        assert set(r["groupes_acces"]) & {"armurerie_benelli", "armurerie_beretta", "commun"}


def test_remington_user_never_sees_benelli_or_beretta(isolated_search_service: SearchService):
    """Test 2 : tech_remington interroge directement Benelli M4 et Beretta -> 0 fuite."""
    for query in ("Benelli M4 Tactical ARGO", "Beretta Semi-Auto 2026 choke"):
        results = isolated_search_service.search(
            question=query,
            user_id="tech_remington",
            mode="multimodal",
            top_k=5,
        )
        doc_ids = {r["document_id"] for r in results}
        assert "benelli_m4_tactical" not in doc_ids
        assert "beretta_semiauto_2026" not in doc_ids


def test_anef_user_never_sees_armory_manuals(isolated_search_service: SearchService):
    """Test 3 : agent_anef interroge les manuels d'armes -> aucun manuel armurerie visible."""
    results = isolated_search_service.search(
        question="Beretta Semi-Auto 2026 choke et Remington 870 disassembly",
        user_id="agent_anef",
        mode="multimodal",
        top_k=5,
    )
    doc_ids = {r["document_id"] for r in results}
    assert not (doc_ids & {"benelli_m4_tactical", "remington_870_manual", "beretta_semiauto_2026"})


def test_qdrant_filter_built_before_search():
    """Test 4 : Vérifie que le filtre Qdrant cible bien le champ `groupes_acces`."""
    flt = build_qdrant_access_filter("tech_benelli", config_path=Path("config/utilisateurs.yaml"))
    assert flt.must is not None and len(flt.must) == 1
    cond = flt.must[0]
    assert cond.key == "groupes_acces"
    assert set(cond.match.any) == {"armurerie_benelli", "armurerie_beretta", "commun"}


def test_unknown_user_is_rejected(isolated_search_service: SearchService):
    """Test 5 : Un utilisateur non déclaré est bloqué immédiatement."""
    with pytest.raises(UnknownUserError):
        isolated_search_service.search(
            question="Benelli M4",
            user_id="intrus_inconnu",
            mode="multimodal",
        )


def test_direct_page_and_image_opening_refused(isolated_search_service: SearchService):
    """Test 6 : L'ouverture directe d'une page ou d'une figure interdite est refusée."""
    with pytest.raises(AccessDeniedError):
        isolated_search_service.authorize_and_get_page_path(
            document_id="remington_870_manual",
            page=1,
            user_id="tech_benelli",
        )

    with pytest.raises(AccessDeniedError):
        isolated_search_service.authorize_and_get_element_image(
            identifiant="remington_870_manual:figure:7:12",
            user_id="tech_benelli",
        )

    # L'utilisateur autorisé peut ouvrir la même page et la même figure
    ok_page = isolated_search_service.authorize_and_get_page_path(
        document_id="remington_870_manual",
        page=1,
        user_id="tech_remington",
    )
    ok_fig = isolated_search_service.authorize_and_get_element_image(
        identifiant="remington_870_manual:figure:7:12",
        user_id="tech_remington",
    )
    assert ok_page.is_file()
    assert ok_fig.is_file()


def test_api_routes_enforce_access_control(isolated_search_service: SearchService):
    """Test 7 : Les routes FastAPI POST /search et GET /pages|image renvoient 403 si refusé."""
    fastapi = pytest.importorskip("fastapi")
    del fastapi
    from fastapi.testclient import TestClient

    from src.api.main import app
    from src.api.routes import set_search_service

    set_search_service(isolated_search_service)
    client = TestClient(app)

    r_search = client.post(
        "/search",
        json={"question": "Remington 870", "utilisateur": "tech_benelli", "mode": "multimodal", "top_k": 5},
    )
    assert r_search.status_code == 200
    assert all(item["document_id"] != "remington_870_manual" for item in r_search.json()["resultats"])

    r_page_forbidden = client.get("/documents/remington_870_manual/pages/1?utilisateur=tech_benelli")
    assert r_page_forbidden.status_code == 403

    r_img_forbidden = client.get("/elements/remington_870_manual:figure:7:12/image?utilisateur=tech_benelli")
    assert r_img_forbidden.status_code == 403

    r_page_ok = client.get("/documents/remington_870_manual/pages/1?utilisateur=tech_remington")
    assert r_page_ok.status_code == 200

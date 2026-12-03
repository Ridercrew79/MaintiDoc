"""Interface de test Streamlit pour la recherche multimodale et le contrôle d'accès MaintiDoc."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.acces.access_control import AccessDeniedError
from src.acces.permissions import UnknownUserError, load_users_config
from src.ingestion.metadata import load_inventory

st.set_page_config(
    page_title="MaintiDoc — Recherche Multimodale (L2)",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def get_local_search_service():
    from src.recherche.search_service import SearchService

    return SearchService()


def main() -> None:
    st.title("MaintiDoc — Recherche Multimodale & Contrôle d'Accès")
    st.caption("Livrable 2 : BGE-M3 (texte) + CLIP multilingue (visuel) + Fusion RRF + Filtrage Qdrant par groupes")

    users = load_users_config(ROOT_DIR / "config" / "utilisateurs.yaml")
    user_ids = list(users.keys())

    with st.sidebar:
        st.header("Profil utilisateur")
        selected_user = st.selectbox(
            "Utilisateur actif",
            options=user_ids,
            format_func=lambda uid: f"{uid} — {users[uid].nom_complet}",
        )
        profile = users[selected_user]
        st.info(f"**Rôle :** {profile.role}\n\n**Groupes :** `{', '.join(profile.groupes)}`")

        st.divider()
        mode = st.radio(
            "Configuration de recherche",
            options=["multimodal", "text_only"],
            format_func=lambda m: "Multimodal (Texte + Images RRF)" if m == "multimodal" else "Texte seul (BGE-M3)",
        )
        top_k = st.slider("Nombre de résultats (Top-K)", min_value=1, max_value=10, value=5)
        use_api = st.checkbox("Passer par l'API FastAPI", value=False)
        api_url = st.text_input("URL API", value=os.getenv("API_URL", "http://localhost:8000"))

    col_q, col_img = st.columns([2, 1])
    with col_q:
        question = st.text_area(
            "Question technique ou réglementaire",
            placeholder="Ex : Comment démonter le verrou de culasse du Beretta semi-automatique ?",
            height=110,
        )
    with col_img:
        uploaded_photo = st.file_uploader(
            "Photo ou figure de requête (optionnelle)",
            type=["png", "jpg", "jpeg", "webp"],
        )
        if uploaded_photo is not None:
            st.image(uploaded_photo, caption="Image fournie", width=220)

    if st.button("Lancer la recherche", type="primary"):
        if not question.strip() and uploaded_photo is None:
            st.warning("Veuillez saisir une question ou fournir une photo.")
        else:
            with st.spinner("Recherche sur le corpus autorisé..."):
                try:
                    results = []
                    if use_api:
                        files = (
                            {"photo": (uploaded_photo.name, uploaded_photo.getvalue(), uploaded_photo.type)}
                            if uploaded_photo is not None
                            else None
                        )
                        resp = requests.post(
                            f"{api_url.rstrip('/')}/search",
                            data={
                                "question": question,
                                "utilisateur": selected_user,
                                "mode": mode,
                                "top_k": str(top_k),
                            },
                            files=files,
                            timeout=60,
                        )
                        if resp.status_code == 403:
                            st.error(f"Accès refusé (403) : {resp.json().get('detail')}")
                            return
                        resp.raise_for_status()
                        results = resp.json().get("resultats", [])
                    else:
                        temp_photo_path = None
                        if uploaded_photo is not None:
                            suffix = Path(uploaded_photo.name).suffix or ".jpg"
                            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                                tmp.write(uploaded_photo.getvalue())
                                temp_photo_path = Path(tmp.name)
                        try:
                            service = get_local_search_service()
                            results = service.search(
                                question=question,
                                user_id=selected_user,
                                photo_path=temp_photo_path,
                                mode=mode,
                                top_k=top_k,
                            )
                        finally:
                            if temp_photo_path and temp_photo_path.is_file():
                                temp_photo_path.unlink(missing_ok=True)

                    if not results:
                        st.warning(
                            "Aucun résultat trouvé dans les documents autorisés pour votre profil "
                            f"(`{selected_user}`)."
                        )
                    else:
                        st.success(f"{len(results)} résultat(s) autorisé(s) pour `{selected_user}`")
                        for res in results:
                            with st.container(border=True):
                                c1, c2 = st.columns([3, 1])
                                with c1:
                                    st.markdown(
                                        f"### #{res['rang']} — {res['titre']} (`{res['document_id']}`)"
                                    )
                                    st.markdown(
                                        f"**Page :** {res['page']} | "
                                        f"**Type :** `{res['type_element']}` | "
                                        f"**Version :** `{res['version']}` | "
                                        f"**Équipement :** `{res['equipement_id']}` | "
                                        f"**Score :** `{res['score']:.4f}`"
                                    )
                                    if res.get("extrait"):
                                        st.write(res["extrait"])
                                with c2:
                                    img_candidate = res.get("image_path") or res.get("page_image_path")
                                    if img_candidate and Path(img_candidate).is_file():
                                        with Image.open(img_candidate) as im:
                                            thumb = im.convert("RGB")
                                            thumb.thumbnail((320, 240))
                                            st.image(thumb, caption=f"Page {res['page']}")
                except Exception as exc:
                    st.error(f"Erreur lors de la recherche : {exc}")

    st.divider()
    st.subheader("Vérification du contrôle d'accès direct (pages / images)")
    inv = load_inventory(ROOT_DIR / "corpus" / "inventaire.csv")
    doc_ids = [d.document_id for d in inv]
    c_doc, c_page, c_btn = st.columns([2, 1, 1])
    with c_doc:
        target_doc = st.selectbox("Document cible", options=doc_ids)
    with c_page:
        target_page = st.number_input("Page", min_value=1, value=1, step=1)
    with c_btn:
        st.write("")
        st.write("")
        check_btn = st.button("Ouvrir la page")

    if check_btn:
        try:
            service = get_local_search_service()
            p = service.authorize_and_get_page_path(
                document_id=target_doc,
                page=int(target_page),
                user_id=selected_user,
            )
            st.success(f"Accès autorisé pour `{selected_user}` à `{target_doc}` p.{target_page}.")
            st.image(str(p), width=420)
        except (AccessDeniedError, UnknownUserError) as exc:
            st.error(f"Accès refusé : {exc}")
        except FileNotFoundError as exc:
            st.warning(f"Accès autorisé au document, mais image de page non encore générée : {exc}")


if __name__ == "__main__":
    main()

# MaintiDoc — Assistant documentaire multimodal et agentique (Livrable 2)

Système de **RAG multimodal avec contrôle d'accès** pour la documentation technique (manuels d'armurerie Benelli, Beretta, Browning, Remington) et réglementaire (ANEF, FRMC, espèces de gibier).

## Modèles, versions et architecture

| Composant | Outil / Modèle retenu | Version / Référence |
|---|---|---|
| Extraction PDF | PyMuPDF (`pymupdf`) | `1.25.5` |
| OCR local | PaddleOCR (`PP-OCRv4`, benchmarké vs Tesseract) | `paddleocr 2.10.0` |
| Embeddings texte | BGE-M3 (`BAAI/bge-m3`, 1024 dim.) | `sentence-transformers 4.1.0` |
| Encodeur texte-image | OpenCLIP multilingue (`xlm-roberta-base-ViT-B-32`, `laion5b_s13b_b90k`, 512 dim.) | `open-clip-torch 2.32.0` |
| Base vectorielle | Qdrant (collections `maintidoc_text` et `maintidoc_visual`, distance cosinus) | `qdrant/qdrant:v1.13.4` |
| Métadonnées & fichiers | PostgreSQL 16 + MinIO | `postgres:16-alpine`, `minio` |
| API & Interface | FastAPI + Streamlit | `fastapi 0.115.12`, `streamlit 1.44.1` |

> **Temps d'indexation du corpus :** mesuré lors de l'exécution de `python scripts/ingest.py --corpus corpus/` (affiché en fin de script avec le nombre d'éléments textuels et visuels indexés). Sur machine sans GPU dédié, le flag `--limit 5 --max-pages 10` permet de valider la chaîne complète rapidement avant d'élargir à tout le corpus.

---

## Structure du dépôt

```text
maintidoc/
├── README.md
├── .gitignore
├── .env.example
├── requirements.txt
├── docker-compose.yml
├── config/
│   └── utilisateurs.yaml          # Utilisateurs fictifs et groupes d'accès
├── src/
│   ├── acces/                     # Filtrage Qdrant pré-recherche & protection des fichiers
│   ├── api/                       # API FastAPI (POST /search, GET pages/images protégés)
│   ├── database/                  # Clients PostgreSQL & MinIO (avec repli local)
│   ├── indexation/                # BGE-M3, OpenCLIP multilingue, Qdrant
│   ├── ingestion/                 # PyMuPDF, PaddleOCR/Tesseract, découpage, métadonnées
│   └── recherche/                 # Recherche texte, visuelle, fusion RRF
├── scripts/
│   ├── ingest.py                  # Script unique d'ingestion et d'indexation
│   └── evaluer_recherche.py       # Évaluation comparative + Recall@5 & MRR@10
├── streamlit/
│   └── app.py                     # Interface de test multimodale
├── tests/
│   ├── test_acces.py              # Tests automatiques d'étanchéité inter-groupes
│   ├── test_ingestion.py
│   └── test_search.py
├── eval/
│   ├── questions_test.csv         # 20 questions (photo, texte, contradictoires, accès)
│   ├── benchmark_outils.csv       # Benchmark OCR et encodeur texte-image
│   └── resultats_evaluation.csv
├── docs/
│   ├── diagrammes/
│   └── veille/
│       ├── veille_rag.md
│       └── sources_veille.csv
└── corpus/
    ├── inventaire.csv
    ├── documents/
    └── images/
```

---

## Installation (depuis un clone neuf)

```bash
# 1. Créer et activer un environnement virtuel Python (3.11+)
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\Activate.ps1     # Windows PowerShell

# 2. Installer les dépendances figées
pip install -r requirements.txt

# 3. Configurer les variables d'environnement (sans secret en clair dans Git)
cp .env.example .env

# 4. Démarrer Qdrant, PostgreSQL et MinIO avec Docker Compose
docker compose up -d
```

---

## Commandes d'utilisation

### 1. Ingestion et indexation du corpus

```bash
# Corpus complet
python scripts/ingest.py --corpus corpus/

# Test rapide sur les 5 premiers documents (10 pages max par PDF)
python scripts/ingest.py --corpus corpus/ --limit 5 --max-pages 10
```

### 2. Lancer l'API FastAPI et l'interface Streamlit

```bash
# Terminal 1 : API FastAPI (POST /search, GET /documents/{id}/pages/{page})
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Terminal 2 : Interface Streamlit
streamlit run streamlit/app.py
```

Exemple d'appel API :

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question": "Comment démonter le verrou du Beretta semi-automatique ?", "utilisateur": "tech_benelli", "mode": "multimodal", "top_k": 5}'
```

### 3. Évaluation de la recherche (Texte seul vs Multimodal RRF)

```bash
python scripts/evaluer_recherche.py --questions eval/questions_test.csv --out eval/resultats_evaluation.csv
```

Calcule automatiquement **Recall@5** et **MRR@10** pour les deux configurations.

### 4. Tests automatiques (Contrôle d'accès & chaîne complète)

```bash
pytest tests/ -v
```

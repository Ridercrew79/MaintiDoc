# Veille Technique — Bonnes pratiques RAG Multimodal pour MaintiDoc

## 1. Méthode

Cette veille a été menée pour justifier les choix d'architecture du livrable 2 de MaintiDoc sur un corpus technique et réglementaire trilingue (français, anglais, arabe) composé de manuels d'armurerie, d'arrêtés scannés et de photographies d'espèces. L'équipe s'est appuyée sur les documentations officielles des briques retenues (Qdrant, PyMuPDF, OpenCLIP), la littérature scientifique (BGE-M3, RRF) et les guides d'évaluation RAG, consultés en novembre-décembre 2026.

---

## 2. Fiches thématiques

### Fiche 1 — Découpage des documents et conservation des tableaux

- **Quel problème cette pratique résout-elle ?**
  Un découpage naïf à taille fixe en caractères coupe fréquemment les procédures de maintenance au milieu d'une étape ou scinde les lignes d'un tableau technique, ce qui dégrade la pertinence des passages retrouvés et fausse les citations de page [S4].
- **Quelles sont les approches courantes ?**
  (1) Découpage récursif sur séparateurs naturels (`RecursiveCharacterTextSplitter` sur `\n\n`, `\n`, `. `) avec chevauchement ; (2) découpage guidé par la structure (titres, sections, tableaux extraits à part) ; (3) découpage court contraint par le tokeniseur BPE (60 tokens) pour les encodeurs de type CLIP (limite 77 tokens).
- **Quels sont leurs avantages et limites ?**
  Le découpage récursif avec chevauchement est robuste sur des PDF hétérogènes, mais ne préserve pas seul les tableaux complexes ; l'extraction dédiée des tableaux via PyMuPDF (`find_tables()`) conserve les relations colonnes/valeurs, au prix d'un prétraitement légèrement plus long [S4].
- **Que retenez-vous pour MaintiDoc, et pourquoi ?**
  MaintiDoc combine un découpage récursif (1200 caractères, chevauchement de 180) pour BGE-M3 et une extraction séparée des tableaux en Markdown (`type_element = tableau`) et des images originales (`figure`), avec conservation du `document_id`, de la `version` et de la `page` [S1][S4].

### Fiche 2 — Recherche multimodale (encodeur texte-image multilingue et fusion RRF)

- **Quel problème cette pratique résout-elle ?**
  Dans un corpus contenant des schémas éclatés d'armes (Benelli, Beretta, Remington) et des photographies de faune, une recherche purement textuelle échoue dès qu'une question porte sur un élément visuel non légendé ou sur une photo fournie par l'utilisateur [S3].
- **Quelles sont les approches courantes ?**
  (1) Encodage croisé texte-image dans un espace vectoriel partagé via CLIP multilingue (`xlm-roberta-base-ViT-B-32`) ; (2) génération de légendes par VLM avant indexation texte ; (3) fusion multi-canaux par Reciprocal Rank Fusion (RRF) [S5].
- **Quels sont leurs avantages et limites ?**
  CLIP multilingue permet de retrouver directement une figure à partir d'une question en français ou d'une photo similaire sans coût VLM à l'ingestion, contrairement au captioning ; toutefois, ses scores cosinus ne sont pas directement comparables à ceux de BGE-M3, ce qui rend la fusion par rangs (RRF) indispensable [S3][S5].
- **Que retenez-vous pour MaintiDoc, et pourquoi ?**
  Indexation séparée dans Qdrant (`maintidoc_text` avec BGE-M3 [S1] et `maintidoc_visual` avec `OpenCLIP xlm-roberta-base-ViT-B-32` [S3]) suivie d'une fusion RRF (`k=60`) [S5] combinant recherche textuelle, recherche texte→image et recherche photo→image.

### Fiche 3 — Métadonnées et contrôle d'accès pré-recherche

- **Quel problème cette pratique résout-elle ?**
  Un filtrage effectué *après* la recherche vectorielle (post-filtrage) expose à deux défauts critiques : perte de rappel (les Top-K résultats peuvent tous être interdits et éliminés, laissant 0 réponse alors que des documents autorisés existent) et risque de fuite d'information lors d'accès directs aux pages/images [S2].
- **Quelles sont les approches courantes ?**
  Filtrage préalable (pre-filtering) intégré à l'index HNSW via indexation des champs payload dans Qdrant (`groupes_acces` de type `keyword`), couplé à un contrôle d'autorisation côté API sur chaque endpoint de restitution de fichier [S2].
- **Quels sont leurs avantages et limites ?**
  Le pré-filtrage Qdrant garantit à la fois l'étanchéité stricte entre groupes et le maintien du Top-K complet sur le sous-ensemble autorisé, tout en exigeant que chaque vecteur embarque ses métadonnées `groupes_acces` à jour lors de l'ingestion [S2].
- **Que retenez-vous pour MaintiDoc, et pourquoi ?**
  Application systématique de `build_qdrant_access_filter(user_id)` avant toute requête dans `maintidoc_text` et `maintidoc_visual` [S2], complétée par la vérification d'accès sur les routes `/documents/{id}/pages/{page}` et `/elements/{id}/image`.

### Fiche 4 — Évaluation de la recherche documentaire

- **Quel problème cette pratique résout-elle ?**
  Sans jeu de test représentatif ni métriques normalisées, il est impossible de mesurer objectivement l'apport de la recherche multimodale par rapport au texte seul ou de détecter les régressions d'ingestion [S6].
- **Quelles sont les approches courantes ?**
  Jeu de questions annotées avec cibles attendues (`document_id`, `page`), évaluation par **Recall@K** (présence d'un bon élément dans les K premiers) et **MRR@K** (*Mean Reciprocal Rank* récompensant le rang du premier résultat pertinent) [S6].
- **Quels sont leurs avantages et limites ?**
  Recall@5 et MRR@10 sont rapides à calculer de manière reproductible sans appel LLM coûteux, bien qu'ils ne mesurent pas la qualité rédactionnelle de la génération (prévue en semaine 3) [S6].
- **Que retenez-vous pour MaintiDoc, et pourquoi ?**
  Construction de `eval/questions_test.csv` (20 questions incluant requêtes avec photo, cas ambigus/contradictoires et refus d'accès) évaluées automatiquement par `scripts/evaluer_recherche.py` via Recall@5 et MRR@10 [S6].

---

## 3. Tableau de synthèse

| Bonne pratique | Sources | Décision | Justification pour MaintiDoc |
|---|---|---|---|
| Découpage récursif sur séparateurs naturels + extraction dédiée des tableaux | [S4] | Appliquée | Préserve les procédures techniques et tableaux des manuels sans couper les lignes |
| Embeddings multilingues BGE-M3 pour texte, tableaux et OCR | [S1] | Appliquée | Couvre nativement le français, l'anglais (manuels) et l'arabe (ANEF/FRMC) |
| Encodeur texte-image multilingue OpenCLIP XLM-RoBERTa | [S3] | Appliquée | Permet aux requêtes en français de retrouver des figures et photos sans traduction |
| Fusion RRF (Reciprocal Rank Fusion) entre texte et visuel | [S5] | Appliquée | Agrège des scores hétérogènes (BGE-M3 et CLIP) sans calibration paramétrique |
| Filtrage par `groupes_acces` avant recherche dans Qdrant | [S2] | Appliquée | Garantit l'absence de fuite inter-groupes et préserve le rappel Top-K |
| Recherche hybride lexicale BM25 + dense (sparse vectors BGE-M3) | [S1] | Reportée | Prévue en semaine 5 pour affiner les références exactes de pièces et codes modèles |
| Génération VLM et reranking cross-encoder | [S6] | Reportée | Hors périmètre du livrable 2 ; prévus en semaines 3 et 5 selon le cahier des charges |

---

## 4. Liste des sources

- **[S1]** Chen, J. et al. (BAAI), *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*, arXiv:2402.03216, février 2024. https://arxiv.org/abs/2402.03216
- **[S2]** Qdrant, *Filtering Documentation — Payload Indexing and Pre-Filtering*, 2025. https://qdrant.tech/documentation/concepts/filtering/
- **[S3]** LAION / ML Foundations, *OpenCLIP Documentation — Multilingual XLM-RoBERTa CLIP models*, 2024. https://github.com/mlfoundations/open_clip
- **[S4]** Artifex Software, *PyMuPDF Documentation — Text, Tables and Image Extraction*, 2025. https://pymupdf.readthedocs.io/en/latest/
- **[S5]** Cormack, G. V. et al., *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009 (texte fondateur justifié). https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- **[S6]** Qdrant, *Retrieval Quality & RAG Evaluation Guide (Recall@K, MRR)*, 2025. https://qdrant.tech/documentation/guides/retrieval-quality/

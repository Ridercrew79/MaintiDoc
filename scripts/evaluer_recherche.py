"""Script d'évaluation comparative (texte seul vs multimodal RRF) + métriques Recall@5 et MRR@10.

Usage :
    python scripts/evaluer_recherche.py
    python scripts/evaluer_recherche.py --questions eval/questions_test.csv --out eval/resultats_evaluation.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.indexation.qdrant_client import MaintiDocQdrant
from src.recherche.search_service import SearchService


@dataclass
class ExpectedTarget:
    document_id: str
    page: Optional[int] = None


def parse_expected_elements(raw: str) -> Tuple[bool, List[ExpectedTarget]]:
    """Parse le champ `elements_attendus` de questions_test.csv.

    Retourne (is_access_refused_case, liste_cibles).
    Exemples :
      - "aucun (accès refusé)" -> (True, [])
      - "beretta_semiauto_2026 p.14 ; beretta_semiauto_2023 p.12" -> (False, [...])
    """
    text = (raw or "").strip()
    if not text or "refus" in text.lower() or text.lower().startswith("aucun"):
        return True, []

    targets: List[ExpectedTarget] = []
    for part in re.split(r"[;|]", text):
        token = part.strip()
        if not token:
            continue
        m = re.match(r"^([A-Za-z0-9_\-]+)(?:\s+p\.?(\d+))?$", token)
        if m:
            doc_id = m.group(1)
            page = int(m.group(2)) if m.group(2) else None
            targets.append(ExpectedTarget(document_id=doc_id, page=page))
    return False, targets


def find_first_relevant_rank(
    results: List[Dict[str, object]],
    targets: List[ExpectedTarget],
    is_access_refused: bool,
) -> Optional[int]:
    """Retourne le rang (1-indexé) du premier bon résultat, ou None."""
    if is_access_refused:
        # Cas contrôle d'accès : succès si aucun document interdit n'apparaît
        return 1 if len(results) == 0 else None

    for rank, res in enumerate(results, start=1):
        res_doc = str(res.get("document_id", ""))
        res_page = int(res.get("page", -1))
        for tgt in targets:
            if res_doc == tgt.document_id:
                if tgt.page is None or res_page == tgt.page:
                    return rank
    return None


def compute_metrics(ranks: List[Optional[int]]) -> Dict[str, float]:
    """Calcule Recall@5 et MRR@10 sur un ensemble de rangs (1-indexés ou None)."""
    if not ranks:
        return {"recall_at_5": 0.0, "mrr_at_10": 0.0}

    recall_hits = sum(1 for r in ranks if r is not None and r <= 5)
    mrr_sum = sum((1.0 / r) for r in ranks if r is not None and r <= 10)
    n = len(ranks)
    return {
        "recall_at_5": round(recall_hits / n, 4),
        "mrr_at_10": round(mrr_sum / n, 4),
    }


def evaluate(
    questions_csv: Path,
    output_csv: Path,
    search_service: SearchService,
) -> Dict[str, Dict[str, float]]:
    with questions_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    eval_rows: List[Dict[str, object]] = []
    ranks_by_mode: Dict[str, List[Optional[int]]] = {"text_only": [], "multimodal": []}

    for row in rows:
        qid = row["question_id"].strip()
        question = row["question"].strip()
        photo_raw = (row.get("photo") or "").strip()
        photo_path = Path(photo_raw) if photo_raw and Path(photo_raw).is_file() else None
        user_id = row["utilisateur"].strip()
        type_q = (row.get("type_question") or "").strip()
        is_refused, targets = parse_expected_elements(row.get("elements_attendus", ""))

        for mode in ("text_only", "multimodal"):
            try:
                results = search_service.search(
                    question=question,
                    user_id=user_id,
                    photo_path=photo_path if mode == "multimodal" else None,
                    mode=mode,
                    top_k=10,
                )
            except Exception:
                results = []

            first_rank = find_first_relevant_rank(results, targets, is_refused)
            ranks_by_mode[mode].append(first_rank)
            hit_top5 = first_rank is not None and first_rank <= 5
            top1_str = (
                f"{results[0]['document_id']} p.{results[0]['page']} ({results[0]['score']:.3f})"
                if results
                else "aucun"
            )
            eval_rows.append(
                {
                    "question_id": qid,
                    "type_question": type_q,
                    "utilisateur": user_id,
                    "configuration": mode,
                    "hit_top5": "oui" if hit_top5 else "non",
                    "premier_rang": first_rank if first_rank is not None else "-",
                    "top1_obtenu": top1_str,
                    "attendu": row.get("elements_attendus", ""),
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "question_id",
                "type_question",
                "utilisateur",
                "configuration",
                "hit_top5",
                "premier_rang",
                "top1_obtenu",
                "attendu",
            ],
        )
        writer.writeheader()
        writer.writerows(eval_rows)

    metrics = {
        mode: compute_metrics(ranks) for mode, ranks in ranks_by_mode.items()
    }
    return metrics


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Évaluation comparative MaintiDoc (L2)")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions_test.csv"))
    parser.add_argument("--out", type=Path, default=Path("eval/resultats_evaluation.csv"))
    parser.add_argument("--mock-embeddings", action="store_true")
    parser.add_argument("--local-qdrant", action="store_true")
    args = parser.parse_args()

    qdrant = MaintiDocQdrant(local_path=Path("data/qdrant_local") if args.local_qdrant else None)
    service = SearchService(qdrant=qdrant, mock_embeddings=args.mock_embeddings)
    metrics = evaluate(args.questions, args.out, service)

    print("=== Résultats de l'évaluation (Livrable 2) ===")
    for mode, m in metrics.items():
        print(f"  {mode:12s} | Recall@5 = {m['recall_at_5']:.4f} | MRR@10 = {m['mrr_at_10']:.4f}")
    print(f"Détails enregistrés dans : {args.out}")


if __name__ == "__main__":
    main()

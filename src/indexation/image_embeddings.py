"""Encodeur texte-image multilingue compatible CLIP (OpenCLIP) et benchmark de modèles."""

from __future__ import annotations

import csv
import hashlib
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import psutil
from PIL import Image

from src.indexation.text_embeddings import resolve_device

DEFAULT_CLIP_MODEL = "xlm-roberta-base-ViT-B-32"
DEFAULT_CLIP_PRETRAINED = "laion5b_s13b_b90k"
DEFAULT_CLIP_DIM = 512


class MultilingualCLIPEmbedder:
    """Encodeur multimodal OpenCLIP plaçant textes (FR/EN/AR) et images dans un espace commun."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        pretrained: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        import open_clip
        import torch

        self.model_name = model_name or os.getenv("CLIP_MODEL_NAME", DEFAULT_CLIP_MODEL)
        self.pretrained = pretrained or os.getenv("CLIP_PRETRAINED", DEFAULT_CLIP_PRETRAINED)
        self.device = resolve_device(device)

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(self.model_name)

        with torch.inference_mode():
            dummy = self.tokenizer(["test"]).to(self.device)
            self.dimension = int(self.model.encode_text(dummy).shape[-1])

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        """Encode des requêtes textuelles en vecteurs normalisés L2 (cf. notebook)."""
        import torch

        if not texts:
            return []
        all_vecs: List[List[float]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start : start + batch_size])
                tokens = self.tokenizer(batch).to(self.device)
                vectors = self.model.encode_text(tokens).float()
                vectors = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                all_vecs.extend(vectors.cpu().tolist())
        return all_vecs

    def encode_image(self, image_path: Path | str) -> List[float]:
        """Encode une image locale en vecteur normalisé L2 (cf. notebook)."""
        import torch

        with Image.open(image_path) as image:
            tensor = self.preprocess(image.convert("RGB"))
        tensor = tensor.unsqueeze(0).to(self.device)
        with torch.inference_mode():
            vector = self.model.encode_image(tensor).float()
            vector = vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return vector.cpu().tolist()[0]

    def encode_query(self, query: str) -> List[float]:
        return self.encode_texts([query])[0]


class DeterministicHashCLIPEmbedder:
    """Encodeur multimodal déterministe léger pour tests unitaires hors ligne."""

    model_name = "deterministic-hash-clip-mock"
    pretrained = "local"

    def __init__(self, dimension: int = DEFAULT_CLIP_DIM) -> None:
        self.dimension = dimension

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        del batch_size
        vecs: List[List[float]] = []
        for text in texts:
            vec = np.zeros(self.dimension, dtype=np.float32)
            for tok in (text or "").lower().split():
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dimension
                vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
            else:
                vec[0] = 1.0
            vecs.append(vec.tolist())
        return vecs

    def encode_image(self, image_path: Path | str) -> List[float]:
        path = Path(image_path)
        vec = np.zeros(self.dimension, dtype=np.float32)
        stem_tokens = path.stem.replace("_", " ").replace("-", " ").lower().split()
        for tok in stem_tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimension
            vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
        with Image.open(path) as img:
            small = img.convert("RGB").resize((8, 8))
            arr = np.asarray(small, dtype=np.float32).flatten()
            for i, val in enumerate(arr[: self.dimension]):
                vec[i] += (val / 255.0) * 0.1
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec.tolist()

    def encode_query(self, query: str) -> List[float]:
        return self.encode_texts([query])[0]


def benchmark_clip_models(
    image_label_pairs: List[Dict[str, str]],
    output_csv: Optional[Path | str] = None,
) -> List[Dict[str, str]]:
    """Compare au moins 2 modèles compatibles CLIP sur requêtes françaises -> images."""
    candidates = [
        {
            "label": "OpenCLIP xlm-roberta-base-ViT-B-32 (laion5b_s13b_b90k)",
            "model_name": "xlm-roberta-base-ViT-B-32",
            "pretrained": "laion5b_s13b_b90k",
            "licence": "MIT",
            "decision": "Retenu",
        },
        {
            "label": "OpenCLIP ViT-B-32 (laion2b_s34b_b79k)",
            "model_name": "ViT-B-32",
            "pretrained": "laion2b_s34b_b79k",
            "licence": "MIT",
            "decision": "Écarté",
        },
    ]

    process = psutil.Process()
    rows: List[Dict[str, str]] = []

    for cand in candidates:
        mem_before = process.memory_info().rss
        t0 = time.perf_counter()
        embedder = MultilingualCLIPEmbedder(
            model_name=cand["model_name"],
            pretrained=cand["pretrained"],
        )
        img_vecs = np.array(
            [embedder.encode_image(pair["image_path"]) for pair in image_label_pairs],
            dtype=np.float32,
        )
        txt_vecs = np.array(
            embedder.encode_texts([pair["query_fr"] for pair in image_label_pairs]),
            dtype=np.float32,
        )
        sims = txt_vecs @ img_vecs.T
        top1_hits = sum(1 for i in range(len(image_label_pairs)) if int(np.argmax(sims[i])) == i)
        elapsed = time.perf_counter() - t0
        mem_go = max(process.memory_info().rss, mem_before) / (1024 ** 3)

        rows.append(
            {
                "Composant": "Encodeur texte-image",
                "Option": cand["label"],
                "Qualité": f"{top1_hits}/{len(image_label_pairs)} images retrouvées en Top-1 (FR)",
                "Temps": f"{elapsed:.2f} s",
                "Mémoire": f"{mem_go:.2f} Go",
                "Licence": cand["licence"],
                "Décision": cand["decision"],
            }
        )

    if output_csv:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["Composant", "Option", "Qualité", "Temps", "Mémoire", "Licence", "Décision"],
            )
            writer.writeheader()
            writer.writerows(rows)

    return rows

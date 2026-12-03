"""Découpage des textes et tableaux (inspiré de decouper_texte_V2 du notebook).

Justification de la taille des passages :
- Pour BGE-M3 (fenêtre jusqu'à 8192 tokens), un découpage récursif de 1200 caractères
  (~250-300 tokens) avec chevauchement de 180 caractères (~40-45 tokens) préserve
  la granularité d'un paragraphe technique ou d'un article réglementaire tout en gardant
  le contexte aux frontières (procédures de démontage, couples/calibres, arrêtés).
- Pour CLIP (fenêtre limitée à 77 tokens BPE), la variante `decouper_texte_clip`
  reprend exactement la taille de 60 tokens avec chevauchement de 10 tokens du notebook.
"""

from __future__ import annotations

from typing import Iterator, List

DEFAULT_TEXT_CHUNK_SIZE = 1200
DEFAULT_TEXT_CHUNK_OVERLAP = 180
DEFAULT_CLIP_TOKENS = 60
DEFAULT_CLIP_OVERLAP = 10


def _split_recursive_fallback(
    texte: str,
    taille: int,
    chevauchement: int,
    separators: List[str],
) -> List[str]:
    """Découpage récursif sur séparateurs naturels avec chevauchement."""
    if len(texte) <= taille:
        return [texte.strip()] if texte.strip() else []

    sep = ""
    for candidate in separators:
        if candidate == "" or candidate in texte:
            sep = candidate
            break

    parts = texte.split(sep) if sep else list(texte)
    chunks: List[str] = []
    current = ""
    joiner = sep if sep else ""

    for part in parts:
        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= taille:
            current = candidate
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(part) > taille:
                next_seps = separators[separators.index(sep) + 1 :] if sep in separators else [""]
                chunks.extend(_split_recursive_fallback(part, taille, chevauchement, next_seps or [""]))
                current = ""
            else:
                tail = current[-chevauchement:] if chevauchement > 0 and current else ""
                current = f"{tail}{joiner}{part}".strip() if tail else part

    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


def decouper_texte_bge(
    texte: str,
    taille: int = DEFAULT_TEXT_CHUNK_SIZE,
    chevauchement: int = DEFAULT_TEXT_CHUNK_OVERLAP,
) -> List[str]:
    """Découpe un texte en passages sémantiques naturels pour BGE-M3."""
    if not texte or not texte.strip():
        return []
    if not 0 <= chevauchement < taille:
        raise ValueError("Le chevauchement doit être positif ou nul et inférieur à la taille.")

    separators = ["\n\n", "\n", ". ", " ", ""]
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=taille,
            chunk_overlap=chevauchement,
            length_function=len,
            separators=separators,
            strip_whitespace=True,
        )
        return [chunk for chunk in splitter.split_text(texte) if chunk.strip()]
    except Exception:
        return _split_recursive_fallback(texte, taille, chevauchement, separators)


def decouper_texte_clip(
    texte: str,
    bpe_tokenizer=None,
    taille: int = DEFAULT_CLIP_TOKENS,
    chevauchement: int = DEFAULT_CLIP_OVERLAP,
) -> Iterator[str]:
    """Découpe un texte en fragments courts adaptés à la fenêtre de 77 tokens CLIP (cf. notebook)."""
    if not texte or not texte.strip():
        return
    if not 0 <= chevauchement < taille:
        raise ValueError("Le chevauchement doit être inférieur à la taille.")

    if bpe_tokenizer is None:
        from open_clip.tokenizer import SimpleTokenizer

        bpe_tokenizer = SimpleTokenizer()

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=taille,
        chunk_overlap=chevauchement,
        length_function=lambda t: len(bpe_tokenizer.encode(t)),
        separators=["\n\n", "\n", " ", ""],
        strip_whitespace=True,
    )
    for chunk in splitter.split_text(texte):
        if chunk.strip():
            yield chunk.strip()

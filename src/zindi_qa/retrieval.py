"""Hybrid retrieval: BM25 always; dense embeddings if sentence-transformers is installed.

Embedding / reranker models are allowed by the rules as long as they are not generative.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from .parsers import Chunk

_TOK = re.compile(r"\w+", re.UNICODE)


def _stem(t: str) -> str:
    """Plural -> singular, so 'kilometres' matches 'passenger-kilometre' and 'journeys' matches 'journey'."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def tokenize(text: str, stem: bool = True) -> list[str]:
    toks = [t.lower() for t in _TOK.findall(text)]
    return [_stem(t) for t in toks] if stem else toks


class Retriever:
    def __init__(self, chunks: list[Chunk], embed_model: str | None = None):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text + " " + c.locator) for c in chunks]) if chunks else None
        self.encoder = None
        self.emb = None
        if embed_model and chunks:
            try:
                from sentence_transformers import SentenceTransformer

                self.encoder = SentenceTransformer(embed_model)
                self.emb = self.encoder.encode([c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False)
            except ImportError:
                pass

    def search(self, query: str, k: int = 8, source_ids: list[str] | None = None) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        allowed = [i for i, c in enumerate(self.chunks) if not source_ids or c.source_id in source_ids]
        if not allowed:
            allowed = list(range(len(self.chunks)))
        bm = self.bm25.get_scores(tokenize(query))
        scores = {i: 0.0 for i in allowed}
        # reciprocal-rank fusion of BM25 and dense rankings
        for rank, i in enumerate(sorted(allowed, key=lambda i: -bm[i])):
            scores[i] += 1.0 / (60 + rank)
        if self.emb is not None:
            q = self.encoder.encode([query], normalize_embeddings=True)[0]
            dense = self.emb @ q
            for rank, i in enumerate(sorted(allowed, key=lambda i: -dense[i])):
                scores[i] += 1.0 / (60 + rank)
        top = sorted(scores, key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], scores[i]) for i in top]

"""
Search over every MedlinePlus topic, in two steps (hybrid retrieval).

    question
      -> 1. keyword search (BM25) over ALL chunks picks ~20 candidates
            that share the question's words, e.g. "leukemia"
         (plus the closest chunks among embeddings we already have)
      -> 2. Gemini embeddings rank those candidates by meaning
      -> best 4 chunks go to the chat model

Why two steps? Embedding every chunk of ~1,000 topics ahead of time needs
thousands of API calls. Keyword search needs none, so step 1 can cover
everything, and step 2 only embeds the few candidates it is shown. Each
embedding is kept in memory, so a chunk is embedded once while the app runs.
If vectorstore/embeddings.npz exists (python -m src.vector_store), those
embeddings are loaded at start and step 2 needs no extra API call at all.
"""

import threading
from pathlib import Path

import numpy as np

from src.ingest import DATA_DIR, Chunk, embedding_text, load_documents, split_documents
from src.keyword_search import KeywordIndex
from src.vector_store import (
    CACHE_PATH,
    DOCUMENT_TASK,
    QUERY_TASK,
    Embedder,
    embed_texts,
    load_embeddings,
    normalize,
    text_key,
)

CANDIDATES = 20  # chunks step 1 hands to step 2


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embed: Embedder = embed_texts,
        saved: dict[str, np.ndarray] | None = None,
    ):
        if not chunks:
            raise ValueError("No chunks to search. Is the data folder empty?")
        self.chunks = chunks
        self.embed = embed
        self.texts = [embedding_text(c) for c in chunks]
        self.keys = [text_key(t) for t in self.texts]
        self.keywords = KeywordIndex(self.texts)
        wanted = set(self.keys)
        self.cache: dict[str, np.ndarray] = {
            k: v for k, v in (saved or {}).items() if k in wanted  # skip chunks that changed
        }
        self.lock = threading.Lock()  # two requests at once must not clash on the cache

    @classmethod
    def from_data(cls, data_dir: Path = DATA_DIR, cache_path: Path = CACHE_PATH) -> "Retriever":
        """Load every topic in data/ plus any embeddings saved ahead of time."""
        return cls(split_documents(load_documents(data_dir)), saved=load_embeddings(cache_path))

    def _vectors_for(self, numbers: list[int]) -> np.ndarray:
        """Embeddings for these chunks, embedding (once) the ones not seen yet."""
        missing = [n for n in numbers if self.keys[n] not in self.cache]
        if missing:
            new = normalize(self.embed([self.texts[n] for n in missing], DOCUMENT_TASK))
            with self.lock:
                self.cache.update(zip((self.keys[n] for n in missing), new))
        return np.array([self.cache[self.keys[n]] for n in numbers])

    def _closest_saved(self, query_vector: np.ndarray, k: int) -> list[int]:
        """Chunks whose saved embedding is closest to the question (meaning only)."""
        with self.lock:
            known = [n for n, key in enumerate(self.keys) if key in self.cache]
        if not known:
            return []
        scores = np.array([self.cache[self.keys[n]] for n in known]) @ query_vector
        return [known[i] for i in np.argsort(-scores)[:k]]

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        """Return the k best chunks for the question with cosine scores, best first."""
        query_vector = normalize(self.embed([query], QUERY_TASK))[0]
        candidates = [n for n, _ in self.keywords.search(query, k=CANDIDATES)]
        for n in self._closest_saved(query_vector, CANDIDATES):
            if n not in candidates:
                candidates.append(n)
        if not candidates:
            return []
        scores = self._vectors_for(candidates) @ query_vector
        best = np.argsort(-scores)[:k]
        return [(self.chunks[candidates[i]], float(scores[i])) for i in best]

"""
Medical Chatbot - Day 3: turn chunks into embeddings and search them.

Build:   chunks  ->  Gemini embeddings  ->  vectors
Search:  question  ->  embedding  ->  most similar chunks

Optional, with GOOGLE_API_KEY in .env:  python -m src.vector_store
That embeds every chunk ahead of time into vectorstore/embeddings.npz, so the
live app never has to embed a chunk itself. Without the file the app still
works: it embeds the chunks it needs while answering (see src/retriever.py).
The run saves after every batch, so if it stops you can run it again to continue.
"""

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np

from src.ingest import Chunk

VECTOR_DIR = Path(__file__).resolve().parent.parent / "vectorstore"
INDEX_PATH = VECTOR_DIR / "index.npz"        # a saved VectorStore
CACHE_PATH = VECTOR_DIR / "embeddings.npz"   # saved embeddings for the retriever
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_SIZE = 768  # numbers per vector
BATCH_SIZE = 100      # most texts Gemini accepts in one request

# Gemini embeds stored text and questions slightly differently.
DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"

# Errors worth trying again: too many requests (rate limit) or a busy server.
RETRY_CODES = {429, 500, 503}

# Takes (texts, task_type), returns one row per text. Tests can pass a fake one.
Embedder = Callable[[list[str], str], np.ndarray]


def embed_texts(texts: list[str], task_type: str, tries: int = 3, wait: float = 2.0) -> np.ndarray:
    """Embed texts with Gemini. Returns an array of shape (texts, EMBEDDING_SIZE).

    Sends at most BATCH_SIZE texts per request. If Gemini says "too many
    requests" or is busy, waits and tries again, doubling the wait each time.
    """
    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    client = genai.Client()  # reads GOOGLE_API_KEY from the environment
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        for attempt in range(tries):
            try:
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=texts[start:start + BATCH_SIZE],
                    config={"task_type": task_type, "output_dimensionality": EMBEDDING_SIZE},
                )
                break
            except Exception as error:
                if getattr(error, "code", None) not in RETRY_CODES or attempt == tries - 1:
                    raise
                time.sleep(wait * 2 ** attempt)
        vectors.extend(e.values for e in response.embeddings)
    return np.array(vectors, dtype=np.float32)


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, so a dot product equals cosine similarity."""
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)


def text_key(text: str) -> str:
    """A short fingerprint of a text, used to look up its saved embedding."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class VectorStore:
    """Chunks plus their embeddings: row i of vectors belongs to chunks[i]."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embed: Embedder = embed_texts):
        if len(chunks) != len(vectors):
            raise ValueError(f"Got {len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = chunks
        self.vectors = normalize(vectors)
        self.embed = embed

    @classmethod
    def build(cls, chunks: list[Chunk], embed: Embedder = embed_texts) -> "VectorStore":
        """Embed every chunk and return a searchable store."""
        if not chunks:
            raise ValueError("No chunks to embed. Is the data folder empty?")
        return cls(chunks, embed([c.text for c in chunks], DOCUMENT_TASK), embed)

    def save(self, path: Path = INDEX_PATH) -> None:
        """Write the chunks and vectors to one .npz file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        chunks_json = json.dumps([asdict(c) for c in self.chunks])
        np.savez(path, vectors=self.vectors, chunks=np.array(chunks_json))

    @classmethod
    def load(cls, path: Path = INDEX_PATH, embed: Embedder = embed_texts) -> "VectorStore":
        """Read a store written by save()."""
        if not path.exists():
            raise FileNotFoundError(
                f"Vector store not found: {path}. Build it with: python -m src.vector_store"
            )
        with np.load(path) as data:
            chunks = [Chunk(**fields) for fields in json.loads(data["chunks"].item())]
            return cls(chunks, data["vectors"], embed)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        """Return the k chunks most similar to query, best first, with their scores.

        Scores are cosine similarities: closer to 1 means more similar.
        """
        query_vector = normalize(self.embed([query], QUERY_TASK))[0]
        scores = self.vectors @ query_vector
        best = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]


def save_embeddings(cache: dict[str, np.ndarray], path: Path = CACHE_PATH) -> None:
    """Save {text key: vector}. float16 halves the file size and loses almost nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(cache)
    vectors = np.array([cache[k] for k in keys], dtype=np.float16).reshape(len(keys), -1)
    np.savez_compressed(path, keys=np.array(keys), vectors=vectors)


def load_embeddings(path: Path = CACHE_PATH) -> dict[str, np.ndarray]:
    """Read embeddings written by save_embeddings(). A missing file gives {}."""
    if not path.exists():
        return {}
    with np.load(path) as data:
        vectors = normalize(data["vectors"].astype(np.float32))
        return dict(zip(data["keys"].tolist(), vectors))


def main(pause: float = 5.0) -> None:
    """Embed every chunk that has no saved embedding yet, saving after each batch."""
    from src.ingest import embedding_text, load_documents, split_documents

    texts = {text_key(t): t for t in map(embedding_text, split_documents(load_documents()))}
    cache = {k: v for k, v in load_embeddings().items() if k in texts}  # drop old chunks
    todo = [k for k in texts if k not in cache]
    print(f"{len(texts)} chunks, {len(cache)} already embedded, {len(todo)} to go")

    for start in range(0, len(todo), BATCH_SIZE):
        keys = todo[start:start + BATCH_SIZE]
        vectors = embed_texts([texts[k] for k in keys], DOCUMENT_TASK, tries=6, wait=10)
        cache.update(zip(keys, normalize(vectors)))
        save_embeddings(cache)
        print(f"  {min(start + BATCH_SIZE, len(todo))}/{len(todo)} embedded")
        time.sleep(pause)  # stay inside the free tier's requests per minute
    save_embeddings(cache)
    print(f"Saved {len(cache)} embeddings to {CACHE_PATH}")


if __name__ == "__main__":
    main()

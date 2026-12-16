"""
Medical Chatbot - Day 3: turn chunks into embeddings and search them.

Build:   chunks  ->  Gemini embeddings  ->  vectorstore/index.npz
Search:  question  ->  embedding  ->  most similar chunks

Build the index (needs GOOGLE_API_KEY in .env):  python -m src.vector_store
Run it again whenever the files in data/ change.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np
from dotenv import load_dotenv
from google import genai

from src.ingest import Chunk, load_documents, split_documents

INDEX_PATH = Path(__file__).resolve().parent.parent / "vectorstore" / "index.npz"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_SIZE = 768  # numbers per vector
BATCH_SIZE = 100      # most texts Gemini accepts in one request

# Gemini embeds stored text and questions slightly differently.
DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"

# Takes (texts, task_type), returns one row per text. Tests can pass a fake one.
Embedder = Callable[[list[str], str], np.ndarray]


def embed_texts(texts: list[str], task_type: str) -> np.ndarray:
    """Embed texts with Gemini. Returns an array of shape (texts, EMBEDDING_SIZE)."""
    load_dotenv()
    client = genai.Client()  # reads GOOGLE_API_KEY from the environment
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts[start:start + BATCH_SIZE],
            config={"task_type": task_type, "output_dimensionality": EMBEDDING_SIZE},
        )
        vectors.extend(e.values for e in response.embeddings)
    return np.array(vectors, dtype=np.float32)


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, so a dot product equals cosine similarity."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)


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


def main() -> None:
    chunks = split_documents(load_documents())
    print(f"Embedding {len(chunks)} chunk(s) with {EMBEDDING_MODEL}...")
    store = VectorStore.build(chunks)
    store.save()
    print(f"Saved to {INDEX_PATH}")

    question = "What are the symptoms of diabetes?"
    print(f"\nSample search: {question}")
    for chunk, score in store.search(question, k=3):
        print(f"  {score:.3f}  {chunk.chunk_id}")


if __name__ == "__main__":
    main()

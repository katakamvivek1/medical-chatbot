"""Tests for Day 3. Fake embeddings and a fake LLM, so no API key or internet is needed."""

import numpy as np

from src.chat import get_answer
from src.ingest import Chunk
from src.vector_store import VectorStore

WORDS = ["diabetes", "sugar", "anemia", "iron", "thyroid", "hello"]


def fake_embed(texts: list[str], task_type: str) -> np.ndarray:
    """Count known words, so texts that share words get similar vectors."""
    return np.array([[t.lower().count(w) + 0.01 for w in WORDS] for t in texts], dtype=np.float32)


def make_store() -> VectorStore:
    chunks = [
        Chunk("Diabetes means blood sugar is too high. Sugar diabetes.", "diabetes.txt", 1, "d-c0"),
        Chunk("Anemia means low iron in the blood. Iron anemia.", "anemia.txt", 1, "a-c0"),
    ]
    return VectorStore.build(chunks, embed=fake_embed)


def test_search_returns_best_match_first():
    chunk, score = make_store().search("what is diabetes and sugar", k=1)[0]
    assert chunk.source == "diabetes.txt"
    assert 0 < score <= 1


def test_save_and_load_keep_the_same_chunks(tmp_path):
    path = tmp_path / "index.npz"
    make_store().save(path)
    loaded = VectorStore.load(path, embed=fake_embed)
    assert [c.chunk_id for c in loaded.chunks] == ["d-c0", "a-c0"]


def test_get_answer_sends_context_and_returns_sources():
    prompts = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return "Fake answer."

    result = get_answer("Tell me about anemia and iron", store=make_store(), llm=fake_llm)
    assert result["sources"][0] == "anemia.txt"
    assert "Fake answer." in result["answer"]
    assert "Anemia means low iron" in prompts[0]


def test_get_answer_says_unknown_when_nothing_matches():
    calls = []
    result = get_answer("hello", store=make_store(), llm=lambda p: calls.append(p) or "x")
    assert result["sources"] == []
    assert calls == []  # Gemini is not called without matching context
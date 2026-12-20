"""Tests for searching every topic: keyword search, then embeddings rank the candidates.

Fake embeddings, so no API key or internet is needed.
"""

import numpy as np

from src.ingest import Chunk, embedding_text
from src.keyword_search import KeywordIndex, tokenize
from src.retriever import Retriever
from src.vector_store import load_embeddings, save_embeddings, text_key

WORDS = ["leukemia", "white", "asthma", "lung", "diabetes", "sugar"]


def fake_embed(texts, task_type):
    """Count known words, and remember how many texts were embedded."""
    fake_embed.calls += len(texts)
    return np.array([[t.lower().count(w) + 0.01 for w in WORDS] for t in texts], dtype=np.float32)


CHUNKS = [
    Chunk("Leukemia is cancer of the white blood cells.", "leukemia.txt", 1, "l-c0"),
    Chunk("Asthma makes the airways of the lung narrow.", "asthma.txt", 1, "a-c0"),
    Chunk("Diabetes means blood sugar is too high.", "diabetes.txt", 1, "d-c0"),
]


def test_tokenize_drops_small_words_and_plurals():
    assert tokenize("What are the symptoms of Leukemias?") == ["symptom", "leukemia"]


def test_keyword_index_ranks_rare_words_highest():
    index = KeywordIndex([c.text for c in CHUNKS])
    best, _ = index.search("blood cancer leukemia")[0]
    assert best == 0
    assert index.search("nothing matches here") == []


def test_retriever_finds_a_topic_by_its_name():
    fake_embed.calls = 0
    chunk, score = Retriever(CHUNKS, embed=fake_embed).search("What is leukemia?", k=1)[0]
    assert chunk.source == "leukemia.txt"
    assert 0 < score <= 1


def test_retriever_embeds_each_chunk_only_once():
    retriever = Retriever(CHUNKS, embed=fake_embed)
    retriever.search("asthma lung", k=1)
    fake_embed.calls = 0
    retriever.search("asthma lung", k=1)
    assert fake_embed.calls == 1  # only the question this time


def test_retriever_uses_saved_embeddings_and_skips_changed_chunks():
    good = fake_embed([embedding_text(CHUNKS[0])], "x")[0]
    saved = {text_key(embedding_text(CHUNKS[0])): good, "old-chunk-key": good}
    retriever = Retriever(CHUNKS, embed=fake_embed, saved=saved)
    assert list(retriever.cache) == [text_key(embedding_text(CHUNKS[0]))]
    fake_embed.calls = 0
    chunk, _ = retriever.search("leukemia", k=1)[0]
    assert chunk.source == "leukemia.txt"
    assert fake_embed.calls == 1  # the question; the leukemia chunk was saved


def test_embeddings_file_round_trip(tmp_path):
    path = tmp_path / "embeddings.npz"
    save_embeddings({"a": np.array([3.0, 4.0]), "b": np.array([0.0, 1.0])}, path)
    loaded = load_embeddings(path)
    assert sorted(loaded) == ["a", "b"]
    assert np.allclose(loaded["a"], [0.6, 0.8], atol=1e-3)  # saved as float16, read back normalised
    assert load_embeddings(tmp_path / "missing.npz") == {}

"""
The chatbot "brain".

Day 3: real RAG.
    question -> vector store finds the closest chunks
             -> Gemini writes the answer using only those chunks.
It still returns {"answer": str, "sources": list}, so app.py doesn't change.
"""

from typing import Callable

from dotenv import load_dotenv
from google import genai

from src.vector_store import VectorStore

CHAT_MODEL = "gemini-3.1-flash-lite"
TOP_K = 4          # how many chunks to give the model
MIN_SCORE = 0.55   # chunks scoring below this are treated as not relevant

DISCLAIMER = (
    "This chatbot gives general health information only. "
    "It is not medical advice - please consult a doctor."
)

PROMPT = """You are a medical information assistant.
Answer the question using ONLY the context below.
If the context does not contain the answer, say you don't know.
Use simple words. Do not diagnose and do not suggest medicine doses.

Context:
{context}

Question: {question}
Answer:"""

# Takes a prompt, returns the model's text. Tests can pass a fake one.
Generator = Callable[[str], str]

_store = None  # loaded once, then reused for every question


def generate(prompt: str) -> str:
    """Send the prompt to Gemini and return its answer."""
    load_dotenv()
    client = genai.Client()  # reads GOOGLE_API_KEY from the environment
    response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return response.text.strip()


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore.load()
    return _store


def get_answer(message: str, store: VectorStore | None = None, llm: Generator = generate) -> dict:
    """Answer a question with RAG.

    Returns:
        A dict with:
          - "answer":  text shown to the user
          - "sources": names of the files the answer came from
    """
    try:
        store = store or get_store()
        hits = [(c, s) for c, s in store.search(message, k=TOP_K) if s >= MIN_SCORE]
    except FileNotFoundError as error:
        return {"answer": f"Setup problem: {error}\n\n{DISCLAIMER}", "sources": []}

    if not hits:
        return {
            "answer": "I couldn't find that in my medical sources. Try asking about "
                      f"diabetes, blood pressure, anemia or thyroid.\n\n{DISCLAIMER}",
            "sources": [],
        }

    context = "\n\n".join(f"[{chunk.source}]\n{chunk.text}" for chunk, _ in hits)
    answer = llm(PROMPT.format(context=context, question=message))
    sources = sorted({chunk.source for chunk, _ in hits})
    return {"answer": f"{answer}\n\n{DISCLAIMER}", "sources": sources}
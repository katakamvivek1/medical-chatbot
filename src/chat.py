"""
The chatbot "brain".

Day 3: real RAG.
    question -> retriever finds the closest chunks (src/retriever.py)
             -> Gemini writes the answer using only those chunks.
Day 5: if the user uploaded a report, its text is added to the prompt.
Now: the retriever searches every MedlinePlus health topic, not just 10.
"""

from typing import Callable

from src.retriever import Retriever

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

REPORT_PROMPT = """You are a medical information assistant helping someone understand their own medical report.
Use the patient's report and the reference context below.
Explain values in simple words. If the report prints a normal range, say whether the value is inside it.
If the answer is not in the report or the context, say you don't know.
Do not diagnose and do not suggest medicine doses. Suggest discussing the results with a doctor.

Patient report:
{report}

Reference context:
{context}

Question: {question}
Answer:"""

SUMMARY_PROMPT = """You are a medical information assistant.
Summarise this medical report in simple words for the patient, in at most 8 short bullet points.
List each test, its value, and whether it is inside the normal range printed on the report.
Do not diagnose and do not suggest medicine doses.

Report:
{report}

Summary:"""

# Takes a prompt, returns the model's text. Tests can pass a fake one.
Generator = Callable[[str], str]

_store = None  # loaded once, then reused for every question


def generate(prompt: str) -> str:
    """Send the prompt to Gemini and return its answer."""
    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    client = genai.Client()  # reads GOOGLE_API_KEY from the environment
    response = client.models.generate_content(model=CHAT_MODEL, contents=prompt)
    return response.text.strip()


def get_store() -> Retriever:
    """Build the retriever on the first question, then reuse it."""
    global _store
    if _store is None:
        _store = Retriever.from_data()
    return _store


def get_answer(
    message: str,
    store=None,  # anything with .search(question, k): a Retriever or a VectorStore
    llm: Generator = generate,
    report_text: str = "",
) -> dict:
    """Answer a question with RAG, and with the user's report if they uploaded one.

    Returns:
        A dict with:
          - "answer":  text shown to the user
          - "sources": names of the files the answer came from
    """
    try:
        store = store or get_store()
        hits = [(c, s) for c, s in store.search(message, k=TOP_K) if s >= MIN_SCORE]
    except (FileNotFoundError, ValueError) as error:
        if not report_text:
            return {"answer": f"Setup problem: {error}\n\n{DISCLAIMER}", "sources": []}
        hits = []  # we can still answer from the report alone

    if not hits and not report_text:
        return {
            "answer": "I couldn't find that in my medical sources. Try asking about a "
                      "health condition or test by name, like asthma, leukemia or a "
                      f"blood count test.\n\n{DISCLAIMER}",
            "sources": [],
        }

    context = "\n\n".join(f"[{chunk.source}]\n{chunk.text}" for chunk, _ in hits)
    sources = sorted({chunk.source for chunk, _ in hits})

    if report_text:
        prompt = REPORT_PROMPT.format(
            report=report_text, context=context or "(none)", question=message
        )
        sources = ["your report"] + sources
    else:
        prompt = PROMPT.format(context=context, question=message)

    answer = llm(prompt)
    return {"answer": f"{answer}\n\n{DISCLAIMER}", "sources": sources}


def summarize_report(report_text: str, llm: Generator = generate) -> str:
    """Give a short, simple summary of an uploaded report."""
    summary = llm(SUMMARY_PROMPT.format(report=report_text))
    return f"{summary}\n\n{DISCLAIMER}"
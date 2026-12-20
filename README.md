# Medical Chatbot (RAG) — work in progress

A chatbot that answers general health questions from a trusted medical source using
Retrieval-Augmented Generation (RAG). Built with Flask, LangChain and a vector database.

> General health information only — not medical advice.

## Progress
- [x] Day 1 — Flask app, chat UI, JSON API, tests
- [x] Day 2 — Load and chunk medical documents
- [*] Day 3 — RAG pipeline (embeddings + vector store + LLM)
- [x] Day 5: upload a PDF medical report, get a simple summary and ask questions about it (sample in samples/)
- [x] Knowledge base covers every MedlinePlus health topic, with hybrid search (keyword + embeddings)
- [ ] Day 4 — Docker, CI (GitHub Actions), live deployment
- [ ] Day 5 — Demo video and final README

## Knowledge base: every MedlinePlus health topic
The bot answers from the English health-topic summaries of
[MedlinePlus](https://medlineplus.gov/), the U.S. National Library of Medicine's
consumer health site: 1,017 topics (December 2026) covering diseases, conditions, tests and
wellness (for example leukemia, asthma, diabetes, migraine, kidney tests, vitamin D).
Each topic is one file in `data/`.

- **Refresh the topics:** on GitHub, open *Actions* -> *Update MedlinePlus data* -> *Run workflow*.
  It runs `python scripts/download_data.py`, which downloads NLM's free XML file of all
  topics, then runs the tests and commits the new `data/` files. Render redeploys by itself.
- **How search works (`src/retriever.py`):**
  1. Keyword search (BM25, `src/keyword_search.py`) scans every chunk of every topic and
     picks the 20 that best match the question's words.
  2. Gemini embeddings (`gemini-embedding-001`) rank those 20 by meaning, and the best 4 go
     to the chat model with the question.
  Each chunk is embedded only when it first comes up, then kept in memory.
- **Optional:** `python -m src.vector_store` (needs `GOOGLE_API_KEY` in `.env`) embeds every
  chunk ahead of time into `vectorstore/embeddings.npz`. Commit that file and the live app
  makes no embedding calls for chunks, only for questions.

## Run locally
```bash
python -m venv venv
# Windows: venv\Scripts\activate    Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
python app.py               # open http://localhost:5000
pytest -q                   # run tests
```

## Project structure
```
app.py              Flask routes (/, /health, /api/chat, /api/report)
src/chat.py         Chatbot logic: retrieval + Gemini answer
src/retriever.py    Hybrid search over every topic (keywords, then embeddings)
src/keyword_search.py  BM25 keyword search
src/vector_store.py Gemini embeddings and the optional precomputed embeddings file
src/ingest.py       Load and chunk the files in data/
src/report.py       Read an uploaded PDF report
scripts/download_data.py  Download all MedlinePlus health topics into data/
data/               One text file per MedlinePlus health topic
templates/          HTML page
static/             CSS + JavaScript (calls /api/chat)
tests/              pytest tests
```

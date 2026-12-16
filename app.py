"""
Medical Chatbot - Flask entry point.

Day 1: chat page + JSON API.
Day 3: src/chat.py became real RAG (Gemini + vector store).
Day 5: users can upload a PDF medical report and ask about it.
"""

import os

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from src.chat import get_answer, summarize_report
from src.report import MAX_REPORT_CHARS, ReportError, extract_report_text

# Read settings from a .env file (if present) into environment variables.
load_dotenv()

MAX_MESSAGE_LENGTH = 1000           # protect the app from huge inputs
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB is plenty for a PDF report


def create_app() -> Flask:
    """Application factory: builds and returns the Flask app.

    Using a factory (instead of a global app) makes testing easier:
    each test can create a fresh app.
    """
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    @app.get("/")
    def home():
        """Serve the chat page."""
        return render_template("index.html")

    @app.get("/health")
    def health():
        """Simple check used by hosting platforms."""
        return jsonify(status="ok")

    @app.post("/api/chat")
    def chat():
        """Receive a user message as JSON and return the bot's answer.

        Request body:  {"message": "What is diabetes?", "report_text": "..." (optional)}
        Response body: {"answer": "...", "sources": [...]}
        """
        data = request.get_json(silent=True) or {}
        message = str(data.get("message", "")).strip()
        report_text = str(data.get("report_text", "")).strip()[:MAX_REPORT_CHARS]

        # Input validation: never trust what the browser sends.
        if not message:
            return jsonify(error="Message cannot be empty."), 400
        if len(message) > MAX_MESSAGE_LENGTH:
            return jsonify(
                error=f"Message is too long (max {MAX_MESSAGE_LENGTH} characters)."
            ), 400

        result = get_answer(message, report_text=report_text)
        return jsonify(result)

    @app.post("/api/report")
    def upload_report():
        """Receive a PDF report, read its text and return a short summary.

        Form field:    report = the PDF file
        Response body: {"report_text": "...", "summary": "..."}
        The browser keeps report_text and sends it back with each question.
        """
        file = request.files.get("report")
        if file is None or not file.filename:
            return jsonify(error="Please choose a PDF file."), 400
        if not file.filename.lower().endswith(".pdf"):
            return jsonify(error="Only PDF files are supported."), 400

        try:
            report_text = extract_report_text(file.stream)
        except ReportError as error:
            return jsonify(error=str(error)), 400

        summary = summarize_report(report_text)
        return jsonify(report_text=report_text, summary=summary)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="File is too large (max 5 MB)."), 413

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
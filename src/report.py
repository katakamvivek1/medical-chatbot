"""
Reads an uploaded medical report (PDF) and returns its text.

Day 5 (option B): the user uploads a report, we pull the text out of
the PDF, and the chatbot uses that text when answering questions.
"""

import re

from pypdf import PdfReader

MAX_REPORT_CHARS = 15000  # enough for a normal lab report, keeps prompts small


class ReportError(ValueError):
    """A problem with the uploaded file that we can explain to the user."""


def extract_report_text(file) -> str:
    """Return the text of a PDF file (a path or a file-like object)."""
    try:
        reader = PdfReader(file)
    except Exception:
        raise ReportError("This file could not be read as a PDF.")

    if reader.is_encrypted:
        raise ReportError("This PDF is password-protected. Please upload an unlocked copy.")

    pages = [(page.extract_text() or "") for page in reader.pages]
    text = "\n".join(pages)
    text = re.sub(r"[ \t]+", " ", text)        # squeeze repeated spaces
    text = re.sub(r"\n\s*\n+", "\n", text)      # drop empty lines
    text = text.strip()

    if len(text) < 20:
        raise ReportError(
            "I couldn't find any text in this PDF. It may be a scanned photo; "
            "please upload a PDF with selectable text."
        )
    return text[:MAX_REPORT_CHARS]
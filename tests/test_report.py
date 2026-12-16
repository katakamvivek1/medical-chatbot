"""Tests for the report upload (Day 5). No Gemini calls: the LLM is faked."""

import io

import app as app_module
from app import create_app
from src.chat import get_answer, summarize_report
from src.report import ReportError, extract_report_text


def make_pdf(text: str) -> bytes:
    """Build a tiny one-page PDF containing `text` (no extra libraries needed)."""
    stream = f"BT /F1 12 Tf 50 750 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        pdf += f"{offset:010d} 00000 n \n".encode()
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return pdf


REPORT = "Hemoglobin 10.2 g/dL (normal range 13.0 - 17.0)"


class EmptyStore:
    def search(self, query, k=4):
        return []


def test_extract_report_text_reads_pdf():
    text = extract_report_text(io.BytesIO(make_pdf(REPORT)))
    assert "Hemoglobin 10.2" in text


def test_extract_report_text_rejects_non_pdf():
    try:
        extract_report_text(io.BytesIO(b"this is not a pdf"))
    except ReportError:
        return
    raise AssertionError("expected ReportError")


def test_get_answer_uses_report_even_without_matches():
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return "Your hemoglobin is below the normal range."

    result = get_answer("Is my hemoglobin normal?", store=EmptyStore(),
                        llm=fake_llm, report_text=REPORT)
    assert "Hemoglobin 10.2" in prompts[0]
    assert "below the normal range" in result["answer"]
    assert result["sources"] == ["your report"]


def test_summarize_report_adds_disclaimer():
    summary = summarize_report(REPORT, llm=lambda prompt: "- Hemoglobin is low")
    assert "Hemoglobin is low" in summary
    assert "not medical advice" in summary


def test_upload_report_endpoint(monkeypatch):
    monkeypatch.setattr(app_module, "summarize_report", lambda text: "Fake summary")
    client = create_app().test_client()
    res = client.post(
        "/api/report",
        data={"report": (io.BytesIO(make_pdf(REPORT)), "report.pdf")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert "Hemoglobin 10.2" in data["report_text"]
    assert data["summary"] == "Fake summary"


def test_upload_report_rejects_other_files():
    client = create_app().test_client()
    res = client.post(
        "/api/report",
        data={"report": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
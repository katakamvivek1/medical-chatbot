"""
Creates samples/sample_blood_report.pdf: a made-up blood test report
for trying the upload feature. The patient and values are fictional.

Run:  python scripts/make_sample_report.py
"""

from pathlib import Path

LINES = [
    "City Diagnostics Lab - Complete Blood Count (SAMPLE REPORT)",
    "Patient: Sample Patient    Age: 30    Sex: Male    Date: 16-12-2026",
    "",
    "Test                      Result        Normal range",
    "Hemoglobin                10.2 g/dL     13.0 - 17.0 g/dL",
    "Red blood cell count      4.1 million/uL 4.5 - 5.9 million/uL",
    "White blood cell count    7,800 /uL     4,000 - 11,000 /uL",
    "Platelet count            2.5 lakh/uL   1.5 - 4.5 lakh/uL",
    "Fasting blood sugar       132 mg/dL     70 - 100 mg/dL",
    "HbA1c                     6.9 %         below 5.7 %",
    "TSH                       2.1 mIU/L     0.4 - 4.0 mIU/L",
    "",
    "This is a fictional sample report for testing only.",
]


def make_pdf(lines: list[str]) -> bytes:
    """Build a simple one-page PDF with one line of text per row."""
    commands = ["BT", "/F1 11 Tf", "40 800 Td", "14 TL"]
    for line in lines:
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        commands.append(f"({safe}) Tj T*")
    commands.append("ET")
    stream = "\n".join(commands).encode()

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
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


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "samples" / "sample_blood_report.pdf"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(make_pdf(LINES))
    print(f"Saved {out}")
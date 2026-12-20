"""
Download every MedlinePlus health topic into data/ (one .txt file per topic).

MedlinePlus is run by the US National Library of Medicine (NLM).
NLM publishes all its health topics as one free XML file, updated
Tuesday to Saturday and listed on https://medlineplus.gov/xml.html.
So there is no scraping and no API key: we read that list, take the
newest file, and save the English summary of each topic.

Run it (from the project folder):  python scripts/download_data.py
On GitHub it runs from the "Update MedlinePlus data" workflow.
"""

import html
import re
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
XML_PAGE = "https://medlineplus.gov/xml.html"
XML_BASE = "https://medlineplus.gov/xml/"
USER_AGENT = "medical-chatbot-student-project"
SOURCE_LINE = "Source: MedlinePlus, U.S. National Library of Medicine"
MIN_TOPICS = 500  # fewer than this means the download went wrong, so keep the old data

# MedlinePlus sends this table with its cells already stuck together, so row
# breaks can't be worked out from the text. The values below are unchanged.
FLAT_BLOOD_PRESSURE_TABLE = (
    "Blood Pressure CategorySystolic Blood PressureDiastolic Blood Pressure"
    "NormalLess than 120andLess than 80"
    "Elevated120 - 129andLess than 80"
    "High Blood Pressure Stage 1130 - 139or80 - 89"
    "High Blood Pressure Stage 2140 or higheror90 or higher"
    "Hypertensive Crisis (dangerously high blood pressure - seek medical care right away)"
    "Higher than 180andHigher than 120"
)
BLOOD_PRESSURE_TABLE = """Blood pressure categories:
- Normal: systolic less than 120 and diastolic less than 80
- Elevated: systolic 120 - 129 and diastolic less than 80
- High Blood Pressure Stage 1: systolic 130 - 139 or diastolic 80 - 89
- High Blood Pressure Stage 2: systolic 140 or higher or diastolic 90 or higher
- Hypertensive Crisis (dangerously high blood pressure - seek medical care right away): systolic higher than 180 and diastolic higher than 120"""


def table_to_text(match: re.Match) -> str:
    """Turn an HTML table into one line per row: "Normal | Less than 120 | and | Less than 80"."""
    rows = []
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", match.group(0), flags=re.S | re.I):
        cells = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, flags=re.S | re.I)
        cells = [" ".join(re.sub(r"<[^>]+>", " ", c).split()) for c in cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n\n" + "\n".join(rows) + "\n\n"


def html_to_text(raw: str) -> str:
    """Turn the HTML summary into plain text with line breaks."""
    text = re.sub(r"<table\b.*?</table>", table_to_text, raw, flags=re.S | re.I)
    # Headings arrive as bare text right before <p>, so <p> needs a break too.
    text = re.sub(r"</?p\b[^>]*>|<br\s*/?>|</h\d>|</?[uo]l\b[^>]*>", "\n\n", text)
    text = re.sub(r"<li>", "\n- ", text)
    text = re.sub(r"<[^>]+>", "", text)          # remove remaining tags
    text = html.unescape(text)                   # &amp; -> &
    text = text.replace(FLAT_BLOOD_PRESSURE_TABLE, BLOOD_PRESSURE_TABLE)
    text = "\n".join(line.strip() for line in text.split("\n"))  # no stray spaces
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def latest_xml_url(page_html: str) -> str:
    """Find the newest full health-topics file named on the MedlinePlus XML page.

    The files are called mplus_topics_YYYY-MM-DD.xml, so the newest date wins.
    """
    dates = re.findall(r"mplus_topics_(\d{4}-\d{2}-\d{2})\.xml", page_html)
    if not dates:
        raise ValueError("No health-topics XML file is listed on the MedlinePlus page")
    return f"{XML_BASE}mplus_topics_{max(dates)}.xml"


def parse_topics(xml_file) -> list[dict]:
    """Read the XML file (a path or an open file) and return the English topics.

    Each topic is {"title", "url", "also_called", "summary"}.
    iterparse reads one topic at a time, so the big file never sits in memory.
    """
    topics = []
    for _, elem in ET.iterparse(xml_file, events=("end",)):
        if elem.tag != "health-topic":
            continue
        if elem.get("language") == "English":
            title = elem.get("title", "").strip()
            # also-called = other names; see-reference = names that point here
            names = {e.text.strip() for e in elem
                     if e.tag in ("also-called", "see-reference") and e.text}
            summary = html_to_text(elem.findtext("full-summary") or "")
            if title and summary:
                topics.append({
                    "title": title,
                    "url": elem.get("url", ""),
                    "also_called": sorted(names - {title}),
                    "summary": summary,
                })
        elem.clear()  # free the memory used by this topic
    return topics


def file_name(title: str) -> str:
    """'High Blood Pressure' -> 'high-blood-pressure.txt'"""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") + ".txt"


def topic_text(topic: dict) -> str:
    """The text saved for one topic: title, source, link, other names, summary."""
    lines = [topic["title"], SOURCE_LINE, f"URL: {topic['url']}"]
    if topic["also_called"]:
        lines.append("Also called: " + ", ".join(topic["also_called"]))
    return "\n".join(lines) + f"\n\n{topic['summary']}\n"


def save_topics(topics: list[dict], data_dir: Path = DATA_DIR) -> int:
    """Write one file per topic and delete MedlinePlus files for topics that are gone.

    Files you added yourself (PDFs, your own .txt) are left alone.
    Returns how many topic files were written.
    """
    data_dir.mkdir(exist_ok=True)
    written = set()
    for topic in topics:
        name = file_name(topic["title"])
        if name in written:  # two titles that make the same file name
            continue
        (data_dir / name).write_text(topic_text(topic), encoding="utf-8")
        written.add(name)

    for path in data_dir.glob("*.txt"):
        if path.name not in written and SOURCE_LINE in path.read_text(encoding="utf-8")[:300]:
            path.unlink()
    return len(written)


def main() -> None:
    request = urllib.request.Request(XML_PAGE, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        url = latest_xml_url(response.read().decode("utf-8", errors="ignore"))

    print(f"Downloading {url} ...")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with tempfile.TemporaryFile() as xml_file:
        with urllib.request.urlopen(request, timeout=300) as response:
            shutil.copyfileobj(response, xml_file)
        xml_file.seek(0)
        topics = parse_topics(xml_file)

    if len(topics) < MIN_TOPICS:
        raise SystemExit(f"Only {len(topics)} topics found, so data/ was not changed.")
    count = save_topics(topics)
    print(f"Saved {count} health topics to {DATA_DIR}")


if __name__ == "__main__":
    main()

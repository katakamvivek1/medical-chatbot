"""Tests for turning MedlinePlus HTML summaries into plain text."""

from scripts.download_data import (
    BLOOD_PRESSURE_TABLE,
    FLAT_BLOOD_PRESSURE_TABLE,
    html_to_text,
)


def test_heading_without_tags_is_separated_from_next_paragraph():
    raw = "<p>Intro.</p>How is it diagnosed?<p>With a blood test.</p>"
    assert html_to_text(raw) == "Intro.\n\nHow is it diagnosed?\n\nWith a blood test."


def test_text_after_a_list_starts_on_its_own_line():
    raw = "<ul><li>Ulcers</li><li>Pregnancy</li></ul>Anemia can make you tired."
    assert html_to_text(raw) == "- Ulcers\n- Pregnancy\n\nAnemia can make you tired."


def test_flat_blood_pressure_table_becomes_readable_rows():
    raw = f"<p>Before.</p>{FLAT_BLOOD_PRESSURE_TABLE}<p>After.</p>"
    assert html_to_text(raw) == f"Before.\n\n{BLOOD_PRESSURE_TABLE}\n\nAfter."


# --- Downloading every topic from the MedlinePlus XML file ---

import io

from scripts.download_data import (
    SOURCE_LINE,
    file_name,
    latest_xml_url,
    parse_topics,
    save_topics,
)

SAMPLE_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<health-topics total="3" date-generated="12/19/2026">
  <health-topic title="Leukemia" url="https://medlineplus.gov/leukemia.html" language="English">
    <also-called>Blood cancer</also-called>
    <see-reference>Leukaemia</see-reference>
    <full-summary>&lt;p&gt;Leukemia is cancer of the white blood cells.&lt;/p&gt;</full-summary>
    <group>Cancers</group>
  </health-topic>
  <health-topic title="Leucemia" url="https://medlineplus.gov/spanish/leukemia.html" language="Spanish">
    <full-summary>&lt;p&gt;La leucemia es un cancer.&lt;/p&gt;</full-summary>
  </health-topic>
  <health-topic title="Empty Topic" url="https://medlineplus.gov/empty.html" language="English">
  </health-topic>
</health-topics>"""


def test_latest_xml_url_picks_the_newest_full_file():
    page = (
        '<a href="https://medlineplus.gov/xml/mplus_topics_2026-12-18.xml">old</a>'
        '<a href="https://medlineplus.gov/xml/mplus_topics_2026-12-19.xml">new</a>'
        '<a href="https://medlineplus.gov/xml/mplus_topics_compressed_2026-12-20.zip">zip</a>'
    )
    assert latest_xml_url(page) == "https://medlineplus.gov/xml/mplus_topics_2026-12-19.xml"


def test_parse_topics_keeps_english_topics_with_a_summary():
    topics = parse_topics(io.BytesIO(SAMPLE_XML))
    assert [t["title"] for t in topics] == ["Leukemia"]
    assert topics[0]["also_called"] == ["Blood cancer", "Leukaemia"]
    assert topics[0]["summary"] == "Leukemia is cancer of the white blood cells."


def test_save_topics_writes_files_and_removes_only_old_medlineplus_files(tmp_path):
    (tmp_path / "old-topic.txt").write_text(f"Old Topic\n{SOURCE_LINE}\n\nGone now.")
    (tmp_path / "my-notes.txt").write_text("My own notes, not from MedlinePlus.")

    count = save_topics(parse_topics(io.BytesIO(SAMPLE_XML)), tmp_path)

    assert count == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["leukemia.txt", "my-notes.txt"]
    text = (tmp_path / "leukemia.txt").read_text()
    assert text.startswith("Leukemia\n" + SOURCE_LINE)
    assert "Also called: Blood cancer, Leukaemia" in text


def test_file_name_is_safe_for_any_title():
    assert file_name("Alzheimer's Disease") == "alzheimer-s-disease.txt"


def test_tables_become_one_line_per_row():
    raw = (
        "<p>Categories:</p><table>\n <tr>\n  <th>\n Category\n </th><th> Systolic </th></tr>\n"
        " <tr><td>\n Normal\n</td>\n<td> Less than 120 </td></tr>\n</table><p>After.</p>"
    )
    assert html_to_text(raw) == (
        "Categories:\n\nCategory | Systolic\nNormal | Less than 120\n\nAfter."
    )

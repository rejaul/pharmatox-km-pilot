from datetime import date
from pathlib import Path

from pharmtox_km.ingestion.minute_capture import parse_date, parse_minutes, persist_minutes

TEXT = Path("tests/fixtures/synthetic_minutes.txt").read_text(encoding="utf-8")


def test_header_fields_and_attendees():
    pm = parse_minutes(TEXT)
    assert pm.title.startswith("Type B Pre-NDA Meeting")
    assert pm.meeting_date == date(2025, 3, 4)
    assert pm.meeting_type.lower().startswith("type b")
    assert {"John Roe", "Alex Kim", "Pat Lee", "Sam Chu"} <= set(pm.attendees)


def test_decisions_and_action_items_with_offsets():
    pm = parse_minutes(TEXT)
    dec = [d.text for d in pm.decisions]
    assert any("26-week monkey study is adequate" in d for d in dec)
    assert "No additional carcinogenicity study is required." in dec
    assert any(d.startswith("Labeling Section 13") for d in dec)
    acts = {a.owner: a for a in pm.action_items}
    assert acts["Pat Lee"].due_date == date(2025, 4, 15)
    assert acts["jdoe"].due_date == date(2025, 3, 20)
    assert acts["Alex Kim"].due_date is None and acts["Alex Kim"].due_text == "the next meeting"
    assert acts["Kim"].due_date == date(2025, 4, 30)
    for item in pm.decisions + pm.action_items:
        assert TEXT[item.start_char:item.end_char] == item.text


def test_date_formats():
    assert parse_date("due 2025-01-02")[0] == date(2025, 1, 2)
    assert parse_date("by 1/2/2025")[0] == date(2025, 1, 2)
    assert parse_date("Sept 3, 2024")[0] == date(2024, 9, 3)
    assert parse_date("3 Sep 2024")[0] == date(2024, 9, 3)
    assert parse_date("no date here") == (None, "")


def test_transcript_style_sentences():
    t = "Dr. Lee said the data look fine. The committee voted to approve the label. Smith to send the TK tables by June 1, 2025."
    pm = parse_minutes(t)
    assert [d.text for d in pm.decisions] == ["The committee voted to approve the label."]
    assert pm.action_items[0].owner == "Smith" and pm.action_items[0].due_date == date(2025, 6, 1)


def test_persist_minutes_spans(session):
    mm = persist_minutes(session, TEXT, application_number="NDA900002")
    session.commit()
    assert mm.application.application_number == "NDA900002"
    assert len(mm.decisions) == 3 and len(mm.action_items) == 4
    for a in mm.action_items:
        sp = a.source_span
        assert TEXT[sp.start_char:sp.end_char] == sp.text == a.description
    assert mm.document.full_text == TEXT

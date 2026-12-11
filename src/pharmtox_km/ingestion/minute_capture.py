"""Rule-based capture of meeting notes / transcripts into attendees, decisions and action items.

Every decision and action item keeps exact ``(start_char, end_char)`` offsets into the raw
text, so it can be stored as a :class:`~pharmtox_km.db.models.SourceSpan`.

Recognised conventions (case-insensitive)
-----------------------------------------
* Attendees: ``Attendees:`` / ``Participants:`` / ``Present:`` / ``FDA Attendees:`` / ``Sponsor Attendees:``
  followed by a comma/semicolon list on the same line and/or bulleted lines below.
* Decisions: lines prefixed ``Decision:``, ``Agreed:``, ``Agreement:``, ``Resolved:``, ``Outcome:``,
  ``Conclusion:``, ``Recommendation:``; bullets under a ``Decisions``/``Agreements`` heading; and sentences
  such as "The committee agreed/decided/concluded/recommended/voted ...".
* Action items: lines prefixed ``Action:``, ``Action item:``, ``AI:``, ``TODO:``, ``Follow-up:``;
  bullets under an ``Action Items``/``Follow-up`` heading; and "<Name> to <verb> ... by <date>" sentences.
  Owners come from ``Owner: X``, ``assigned to X``, ``@X``, ``(X)``, ``X to <verb>`` or ``X will <verb>``.
  Due dates come from ``by``/``due``/``no later than``/``before`` + an absolute date.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date

_MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
                "october", "november", "december"]
MONTHS = {m[:3]: i for i, m in enumerate(_MONTH_NAMES, start=1)}

_MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
DATE_PATTERNS = [
    re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),  # ISO 2025-04-15
    re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"),  # US 04/15/2025
    re.compile(rf"\b({_MON})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I),  # April 15, 2025
    re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MON})\s+(\d{{4}})\b", re.I),  # 15 April 2025
]


def parse_date(text: str) -> tuple[date | None, str]:
    """Return the first absolute date in ``text`` and the matched string."""
    best = None
    for k, pat in enumerate(DATE_PATTERNS):
        m = pat.search(text)
        if m and (best is None or m.start() < best[1].start()):
            best = (k, m)
    if best is None:
        return None, ""
    k, m = best
    try:
        if k == 0:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        elif k == 1:
            d = date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
        elif k == 2:
            d = date(int(m.group(3)), MONTHS[m.group(1).lower()[:3]], int(m.group(2)))
        else:
            d = date(int(m.group(3)), MONTHS[m.group(2).lower()[:3]], int(m.group(1)))
    except (ValueError, KeyError):
        return None, m.group(0)
    return d, m.group(0)


@dataclass
class ParsedItem:
    text: str
    start_char: int
    end_char: int


@dataclass
class ParsedActionItem(ParsedItem):
    owner: str = ""
    due_date: date | None = None
    due_text: str = ""


@dataclass
class ParsedMinutes:
    title: str = ""
    meeting_date: date | None = None
    meeting_type: str = ""
    attendees: list[str] = field(default_factory=list)
    decisions: list[ParsedItem] = field(default_factory=list)
    action_items: list[ParsedActionItem] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "meeting_date": self.meeting_date.isoformat() if self.meeting_date else None,
            "meeting_type": self.meeting_type,
            "attendees": self.attendees,
            "decisions": [dict(d.__dict__) for d in self.decisions],
            "action_items": [{**a.__dict__, "due_date": a.due_date.isoformat() if a.due_date else None}
                             for a in self.action_items],
        }


_ATTENDEE_HDR = re.compile(r"^\s*(?:[A-Za-z]+\s+)?(attendees|participants|present|attendance|in attendance)\s*:\s*(.*)$", re.I)
_DECISION_HDR = re.compile(r"^\s*#*\s*(decisions?|agreements?|key decisions|outcomes?|conclusions?)\s*:?\s*$", re.I)
_ACTION_HDR = re.compile(r"^\s*#*\s*(action items?|actions|follow[- ]?ups?|next steps|to-?dos?)\s*:?\s*$", re.I)
_OTHER_HDR = re.compile(r"^\s*#*\s*[A-Z][A-Za-z /&-]{2,60}:\s*$")
_DECISION_PREFIX = re.compile(r"^\s*(?:[-*\u2022]\s*)?(decision|agreed|agreement|resolved|outcome|conclusion|recommendation)\s*[:\-]\s*", re.I)
_ACTION_PREFIX = re.compile(r"^\s*(?:[-*\u2022]\s*)?(action items?|action|ai|todo|to-do|follow[- ]?up)\s*(?:\d+)?\s*[:\-]\s*", re.I)
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)]|\[[ xX]?\])\s+")
_DECISION_SENT = re.compile(r"\b(?:the\s+)?(?:committee|panel|team|division|agency|fda|review team|group)\s+(?:agreed|decided|concluded|recommended|voted|determined)\b", re.I)
_TITLE = re.compile(r"^\s*(?:title|meeting|subject)\s*:\s*(.+)$", re.I)
_DATE_LINE = re.compile(r"^\s*(?:date|meeting date)\s*:\s*(.+)$", re.I)
_TYPE = re.compile(r"\b(type\s*[abc]\b|pre-?ind|end[- ]of[- ]phase\s*\d|eop\d|advisory committee|pre-?nda|pre-?bla|teleconference)", re.I)

_NAME = r"[A-Z][\w.'\-]*(?:\s+[A-Z][\w.'\-]*){0,3}"
_OWNER_PATTERNS = [
    re.compile(rf"\b(?i:owners?)\s*[:=]\s*({_NAME})"),
    re.compile(rf"\b(?i:assigned\s+to)\s+({_NAME})"),
    re.compile(r"@([A-Za-z][\w.\-]*)"),
    re.compile(rf"\(\s*({_NAME})\s*\)"),
    re.compile(rf"^\s*({_NAME})\s+(?:to|will|shall|should)\s+[a-z]"),
]
_OWNER_STOP = {"The", "This", "That", "It", "We", "They", "Action", "Decision", "All", "Due", "By", "Owner"}
_DUE = re.compile(r"\b(?:by|due(?:\s+(?:date|on|by))?|no later than|nlt|before|deadline)\s*[:\-]?\s*", re.I)


def _strip_prefixes(line: str, start: int) -> tuple[str, int]:
    for pat in (_ACTION_PREFIX, _DECISION_PREFIX, _BULLET):
        m = pat.match(line)
        if m:
            line, start = line[m.end():], start + m.end()
    stripped = line.rstrip()
    lead = len(stripped) - len(stripped.lstrip())
    return stripped.lstrip(), start + lead


def _extract_owner(text: str) -> str:
    for pat in _OWNER_PATTERNS:
        m = pat.search(text)
        if m:
            cand = m.group(1).strip().rstrip(".,;")
            if cand and cand not in _OWNER_STOP and not parse_date(cand)[1]:
                return cand
    return ""


def _extract_due(text: str) -> tuple[date | None, str]:
    for m in _DUE.finditer(text):
        tail = text[m.end():m.end() + 40]
        d, s = parse_date(tail)
        if s and tail.startswith(s):
            return d, s
    m = re.search(r"\b(?:by|due|before)\s+((?:the\s+)?(?:next|end of|eod|eow|cob|close of)\b[^.;,()]*)", text, re.I)
    if m:
        return None, m.group(1).strip()
    return None, ""


def _lines_with_offsets(text: str):
    pos = 0
    for line in text.splitlines(keepends=True):
        yield line.rstrip("\r\n"), pos
        pos += len(line)


def _split_names(s: str) -> list[str]:
    out = []
    for p in re.split(r"[;,]|\band\b", s):
        p = _BULLET.sub("", p).strip().strip(".")
        if p:
            out.append(p)
    return out


_ACTION_SENT = re.compile(rf"^{_NAME}\s+(?:to|will)\s+[a-z]\w+.*\b(?:by|due|before|no later than)\b")


def parse_minutes(text: str) -> ParsedMinutes:
    """Parse meeting notes/transcript text. All item offsets index ``text`` exactly."""
    pm = ParsedMinutes()
    section = None
    seen_dec: set[tuple[int, int]] = set()
    seen_act: set[tuple[int, int]] = set()

    def add_action(body: str, s0: int):
        s1 = s0 + len(body)
        if (s0, s1) in seen_act:
            return
        seen_act.add((s0, s1))
        due_date, due_text = _extract_due(body)
        pm.action_items.append(ParsedActionItem(text=body, start_char=s0, end_char=s1, owner=_extract_owner(body),
                                                due_date=due_date, due_text=due_text))

    def add_decision(body: str, s0: int):
        s1 = s0 + len(body)
        if (s0, s1) not in seen_dec:
            seen_dec.add((s0, s1))
            pm.decisions.append(ParsedItem(text=body, start_char=s0, end_char=s1))

    for line, off in _lines_with_offsets(text):
        if not line.strip():
            if section == "attendees":
                section = None
            continue
        if not pm.title:
            m = _TITLE.match(line)
            if m:
                pm.title = m.group(1).strip()
        m = _DATE_LINE.match(line)
        if m and pm.meeting_date is None:
            pm.meeting_date, _ = parse_date(m.group(1))
            continue
        if not pm.meeting_type:
            m = _TYPE.search(line)
            if m:
                pm.meeting_type = m.group(1).strip()
        m = _ATTENDEE_HDR.match(line)
        if m:
            section = "attendees"
            pm.attendees.extend(_split_names(m.group(2)))
            continue
        if _DECISION_HDR.match(line):
            section = "decisions"
            continue
        if _ACTION_HDR.match(line):
            section = "actions"
            continue
        is_bullet = bool(_BULLET.match(line))
        explicit_action = bool(_ACTION_PREFIX.match(line))
        explicit_decision = bool(_DECISION_PREFIX.match(line))
        if _OTHER_HDR.match(line) and not (is_bullet or explicit_action or explicit_decision):
            section = None
            continue
        if section == "attendees":
            if is_bullet or "," in line or len(line.split()) <= 6:
                pm.attendees.extend(_split_names(line))
                continue
            section = None
        body, start = _strip_prefixes(line, off)
        if not body:
            continue
        if explicit_action or (section == "actions" and not explicit_decision):
            add_action(body, start)
            continue
        if explicit_decision or section == "decisions":
            add_decision(body, start)
            continue
        for sm in re.finditer(r"[^.!?]+[.!?]?", body):  # free-text transcript sentences
            sent = sm.group(0)
            stext = sent.strip()
            if not stext:
                continue
            s0 = start + sm.start() + (len(sent) - len(sent.lstrip()))
            if _DECISION_SENT.search(stext):
                add_decision(stext, s0)
            elif _ACTION_SENT.match(stext):
                add_action(stext, s0)
    seen: set[str] = set()
    pm.attendees = [a for a in pm.attendees if not (a.lower() in seen or seen.add(a.lower()))]
    if pm.meeting_date is None:
        pm.meeting_date, _ = parse_date(text[:400])
    return pm


def persist_minutes(session, raw_text: str, parsed: ParsedMinutes | None = None, application_number: str | None = None,
                    title: str = "", meeting_date: date | None = None, doc_id: str | None = None):
    """Store parsed minutes: a ``ReviewDocument`` (source_kind='minutes') holding the raw text and a
    ``MeetingMinute`` with decisions/action items, each linked to its ``SourceSpan``."""
    import hashlib

    from sqlalchemy import select

    from ..db.models import Application, MeetingMinute, MinuteActionItem, MinuteDecision, ReviewDocument, SourceSpan
    from .pdf_provenance import extract_text_document

    parsed = parsed or parse_minutes(raw_text)
    app = None
    if application_number:
        app = session.scalar(select(Application).where(Application.application_number == application_number))
        if app is None:
            app = Application(application_number=application_number)
            session.add(app)
            session.flush()
    sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    doc_id = doc_id or f"minutes_{sha[:16]}"
    doc = extract_text_document(raw_text, doc_id, source_kind="minutes")
    rd = session.scalar(select(ReviewDocument).where(ReviewDocument.doc_id == doc_id))
    if rd is None:
        rd = ReviewDocument(doc_id=doc_id, application=app, doc_type="meeting_minutes", title=title or parsed.title or doc_id,
                            source_kind="minutes", sha256=sha, n_pages=1, page_offsets_json=json.dumps(doc.page_offsets()),
                            full_text=raw_text)
        session.add(rd)
        session.flush()

    def _span(item: ParsedItem) -> SourceSpan:
        sp = SourceSpan(document_id=rd.id, doc_id=doc_id, span_kind="minute_item", page_number=1,
                        start_char=item.start_char, end_char=item.end_char, page_start_char=item.start_char,
                        page_end_char=item.end_char, text=raw_text[item.start_char:item.end_char])
        session.add(sp)
        return sp

    mm = MeetingMinute(application=app, document_id=rd.id, title=title or parsed.title, meeting_type=parsed.meeting_type,
                       meeting_date=meeting_date or parsed.meeting_date, attendees_json=json.dumps(parsed.attendees),
                       raw_text=raw_text)
    session.add(mm)
    for d in parsed.decisions:
        mm.decisions.append(MinuteDecision(text=d.text, source_span=_span(d)))
    for a in parsed.action_items:
        mm.action_items.append(MinuteActionItem(description=a.text, owner=a.owner, due_date=a.due_date,
                                                due_text=a.due_text, source_span=_span(a)))
    session.flush()
    return mm


def minute_to_dict(mm) -> dict:
    def _off(obj):
        sp = obj.source_span
        return (sp.start_char, sp.end_char) if sp is not None else (None, None)

    return {
        "id": mm.id,
        "application_number": mm.application.application_number if mm.application else None,
        "title": mm.title,
        "meeting_type": mm.meeting_type,
        "meeting_date": mm.meeting_date.isoformat() if mm.meeting_date else None,
        "attendees": mm.attendees,
        "decisions": [{"id": d.id, "text": d.text, "start_char": _off(d)[0], "end_char": _off(d)[1]} for d in mm.decisions],
        "action_items": [{"id": a.id, "description": a.description, "owner": a.owner,
                          "due_date": a.due_date.isoformat() if a.due_date else None, "due_text": a.due_text,
                          "status": a.status, "start_char": _off(a)[0], "end_char": _off(a)[1]} for a in mm.action_items],
    }

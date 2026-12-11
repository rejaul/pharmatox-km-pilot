"""Deterministic numeric, unit, species, study-ID, quote and citation verifier.

Every extracted claim is checked against the *cited* source span text. A claim that cannot be
grounded is flagged ``UNVERIFIED``; the Unsupported Claim Rate (UCR) is
``flagged claims / checked claims``.

Public API (backwards compatible)
---------------------------------
``verify_finding_against_span(finding, source_text) -> AuditReport`` (flag strings ``"<field>:<value>"``)

Extensions
----------
* dose-role cue check (``CHECK_ROLE``, v0.2.0; :func:`role_supported`)
* strict unit grounding (``STRICT_UNITS``; see :func:`_check_dose`); doses written as
  ``13.8 mg omeprazole/kg/day`` or ``750 mg per kg per day`` are parsed
* unit normalisation: ``mg/kg/day`` ~ ``mg/kg`` (same per-body-weight class), ``mg/m2`` (``m^2``, ``m²``),
  ``µg``/``μg``/``mcg``/``ug`` (x1e-3 mg), ``g`` (x1e3 mg), ``ng`` (x1e-6 mg)
* durations: days / weeks / months / years (numerals or number words) -> weeks
* multiples: ``2.1x``, ``2.1×``, ``2-fold``, ``2 times``, lists such as ``2 and 7 times``
* species synonym table (cynomolgus/monkey/macaque/NHP; Sprague-Dawley/Wistar/rat; beagle/dog ...)
* study-ID presence + format check, quote-in-span check, citation (passage-id) check
* :func:`audit_findings` (batch UCR + per-field flags) and :func:`apply_auditor_filter` (Arm D)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- report models


class AuditReport(BaseModel):
    verified: bool
    flagged_fields: list[str]
    unsupported_claim_rate: float
    checked_fields: list[str] = Field(default_factory=list)
    field_status: dict[str, str] = Field(default_factory=dict)  # field -> VERIFIED | UNVERIFIED

    @property
    def status(self) -> str:
        return "VERIFIED" if self.verified else "UNVERIFIED"


# --------------------------------------------------------------------------- numbers
_NUM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
_SEP = r"\s*-?\s*(?:,\s*(?:and\s+|or\s+)?|and|or|to|through|-|\u2013|\u2014)\s*"
_NUM_LIST = rf"{_NUM}(?:{_SEP}{_NUM})*"
_WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "twenty-six": 26, "fifty-two": 52,
}


def _to_float(tok: str) -> float:
    return float(tok.replace(",", ""))


def _nums_in(s: str) -> list[float]:
    return [_to_float(t) for t in re.findall(_NUM, s)]


def _extract_numbers(text: str) -> set[float]:
    """All bare numbers in ``text`` (kept for backwards compatibility)."""
    return {_to_float(m) for m in re.findall(rf"(?<![A-Za-z0-9_.]){_NUM}", text)}


def _close(a: float, b: float, rel: float = 1e-6) -> bool:
    return abs(a - b) <= max(1e-9, rel * max(abs(a), abs(b)))


# --------------------------------------------------------------------------- units
_MICRO = "(?:\u00b5|\u03bc|u|mc)"
_UNIT_RE = re.compile(
    rf"(?:(?:{_MICRO}g|mg|ng|g)\s*/\s*(?:kg|m\s*(?:\^?\s*2|\u00b2))(?:\s*/\s*(?:day|d|dose|week|wk))?(?:\s+per\s+day)?"
    rf"|(?:{_MICRO}g|mg|ng|g)\s*/\s*(?:day|d)\b)",
    re.I,
)


def normalize_unit(unit: str | None) -> str:
    """Canonical spelling: ``mg/kg/day``, ``mg/kg``, ``mg/m2``, ``ug/kg``, ``mg/day`` ..."""
    if not unit:
        return ""
    u = unit.strip().lower()
    u = u.replace("\u00b5", "u").replace("\u03bc", "u").replace("mcg", "ug").replace("\u00b2", "2")
    u = re.sub(r"\s*\bper\s+", "/", u)  # "mg per kg per day" -> "mg/kg/day"
    m_unit = _UNIT_RE.match(u)
    if m_unit:  # drop trailing qualifiers: "mg/kg body weight", "mg/kg twice weekly"
        u = m_unit.group(0)
    u = re.sub(r"\s+", "", u)
    u = u.replace("^2", "2").replace("m^2", "m2")
    u = re.sub(r"/d$", "/day", u)
    u = re.sub(r"/wk$", "/week", u)
    return u


_MASS_FACTOR = {"mg": 1.0, "ug": 1e-3, "ng": 1e-6, "g": 1e3}


def unit_class(unit: str | None) -> tuple[float, str] | None:
    """(factor to mg, denominator class). ``mg/kg`` and ``mg/kg/day`` share class ``per_kg``."""
    u = normalize_unit(unit)
    if not u:
        return None
    m = re.match(r"^(mg|ug|ng|g)(/.*)?$", u)
    if not m:
        return None
    factor = _MASS_FACTOR[m.group(1)]
    rest = m.group(2) or ""
    if rest in ("/kg", "/kg/day", "/kg/dose"):
        cls = "per_kg"
    elif rest in ("/m2", "/m2/day", "/m2/dose"):
        cls = "per_m2"
    elif rest == "/kg/week":
        cls = "per_kg_week"
    elif rest == "/m2/week":
        cls = "per_m2_week"
    elif rest in ("/day", ""):
        cls = "absolute"
    else:
        cls = rest
    return factor, cls


def canonical_dose(value: float, unit: str | None) -> tuple[float, str] | None:
    uc = unit_class(unit)
    if uc is None or value is None:
        return None
    return float(value) * uc[0], uc[1]


@dataclass
class DoseMention:
    value: float
    unit: str  # normalised
    start: int
    end: int


_DOSE_RE = re.compile(rf"({_NUM_LIST})\s*({_UNIT_RE.pattern})", re.I)


# "13.8 mg omeprazole/kg/day", "300 mg lansoprazole/kg/day" (drug name between mass and denominator)
_DOSE_INFIX_RE = re.compile(
    rf"({_NUM_LIST})\s*({_MICRO}g|mg|ng|g)\s+[A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*)?\s*/\s*"
    rf"(kg|m\s*(?:\^?\s*2|\u00b2))((?:\s*/\s*(?:day|d|week|wk))?)", re.I)
# "750 mg per kg per day", "10 mg per m2"
_DOSE_PER_RE = re.compile(
    rf"({_NUM_LIST})\s*({_MICRO}g|mg|ng|g)\s+per\s+(kg|m\s*(?:\^?\s*2|\u00b2))((?:\s+per\s+(?:day|week))?)\b", re.I)


def parse_doses(text: str) -> list[DoseMention]:
    out = []
    for m in _DOSE_RE.finditer(text):
        unit = normalize_unit(m.group(2))
        for v in _nums_in(m.group(1)):
            out.append(DoseMention(v, unit, m.start(), m.end()))
    for rx in (_DOSE_INFIX_RE, _DOSE_PER_RE):
        for m in rx.finditer(text):
            per = re.sub(r"\s*(?:/|per)\s*", "/", m.group(4) or "")
            unit = normalize_unit(f"{m.group(2)}/{m.group(3)}{per}")
            for v in _nums_in(m.group(1)):
                out.append(DoseMention(v, unit, m.start(), m.end()))
    return out


# --------------------------------------------------------------------------- multiples
_MULT_RE = re.compile(rf"({_NUM_LIST})\s*[-\u2010\u2011\u2012]?\s*(?:x(?![a-z])|\u00d7|fold\b|times?\b)", re.I)
_SHORT_PAREN_RE = re.compile(r"\s*\((?:[A-Za-z][A-Za-z .]{0,24})\)")  # "36 (rats) and 0.6 (rabbits) times"
_MARGIN_RE = re.compile(rf"\b(?:margins?|multiples?|ratios?|safety factors?)\s+(?:of\s+)?(?:approximately\s+|about\s+|~\s*|>\s*|<\s*)?({_NUM_LIST})", re.I)


def parse_multiples(text: str) -> list[float]:
    vals: list[float] = []
    text = _SHORT_PAREN_RE.sub("", text)
    for m in _MULT_RE.finditer(text):
        vals.extend(_nums_in(m.group(1)))
    for m in _MARGIN_RE.finditer(text):
        vals.extend(_nums_in(m.group(1)))
    return vals


# --------------------------------------------------------------------------- durations
_WORDNUM_RE = "|".join(sorted(map(re.escape, _WORD_NUMS), key=len, reverse=True))
_DUR_RE = re.compile(rf"\b({_NUM_LIST}|{_WORDNUM_RE})\s*-?\s*(day|week|month|year|wk|mo|yr)s?\b", re.I)
_TO_WEEKS = {"day": 1 / 7, "week": 1.0, "wk": 1.0, "month": 52 / 12, "mo": 52 / 12, "year": 52.0, "yr": 52.0}
_TOL_WEEKS = {"day": 0.15, "week": 1e-6, "wk": 1e-6, "month": 0.5, "mo": 0.5, "year": 1.0, "yr": 1.0}


def parse_durations(text: str) -> list[tuple[float, str, float]]:
    """List of (value, unit, weeks)."""
    out = []
    for m in _DUR_RE.finditer(text):
        raw, unit = m.group(1).lower(), m.group(2).lower()
        vals = [_WORD_NUMS[raw]] if raw in _WORD_NUMS else _nums_in(raw)
        for v in vals:
            out.append((float(v), unit, float(v) * _TO_WEEKS[unit]))
    return out


def duration_supported(weeks: float, text: str) -> bool:
    for v, unit, wk in parse_durations(text):
        if abs(float(weeks) - wk) <= _TOL_WEEKS[unit] + 1e-9:
            return True
    return False


# --------------------------------------------------------------------------- species
SPECIES_SYNONYMS: dict[str, list[str]] = {
    "rat": ["rat", "rats", "sprague[- ]dawley", "wistar", "han wistar", "fischer", "f344", "f-344", "long[- ]evans", "sd rats?"],
    "mouse": ["mouse", "mice", "cd-1", "b6c3f1", "c57bl(?:/6)?", "rash2", "tg\\.?rash2", "murine"],
    "rabbit": ["rabbit", "rabbits", "new zealand white", "nzw"],
    "dog": ["dog", "dogs", "beagle", "beagles", "canine"],
    "nonhuman primate": ["monkey", "monkeys", "cynomolgus", "macaque", "macaques", "macaca fascicularis", "macaca mulatta",
                         "nhp", "nhps", "non-human primates?", "nonhuman primates?", "rhesus", "primates?", "marmosets?"],
    "minipig": ["minipig", "minipigs", "mini-pigs?", "g(?:\u00f6|o)ttingen", "swine", "pigs?"],
    "hamster": ["hamster", "hamsters"],
    "guinea pig": ["guinea pigs?"],
}
_SPECIES_RES = {k: re.compile(r"\b(?:" + "|".join(v) + r")\b", re.I) for k, v in SPECIES_SYNONYMS.items()}


def canonical_species(name: str | None) -> str | None:
    """Map free-text species (``'Sprague-Dawley rat'``, ``'cynomolgus monkey'``, ``'beagle dog'``) to a canonical key."""
    if not name:
        return None
    s = name.lower()
    if _SPECIES_RES["guinea pig"].search(s):
        return "guinea pig"
    for key, rx in _SPECIES_RES.items():
        if key != "guinea pig" and rx.search(s):
            return key
    return None


def species_mentions(text: str) -> set[str]:
    found = set()
    t = text
    if _SPECIES_RES["guinea pig"].search(t):
        found.add("guinea pig")
        t = _SPECIES_RES["guinea pig"].sub(" ", t)
    for key, rx in _SPECIES_RES.items():
        if key != "guinea pig" and rx.search(t):
            found.add(key)
    return found


# --------------------------------------------------------------------------- study IDs / quotes
STUDY_ID_FORMAT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\- ]{1,48}[A-Za-z0-9]$")


def _norm_id(s: str) -> str:
    return re.sub(r"[\s\-_./]", "", s.lower())


def study_id_supported(study_id: str, text: str) -> bool:
    if not STUDY_ID_FORMAT.match(study_id.strip()):
        return False
    if study_id.lower() in text.lower():
        return True
    nid = _norm_id(study_id)
    return bool(nid) and nid in _norm_id(text)


def _norm_ws(s: str) -> str:
    s = s.lower()
    for a, b in {"\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u00a0": " "}.items():
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


def quote_in_span(quote: str, text: str) -> bool:
    return bool(quote) and _norm_ws(quote) in _norm_ws(text)


# --------------------------------------------------------------------------- core verifier
_DOSE_FIELDS = (("noael_value", ("noael_unit",)), ("loael_value", ("loael_unit", "noael_unit")), ("dose_value", ("dose_unit",)))


def _as_dict(finding: Any) -> dict:
    if hasattr(finding, "model_dump"):
        return finding.model_dump()
    return dict(finding)


STRICT_UNITS = True
"""Strict unit grounding (default since v0.1.1): a claimed dose unit must be attached to that number in
the cited text, and a number that appears only as an exposure multiple ("50 times the human dose") is
not accepted as a dose. ``strict_units=False`` restores the v0.1.0 behaviour, in which a bare number
with no unit attached could not contradict the claimed unit."""


def _check_dose(val: float, unit: str | None, text: str, mentions: list[DoseMention], bare: set[float],
                strict: bool | None = None, multiples: list[float] | None = None) -> tuple[bool, bool]:
    """Return (value_ok, unit_ok)."""
    strict = STRICT_UNITS if strict is None else strict
    claim = canonical_dose(val, unit) if unit else None
    if claim is not None:
        for mnt in mentions:
            cd = canonical_dose(mnt.value, mnt.unit)
            if cd and cd[1] == claim[1] and _close(cd[0], claim[0]):
                return True, True
    value_ok = any(_close(val, b) for b in bare)
    if not value_ok:
        return False, True  # unit not separately judged when the value itself is absent
    if not unit:
        return True, True
    # value present: unit is wrong if the same number is attached to an incompatible unit
    same_value = [m for m in mentions if _close(m.value, val)]
    if same_value:
        return True, False
    if not strict:
        return True, True  # v0.1.0: bare number with unit elsewhere -> cannot contradict
    if multiples is None:
        multiples = parse_multiples(text)
    if any(_close(val, mv) for mv in multiples):
        return False, True  # the number is an exposure multiple, not a dose
    return True, False  # number present but no unit attached to it -> claimed unit is unsupported



# --------------------------------------------------------------------------- dose role (v0.2.0)
CHECK_ROLE = True
"""Dose-role check (v0.2.0): a claimed NOAEL / no-effect dose needs a no-effect cue, and a claimed LOAEL /
effect dose an effect cue, in the sentence that contains the dose or the sentence after it
(window chosen on a development half of the benchmark applications; see manuscript)."""
ROLE_WINDOW_SENTENCES = 1
_NO_EFFECT_ROLES = {"noael", "noel", "no_effect_dose", "no-effect dose", "no effect dose", "nel"}
_EFFECT_ROLES = {"loael", "loel", "effect_dose", "effect dose", "lowest effect dose"}
_NOEFF_RE = re.compile(r"\b(?:no|not|without|neither|nor|none)\b|did not|NOAEL|NOEL|no[- ]observed|unaffected|"
                       r"absence of|no evidence|was not|were not", re.I)
_EFF_RE = re.compile(r"increas|decreas|reduc|caus|result(?:ed|s)? in|induc|malformation|toxicit|death|mortality|"
                     r"abortion|\bloss|lower|incidence|adenoma|carcinoma|tumou?r|hyperplasia|necrosis|impair|delay|"
                     r"teratogen|embryolethal|observed|occurred|seen|effects? (?:on|in)|LOAEL|adverse", re.I)
_SENT_SPLIT_RE = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, pos = [], 0
    for m in _SENT_SPLIT_RE.finditer(text):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(text)))
    return spans


def role_supported(role: str, dose_value: float | None, dose_unit: str | None, text: str,
                   window: int | None = None) -> bool | None:
    """True/False if the claimed dose role is (not) supported by an outcome cue near the dose; None if the
    role is not one we check."""
    r = (role or "").strip().lower()
    if r in _NO_EFFECT_ROLES:
        cue = _NOEFF_RE
    elif r in _EFFECT_ROLES:
        cue = _EFF_RE
    else:
        return None
    window = ROLE_WINDOW_SENTENCES if window is None else window
    pos = None
    claim = canonical_dose(dose_value, dose_unit) if (dose_value is not None and dose_unit) else None
    if claim is not None:
        for m in parse_doses(text):
            cd = canonical_dose(m.value, m.unit)
            if cd and cd[1] == claim[1] and _close(cd[0], claim[0]):
                pos = m.start
                break
    if pos is None:
        return bool(cue.search(text))
    spans = _sentence_spans(text)
    i = next((k for k, (a, b) in enumerate(spans) if a <= pos <= b), len(spans) - 1)
    a, b = spans[i][0], spans[min(i + window, len(spans) - 1)][1]
    return bool(cue.search(text[a:b]))


def verify_finding_against_span(finding: Any, source_text: str, *, check_quote: bool = True,
                                allowed_passage_ids: Iterable[str] | None = None,
                                strict_units: bool | None = None, check_role: bool | None = None) -> AuditReport:
    """Deterministically verify an extracted finding against the cited source span text."""
    f = _as_dict(finding)
    text = source_text or ""
    bare = _extract_numbers(text)
    mentions = parse_doses(text)
    multiples = parse_multiples(text)
    flagged: list[str] = []
    checked: list[str] = []
    status: dict[str, str] = {}

    def mark(name: str, ok: bool, flag: str):
        checked.append(name)
        status[name] = "VERIFIED" if ok else "UNVERIFIED"
        if not ok:
            flagged.append(flag)

    for key, unit_keys in _DOSE_FIELDS:
        val = f.get(key)
        if val is None or val == "":
            continue
        unit_key = next((k for k in unit_keys if f.get(k)), unit_keys[0])
        unit = f.get(unit_key) or ""
        try:
            fval = float(val)
        except (TypeError, ValueError):
            mark(key, False, f"{key}:{val}")
            continue
        value_ok, unit_ok = _check_dose(fval, unit, text, mentions, bare, strict_units, multiples)
        mark(key, value_ok, f"{key}:{val}")
        if unit:
            mark(unit_key if unit_key not in status else f"{key}_unit", unit_ok, f"{unit_key}:{unit}")

    em = f.get("exposure_margin")
    if em is not None and em != "":
        try:
            ok = any(_close(float(em), v) for v in multiples)
        except (TypeError, ValueError):
            ok = False
        mark("exposure_margin", ok, f"exposure_margin:{em}")

    dw = f.get("duration_weeks")
    if dw is not None and dw != "":
        try:
            ok = duration_supported(float(dw), text)
        except (TypeError, ValueError):
            ok = False
        mark("duration_weeks", ok, f"duration_weeks:{dw}")

    study_id = f.get("study_id")
    if study_id:
        mark("study_id", study_id_supported(str(study_id), text), f"study_id:{study_id}")

    species = f.get("species")
    if species:
        canon = canonical_species(str(species))
        if canon is None:
            tokens = [t for t in re.split(r"[\s/]+", str(species).lower()) if len(t) > 2]
            ok = any(re.search(rf"\b{re.escape(tok)}", text.lower()) for tok in tokens)
        else:
            ok = canon in species_mentions(text)
            quote = f.get("quote") or ""
            if ok and quote:
                q_species = species_mentions(quote)
                if q_species and canon not in q_species:
                    ok = False  # quote names a different species -> swap
        mark("species", ok, f"species:{species}")

    check_role = CHECK_ROLE if check_role is None else check_role
    role = f.get("dose_role")
    if check_role and role:
        dv = f.get("dose_value")
        try:
            dv = float(dv) if dv not in (None, "") else None
        except (TypeError, ValueError):
            dv = None
        rs = role_supported(str(role), dv, f.get("dose_unit") or "", text)
        if rs is not None:
            mark("dose_role", rs, f"dose_role:{role}")

    quote = f.get("quote")
    if check_quote and quote:
        mark("quote", quote_in_span(str(quote), text), "quote:not_in_span")

    if allowed_passage_ids is not None:
        allowed = set(allowed_passage_ids)
        pid = f.get("passage_id") or ""
        mark("citation", bool(pid) and pid in allowed, f"citation:{pid or 'missing'}")

    ucr = (len(flagged) / len(checked)) if checked else 0.0
    return AuditReport(verified=(len(flagged) == 0), flagged_fields=flagged, unsupported_claim_rate=ucr,
                       checked_fields=checked, field_status=status)


# --------------------------------------------------------------------------- batch API / Arm D
@dataclass
class BatchAudit:
    reports: list[AuditReport]
    n_findings: int
    n_unverified_findings: int
    n_checked_claims: int
    n_flagged_claims: int
    per_field: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def ucr(self) -> float:
        return self.n_flagged_claims / self.n_checked_claims if self.n_checked_claims else 0.0

    @property
    def finding_unverified_rate(self) -> float:
        return self.n_unverified_findings / self.n_findings if self.n_findings else 0.0

    def to_dict(self) -> dict:
        return {"ucr": self.ucr, "finding_unverified_rate": self.finding_unverified_rate, "n_findings": self.n_findings,
                "n_unverified_findings": self.n_unverified_findings, "n_checked_claims": self.n_checked_claims,
                "n_flagged_claims": self.n_flagged_claims, "per_field": self.per_field}


def audit_findings(findings: Iterable[Any], passages: Mapping[str, str], *, check_citation: bool = True) -> BatchAudit:
    """Audit findings against the text of the passage each one cites (``finding['passage_id']``).

    A finding whose ``passage_id`` is not in ``passages`` is audited against empty text, so all of
    its claims are unsupported (and the citation claim fails when ``check_citation``).
    """
    reports: list[AuditReport] = []
    per_field: dict[str, dict[str, int]] = {}
    n_unv = n_chk = n_flag = 0
    for fd in findings:
        d = _as_dict(fd)
        pid = d.get("passage_id") or ""
        rep = verify_finding_against_span(d, passages.get(pid, ""),
                                          allowed_passage_ids=passages.keys() if check_citation else None)
        reports.append(rep)
        n_chk += len(rep.checked_fields)
        n_flag += len(rep.flagged_fields)
        n_unv += 0 if rep.verified else 1
        for fname, st in rep.field_status.items():
            slot = per_field.setdefault(fname, {"checked": 0, "flagged": 0})
            slot["checked"] += 1
            slot["flagged"] += st == "UNVERIFIED"
    return BatchAudit(reports, len(reports), n_unv, n_chk, n_flag, per_field)


def apply_auditor_filter(findings: list[Any], passages: Mapping[str, str], mode: str = "drop") -> tuple[list[dict], BatchAudit]:
    """Arm D: audit Arm-C output. ``mode='drop'`` removes UNVERIFIED findings; ``'mark'`` keeps them
    with ``audit_status='UNVERIFIED'`` and the flag list attached."""
    if mode not in ("drop", "mark"):
        raise ValueError("mode must be 'drop' or 'mark'")
    batch = audit_findings(findings, passages)
    out = []
    for fd, rep in zip(findings, batch.reports):
        d = _as_dict(fd)
        d["audit_status"] = rep.status
        d["audit_flags"] = list(rep.flagged_fields)
        if rep.verified or mode == "mark":
            out.append(d)
    return out, batch

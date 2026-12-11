"""Structured toxicology-finding extraction with pluggable LLM providers.

Modes
-----
* ``free``   — prompt asks for JSON; output parsed leniently (benchmark Arms A/B).
* ``schema`` — Ollama structured outputs: the JSON schema of :class:`ExtractionOutput` (with
  ``passage_id`` restricted to the supplied passage ids) is passed as ``format`` (Arms C/D).

Providers
---------
* :class:`OllamaProvider` — ``POST {OLLAMA_BASE_URL}/api/chat`` with ``stream=false`` and options
  ``temperature=0``, fixed ``seed``; model from ``PHARMTOX_OLLAMA_MODEL`` (default ``qwen2.5:14b-instruct``).
* :class:`MockProvider` — deterministic regex extractor (CI / smoke tests). It reads the passages
  embedded in the prompt and returns JSON in the same shape a model would.

Every finding carries the cited ``passage_id`` and a verbatim supporting ``quote``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, Sequence

from pydantic import BaseModel, Field, ValidationError, field_validator

from .hallucination_auditor import _MULT_RE, _nums_in, canonical_species, parse_doses, parse_durations
from .toi_rag import TOI_DICTIONARY, match_concepts  # noqa: F401  (re-exported)

PROMPT_VERSION = "v1"
DoseRole = Literal["NOAEL", "LOAEL", "effect_dose", "no_effect_dose"]


# --------------------------------------------------------------------------- schema
class ExtractedFinding(BaseModel):
    passage_id: str = Field(description="id of the passage that states this finding")
    quote: str = Field(description="verbatim sentence copied from the passage that contains the dose value")
    study_id: str = Field(default="", description="study identifier if stated, else empty string")
    species: str = Field(description="test species, e.g. rat, mouse, rabbit, dog, cynomolgus monkey")
    species_text: str = Field(default="", description="species exactly as written in the passage")
    route: str = Field(default="", description="route of administration, e.g. oral, subcutaneous, intravenous")
    duration_weeks: float | None = Field(default=None, description="study duration converted to weeks, null if not stated")
    dose_value: float = Field(description="numeric dose exactly as stated")
    dose_unit: str = Field(description="dose unit exactly as stated, e.g. mg/kg/day, mg/kg, mg/m2")
    dose_role: DoseRole = Field(description="NOAEL, LOAEL, effect_dose or no_effect_dose")
    exposure_margin: float | None = Field(default=None, description="'N times the MRHD/human exposure' multiple, null if absent")
    exposure_basis: str = Field(default="", description="AUC, BSA, Cmax, mg/m2, dose or empty")
    target_organs: list[str] = Field(default_factory=list, description="target organs / findings at this dose")

    @field_validator("dose_role", mode="before")
    @classmethod
    def _norm_role(cls, v: Any) -> Any:
        if not isinstance(v, str):
            return v
        s = v.strip().lower().replace("-", "_").replace(" ", "_")
        return {"noael": "NOAEL", "loael": "LOAEL", "effect_dose": "effect_dose", "effect": "effect_dose",
                "adverse_effect_dose": "effect_dose", "no_effect_dose": "no_effect_dose", "noel": "no_effect_dose",
                "no_effect": "no_effect_dose"}.get(s, v)

    @field_validator("study_id", "species_text", "route", "exposure_basis", mode="before")
    @classmethod
    def _none_to_empty(cls, v: Any) -> Any:
        return "" if v is None else v

    @field_validator("target_organs", mode="before")
    @classmethod
    def _organs(cls, v: Any) -> Any:
        if v is None:
            return []
        if isinstance(v, str):
            return [s.strip() for s in re.split(r"[;,]", v) if s.strip()]
        return v

    def to_audit_dict(self) -> dict:
        d = self.model_dump()
        return d


class ExtractionOutput(BaseModel):
    findings: list[ExtractedFinding] = Field(default_factory=list)


def _inline_refs(schema: dict) -> dict:
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                return walk(copy.deepcopy(defs[name]))
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


def extraction_json_schema(passage_ids: Sequence[str] | None = None) -> dict:
    """Self-contained JSON schema (no ``$ref``) for constrained decoding; ``passage_id`` -> enum."""
    schema = _inline_refs(ExtractionOutput.model_json_schema())
    item = schema["properties"]["findings"]["items"]
    item["required"] = sorted(set(item.get("required", [])) | {"passage_id", "quote", "species", "dose_value",
                                                                "dose_unit", "dose_role"})
    if passage_ids:
        item["properties"]["passage_id"]["enum"] = list(dict.fromkeys(passage_ids))
    return schema


# --------------------------------------------------------------------------- prompts
SYSTEM_PROMPT = (
    "You are an FDA pharmacology/toxicology reviewer assistant. Extract nonclinical (animal) toxicology "
    "findings from the numbered passages. Use ONLY information stated in the passages; never infer or compute "
    "values. For every dose level mentioned in an animal study, output one finding with: passage_id (the id of "
    "the passage), quote (a verbatim sentence copied from that passage containing the dose), study_id (if "
    "stated, else empty), species, species_text (as written), route, duration_weeks (convert days/months/years "
    "to weeks; null if not stated), dose_value and dose_unit (exactly as written), dose_role (NOAEL, LOAEL, "
    "effect_dose, or no_effect_dose), exposure_margin (the 'N times' human-exposure multiple stated for that "
    "dose, else null), exposure_basis (AUC, BSA, Cmax, mg/m2, dose, or empty) and target_organs."
)
FREE_FORMAT_INSTRUCTIONS = (
    'Respond with a JSON object of the form {"findings": [ {...}, ... ]}. If there are no animal toxicology '
    'findings, respond with {"findings": []}.'
)
_PASSAGE_RE = re.compile(r'<passage id="([^"]+)">\n(.*?)\n</passage>', re.S)


def format_passages(passages: Sequence[dict]) -> str:
    return "\n\n".join(f'<passage id="{p["passage_id"]}">\n{p["text"]}\n</passage>' for p in passages)


def build_prompt(passages: Sequence[dict], mode: str = "free", query: str | None = None) -> tuple[str, str, dict | None]:
    if mode not in ("free", "schema"):
        raise ValueError("mode must be 'free' or 'schema'")
    focus = f"Reviewer question: {query}\n\n" if query else ""
    user = f"{focus}Passages:\n\n{format_passages(passages)}\n\n"
    user += FREE_FORMAT_INSTRUCTIONS if mode == "free" else "Return the findings as JSON matching the provided schema."
    schema = extraction_json_schema([p["passage_id"] for p in passages]) if mode == "schema" else None
    return SYSTEM_PROMPT, user, schema


def prompt_hash(system: str, user: str, schema: dict | None) -> str:
    h = hashlib.sha256()
    h.update(PROMPT_VERSION.encode())
    h.update(system.encode("utf-8"))
    h.update(user.encode("utf-8"))
    h.update(json.dumps(schema, sort_keys=True).encode("utf-8") if schema else b"")
    return h.hexdigest()[:24]


# --------------------------------------------------------------------------- providers
@dataclass
class Generation:
    text: str
    latency_s: float
    meta: dict = field(default_factory=dict)


class Provider(Protocol):
    name: str
    model: str

    def generate(self, system: str, user: str, json_schema: dict | None = None) -> Generation: ...


DEFAULT_OLLAMA_OPTIONS = {"temperature": 0.0, "seed": 42, "top_p": 1.0, "num_ctx": 8192, "num_predict": 2048}


class OllamaProvider:
    """Ollama ``/api/chat`` provider (non-streaming, deterministic options)."""

    name = "ollama"

    def __init__(self, model: str | None = None, base_url: str | None = None, options: dict | None = None,
                 timeout: float = 600.0, keep_alive: str = "30m"):
        self.model = model or os.environ.get("PHARMTOX_OLLAMA_MODEL", "qwen2.5:14b-instruct")
        self.base_url = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.options = {**DEFAULT_OLLAMA_OPTIONS, **(options or {})}
        self.timeout = timeout
        self.keep_alive = keep_alive

    def payload(self, system: str, user: str, json_schema: dict | None = None) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": dict(self.options),
            "keep_alive": self.keep_alive,
        }
        if json_schema is not None:
            body["format"] = json_schema
        return body

    def generate(self, system: str, user: str, json_schema: dict | None = None) -> Generation:
        import httpx

        t0 = time.perf_counter()
        r = httpx.post(f"{self.base_url}/api/chat", json=self.payload(system, user, json_schema), timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        latency = time.perf_counter() - t0
        meta = {k: data.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count", "eval_count", "eval_duration")}
        return Generation(text=(data.get("message") or {}).get("content", ""), latency_s=latency, meta=meta)


_SPECIES_TEXT_RE = re.compile(
    r"\b(?:sprague[- ]dawley rats?|wistar rats?|rats?|cd-1 mice|mice|mouse|tg\.?rash2 mice|new zealand white rabbits?|rabbits?|"
    r"beagle dogs?|dogs?|cynomolgus monkeys?|rhesus monkeys?|monkeys?|macaques?|minipigs?|hamsters?|guinea pigs?)\b", re.I)
_ROUTE_RE = re.compile(r"(?<![A-Za-z])(oral(?:ly)?(?: gavage)?|gavage|dietary|subcutaneous(?:ly)?|s\.c\.|intravenous(?:ly)?|i\.v\.|intramuscular(?:ly)?|i\.m\.|dermal|topical|inhalation)(?![A-Za-z])", re.I)
_ROUTE_NORM = {"orally": "oral", "gavage": "oral gavage", "dietary": "oral (dietary)", "subcutaneously": "subcutaneous",
               "s.c.": "subcutaneous", "intravenously": "intravenous", "i.v.": "intravenous", "intramuscularly": "intramuscular",
               "i.m.": "intramuscular"}
_STUDY_RE = re.compile(r"\b[Ss]tudy\s+(?:[Nn]o\.?\s*)?([A-Z0-9][A-Z0-9]*(?:[-_./][A-Z0-9]+)+)\b")
_ROLE_PATTERNS = [
    ("NOAEL", re.compile(r"\bnoael\b|no[- ]observed[- ]adverse[- ]effect", re.I)),
    ("LOAEL", re.compile(r"\bloael\b|lowest[- ]observed[- ]adverse", re.I)),
    ("no_effect_dose", re.compile(r"\bno (?:treatment[- ]related |adverse |drug[- ]related )?effects?\b|\bnoel\b|did not (?:affect|cause|produce|increase)|not (?:affected|teratogenic|carcinogenic)|no evidence of", re.I)),
]


def _contract_species(canon: str | None, text: str) -> str:
    if canon == "nonhuman primate":
        return "cynomolgus monkey" if re.search(r"cynomolgus|macaca fascicularis", text, re.I) else "monkey"
    return canon or ""


def _sentences(text: str) -> list[tuple[int, int]]:
    """Sentence boundaries that do not split decimals ('0.5') or abbreviations like 'i.v.'."""
    out, start = [], 0
    for m in re.finditer(r"(?<!\b[a-z])(?<!\d)[.;](?=\s+[A-Z(]|\s*$)", text):
        end = m.end()
        if text[start:end].strip():
            out.append((start, end))
        start = end
    if text[start:].strip():
        out.append((start, len(text)))
    trimmed = []
    for s, e in out:
        while s < e and text[s].isspace():
            s += 1
        trimmed.append((s, e))
    return trimmed


def mock_extract(passage_id: str, text: str) -> list[dict]:
    """Deterministic regex extraction of dose-level findings from one passage."""
    findings: list[dict] = []
    carry_species: tuple[str, str] | None = None
    carry_duration: float | None = None
    carry_route = ""
    for s, e in _sentences(text):
        sent = text[s:e]
        sp_m = _SPECIES_TEXT_RE.search(sent)
        if sp_m:
            new_species = (_contract_species(canonical_species(sp_m.group(0)), sent), sp_m.group(0))
            if carry_species is None or new_species[0] != carry_species[0]:
                carry_duration, carry_route = None, ""  # new study context
            carry_species = new_species
        durs = parse_durations(sent)
        if durs:
            carry_duration = round(durs[0][2], 2)
        r_m = _ROUTE_RE.search(sent)
        if r_m:
            carry_route = _ROUTE_NORM.get(r_m.group(1).lower(), r_m.group(1).lower())
        doses = parse_doses(sent)
        if not doses or carry_species is None:
            continue
        # each "N times/fold/x" multiple belongs to the nearest dose mention preceding it
        margin_by_value: dict[tuple[float, str], float] = {}
        for m in _MULT_RE.finditer(sent):
            prev = [d for d in doses if d.start < m.start()]
            if prev:
                nearest = max(prev, key=lambda d: d.start)
                same_span = [d for d in doses if d.start == nearest.start]
                vals = _nums_in(m.group(1))
                for d, v in zip(same_span, vals if len(vals) == len(same_span) else [vals[0]] * len(same_span)):
                    margin_by_value.setdefault((d.value, d.unit), v)
        basis = ""
        for key, rx in (("AUC", r"\bAUC\b"), ("BSA", r"body surface area|\bBSA\b"), ("Cmax", r"\bCmax\b"), ("mg/m2", r"mg/m(?:2|²|\^2)")):
            if re.search(rx, sent, re.I):
                basis = key
                break
        study_m = _STUDY_RE.search(sent)
        organs = match_concepts(sent, categories={"organ"})
        seen_vals: set[tuple[float, str]] = set()
        for d in doses:
            key = (d.value, d.unit)
            if key in seen_vals:
                continue
            seen_vals.add(key)
            before = sent[max(0, d.start - 90):d.start + 1]
            role = "effect_dose"
            for rname, rx in _ROLE_PATTERNS:
                if rx.search(before if rname in ("NOAEL", "LOAEL") else sent):
                    role = rname
                    break
            margin = margin_by_value.get(key)
            findings.append({
                "passage_id": passage_id,
                "quote": sent,
                "study_id": study_m.group(1) if study_m else "",
                "species": carry_species[0],
                "species_text": carry_species[1],
                "route": carry_route,
                "duration_weeks": carry_duration,
                "dose_value": d.value,
                "dose_unit": d.unit,
                "dose_role": role,
                "exposure_margin": margin,
                "exposure_basis": basis if margin is not None else "",
                "target_organs": organs,
            })
    return findings


class MockProvider:
    """Deterministic, network-free provider for CI. Parses passages out of the prompt."""

    name = "mock"

    def __init__(self, model: str = "regex-v1", wrap_free_text: bool = True):
        self.model = model
        self.wrap_free_text = wrap_free_text
        self.options: dict = {}

    def generate(self, system: str, user: str, json_schema: dict | None = None) -> Generation:
        t0 = time.perf_counter()
        findings: list[dict] = []
        for pid, text in _PASSAGE_RE.findall(user):
            findings.extend(mock_extract(pid, text))
        body = json.dumps({"findings": findings}, ensure_ascii=False)
        if json_schema is None and self.wrap_free_text:
            body = f"Here are the extracted findings:\n```json\n{body}\n```"
        return Generation(text=body, latency_s=time.perf_counter() - t0, meta={"deterministic": True})


def get_provider(name: str = "mock", **kw) -> Provider:
    name = (name or "mock").lower()
    if name == "mock":
        return MockProvider(**kw)
    if name == "ollama":
        return OllamaProvider(**kw)
    raise ValueError(f"unknown provider {name!r} (expected mock|ollama)")


# --------------------------------------------------------------------------- parsing
def parse_json_lenient(text: str) -> Any:
    """Parse model output: plain JSON, fenced ```json blocks, or the outermost {...}/[...] span."""
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    candidates = [t]
    if fence:
        candidates.insert(0, fence.group(1).strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = t.find(opener), t.rfind(closer)
        if 0 <= i < j:
            candidates.append(t[i:j + 1])
    for c in candidates:
        try:
            return json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
    raise ValueError("no parseable JSON in model output")


@dataclass
class ExtractionResult:
    findings: list[ExtractedFinding]
    raw_output: str
    parse_ok: bool
    n_invalid: int
    latency_s: float
    provider: str
    model: str
    mode: str
    prompt_hash: str
    error: str = ""

    def to_record(self) -> dict:
        return {"findings": [f.model_dump() for f in self.findings], "raw_output": self.raw_output,
                "parse_ok": self.parse_ok, "n_invalid": self.n_invalid, "latency_s": self.latency_s,
                "provider": self.provider, "model": self.model, "mode": self.mode, "prompt_hash": self.prompt_hash,
                "error": self.error}

    @classmethod
    def from_record(cls, rec: dict) -> "ExtractionResult":
        return cls(findings=[ExtractedFinding.model_validate(f) for f in rec.get("findings", [])],
                   raw_output=rec.get("raw_output", ""), parse_ok=rec.get("parse_ok", False),
                   n_invalid=rec.get("n_invalid", 0), latency_s=rec.get("latency_s", 0.0), provider=rec.get("provider", ""),
                   model=rec.get("model", ""), mode=rec.get("mode", ""), prompt_hash=rec.get("prompt_hash", ""),
                   error=rec.get("error", ""))


def parse_findings(raw: str, mode: str) -> tuple[list[ExtractedFinding], bool, int]:
    try:
        data = parse_json_lenient(raw)
    except ValueError:
        return [], False, 0
    items = data.get("findings", []) if isinstance(data, dict) else data if isinstance(data, list) else []
    out, bad = [], 0
    for it in items:
        try:
            out.append(ExtractedFinding.model_validate(it))
        except (ValidationError, TypeError):
            bad += 1
    return out, True, bad


class Extractor:
    def __init__(self, provider: Provider | None = None, mode: str = "schema"):
        self.provider = provider or MockProvider()
        if mode not in ("free", "schema"):
            raise ValueError("mode must be 'free' or 'schema'")
        self.mode = mode

    def extract(self, passages: Sequence[dict], query: str | None = None) -> ExtractionResult:
        system, user, schema = build_prompt(passages, self.mode, query)
        ph = prompt_hash(system, user, schema)
        try:
            gen = self.provider.generate(system, user, schema)
        except Exception as exc:  # network/model errors are recorded, not raised
            return ExtractionResult([], "", False, 0, 0.0, self.provider.name, self.provider.model, self.mode, ph,
                                    error=f"{type(exc).__name__}: {exc}")
        findings, ok, bad = parse_findings(gen.text, self.mode)
        return ExtractionResult(findings, gen.text, ok, bad, gen.latency_s, self.provider.name, self.provider.model,
                                self.mode, ph)


__all__ = ["ExtractedFinding", "ExtractionOutput", "Extractor", "ExtractionResult", "MockProvider", "OllamaProvider",
           "build_prompt", "extraction_json_schema", "get_provider", "mock_extract", "parse_json_lenient",
           "DEFAULT_OLLAMA_OPTIONS", "PROMPT_VERSION", "TOI_DICTIONARY"]

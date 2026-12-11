import json

import pytest

from pharmtox_km.genai.extractor import (
    DEFAULT_OLLAMA_OPTIONS, ExtractedFinding, Extractor, MockProvider, OllamaProvider, build_prompt, extraction_json_schema,
    mock_extract, parse_json_lenient,
)

ITEMS = json.loads(open("data/benchmark_50nda/sample_gold_annotations.json", encoding="utf-8").read())


def _passages():
    return [{"passage_id": f"P{i}", "text": it["source_text"]} for i, it in enumerate(ITEMS)]


@pytest.mark.parametrize("mode", ["free", "schema"])
def test_mock_extractor_recovers_sample_noaels(mode):
    res = Extractor(MockProvider(), mode=mode).extract(_passages())
    assert res.parse_ok and not res.error and res.n_invalid == 0
    noaels = {(f.species, f.dose_value, f.dose_unit) for f in res.findings if f.dose_role == "NOAEL"}
    assert ("cynomolgus monkey", 0.5, "mg/kg") in noaels
    assert ("rat", 30.0, "mg/kg/day") in noaels
    monkey = next(f for f in res.findings if f.dose_role == "NOAEL" and f.species == "cynomolgus monkey")
    assert monkey.exposure_margin == 2.1 and monkey.exposure_basis == "AUC"
    assert monkey.study_id == "TOX-2020-014" and monkey.duration_weeks == 26 and monkey.route == "subcutaneous"
    rat = next(f for f in res.findings if f.dose_role == "NOAEL" and f.species == "rat")
    assert rat.duration_weeks == 4 and rat.exposure_margin == 1.4 and rat.exposure_basis == "Cmax"
    for f in res.findings:  # every finding cites a passage and quotes it verbatim
        src = {p["passage_id"]: p["text"] for p in _passages()}[f.passage_id]
        assert f.quote in src and str(f.dose_value).rstrip("0").rstrip(".") in f.quote


def test_mock_is_deterministic():
    a = Extractor(MockProvider(), "schema").extract(_passages())
    b = Extractor(MockProvider(), "schema").extract(_passages())
    assert [f.model_dump() for f in a.findings] == [f.model_dump() for f in b.findings]


def test_mock_effect_doses_and_roles():
    t = "In a 2-year study in CD-1 mice, oral doses of 3, 10, and 30 mg/kg/day caused liver tumors at 30 mg/kg/day (9 times the MRHD based on AUC). No effects were observed in rabbits at 5 mg/kg/day."
    fs = mock_extract("x", t)
    vals = {(f["species"], f["dose_value"], f["dose_role"]) for f in fs}
    assert ("mouse", 30.0, "effect_dose") in vals and ("rabbit", 5.0, "no_effect_dose") in vals
    assert next(f for f in fs if f["dose_value"] == 30.0)["exposure_margin"] == 9.0
    assert next(f for f in fs if f["dose_value"] == 3.0)["exposure_margin"] is None


def test_schema_and_prompt():
    schema = extraction_json_schema(["P0", "P1"])
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema
    item = schema["properties"]["findings"]["items"]
    assert item["properties"]["passage_id"]["enum"] == ["P0", "P1"]
    assert {"passage_id", "quote", "dose_value", "dose_role"} <= set(item["required"])
    system, user, sch = build_prompt(_passages(), "schema")
    assert sch is not None and '<passage id="P0">' in user
    assert build_prompt(_passages(), "free")[2] is None


def test_lenient_json_and_role_normalisation():
    raw = 'Sure!\n```json\n{"findings": [{"passage_id": "P0", "quote": "q", "species": "rat", "dose_value": "5", "dose_unit": "mg/kg", "dose_role": "noael", "target_organs": "liver; kidney"}]}\n```'
    data = parse_json_lenient(raw)
    f = ExtractedFinding.model_validate(data["findings"][0])
    assert f.dose_role == "NOAEL" and f.dose_value == 5.0 and f.target_organs == ["liver", "kidney"]
    with pytest.raises(ValueError):
        parse_json_lenient("no json at all")


def test_ollama_payload_parameters():
    prov = OllamaProvider(model="qwen2.5:14b-instruct", base_url="http://gpu-host:11434")
    body = prov.payload("sys", "user", {"type": "object"})
    assert body["model"] == "qwen2.5:14b-instruct" and body["stream"] is False
    assert body["options"]["temperature"] == 0.0 and body["options"]["seed"] == 42
    assert body["format"] == {"type": "object"}
    assert "format" not in prov.payload("s", "u", None)
    assert DEFAULT_OLLAMA_OPTIONS["seed"] == 42


def test_unreachable_ollama_is_recorded_not_raised():
    res = Extractor(OllamaProvider(base_url="http://127.0.0.1:9", timeout=2), "schema").extract(_passages())
    assert res.error and res.findings == [] and not res.parse_ok

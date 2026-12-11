from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pharmtox_km.api.main import create_app
from pharmtox_km.ingestion.pdf_provenance import make_simple_pdf

LABEL = ("13.2 Animal Toxicology. In a 26-week oral study in beagle dogs (Study DOG-26-001), the NOAEL was 5 mg/kg/day "
         "(3 times the MRHD based on AUC). Centrilobular hepatocellular necrosis occurred at 20 mg/kg/day. "
         "In a 13-week study in Wistar rats, renal tubular degeneration occurred at 100 mg/kg/day.")


@pytest.fixture()
def client(db_url):
    with TestClient(create_app(db_url)) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["database"] == "ok" and r["vector_backend"] == "json"


def test_ingest_text_and_pdf(client):
    r = client.post("/ingest", data={"text": LABEL, "application_number": "NDA900010", "brand_name": "SYNTH",
                                     "section_field": "nonclinical_toxicology"})
    assert r.status_code == 200, r.text
    assert r.json()["n_spans"] >= 1 and r.json()["n_pages"] == 1
    pdf = make_simple_pdf([["Synthetic review page 1."], ["In a 4-week study in mice the NOAEL was 50 mg/kg/day."]])
    r = client.post("/ingest", files={"file": ("review.pdf", pdf, "application/pdf")}, data={"application_number": "NDA900011"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["source_kind"] == "pdf" and body["n_pages"] == 2
    doc = client.get(f"/documents/{body['doc_id']}").json()
    sp = [s for s in doc["spans"] if "NOAEL" in s["text"]][0]
    assert sp["page_number"] == 2 and doc["full_text"][sp["start_char"]:sp["end_char"]] == sp["text"]
    assert client.post("/ingest", data={}).status_code == 422
    assert client.get("/documents/missing").status_code == 404


def test_query_audit_and_persist(client):
    client.post("/ingest", data={"text": LABEL, "application_number": "NDA900010", "section_field": "nonclinical_toxicology"})
    r = client.post("/query", json={"query": "liver NOAEL in dogs", "application_number": "NDA900010", "provider": "mock",
                                    "mode": "schema", "persist": True, "top_k": 3})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["hits"] and res["ucr"] == 0.0
    noael = [f for f in res["findings"] if f["dose_role"] == "NOAEL"]
    assert noael and noael[0]["dose_value"] == 5.0 and noael[0]["audit_status"] == "VERIFIED"
    stored = client.get("/findings", params={"application_number": "NDA900010"}).json()
    assert stored and all(f["source_span_id"] for f in stored)
    assert all(f["audit_status"] == "VERIFIED" for f in stored)
    # reviewer edit introducing a hallucinated NOAEL -> re-audit flags it
    fid = next(f["id"] for f in stored if f["dose_role"] == "NOAEL")
    upd = client.put(f"/findings/{fid}", json={"changes": {"dose_value": 50.0, "noael_value": 50.0}}).json()
    assert upd["audit_status"] == "UNVERIFIED" and any(x.startswith("dose_value:") for x in upd["audit"]["flagged_fields"])
    assert client.put("/findings/99999", json={"changes": {}}).status_code == 404


def test_precedents_cross_nda(client):
    client.post("/ingest", data={"text": LABEL, "application_number": "NDA900010", "section_field": "nonclinical_toxicology"})
    client.post("/ingest", data={"text": "In a 2-year study in rats, hepatocellular adenomas occurred at 30 mg/kg/day.",
                                 "application_number": "NDA900012", "section_field": "carcinogenesis"})
    for app in ("NDA900010", "NDA900012"):
        client.post("/query", json={"query": "liver findings", "application_number": app, "persist": True})
    liver = client.get("/precedents", params={"organ": "liver"}).json()
    assert {p["application_number"] for p in liver} == {"NDA900010", "NDA900012"}
    dogs = client.get("/precedents", params={"organ": "hepatic", "species": "beagle"}).json()
    assert dogs and all(p["species"] == "dog" for p in dogs)
    short = client.get("/precedents", params={"organ": "kidney", "max_duration_weeks": 13}).json()
    assert short and all(p["duration_weeks"] <= 13 for p in short)
    assert all("provenance" in p for p in liver)


def test_minutes_endpoints(client):
    text = Path("tests/fixtures/synthetic_minutes.txt").read_text(encoding="utf-8")
    r = client.post("/minutes", json={"text": text, "application_number": "NDA900002"})
    assert r.status_code == 200, r.text
    assert len(r.json()["action_items"]) == 4
    r2 = client.post("/minutes/upload", files={"file": ("m.txt", text.encode(), "text/plain")})
    assert r2.status_code == 200
    listed = client.get("/minutes").json()
    assert len(listed) == 2
    assert client.get("/minutes", params={"application_number": "NDA900002"}).json()[0]["attendees"]


def test_audit_endpoint_traps(client):
    src = "In the 26-week study in cynomolgus monkeys (Study TOX-2020-014), the NOAEL was 0.5 mg/kg (2.1x MRHD)."
    good = {"species": "cynomolgus monkey", "noael_value": 0.5, "noael_unit": "mg/kg", "study_id": "TOX-2020-014",
            "exposure_margin": 2.1, "duration_weeks": 26}
    assert client.post("/audit", json={"finding": good, "span_text": src}).json()["status"] == "VERIFIED"
    bad = dict(good, noael_value=5.0, species="rat", study_id="TOX-2020-999")
    rep = client.post("/audit", json={"finding": bad, "span_text": src}).json()
    assert rep["status"] == "UNVERIFIED"
    assert {"noael_value:5.0", "species:rat", "study_id:TOX-2020-999"} <= set(rep["flagged_fields"])
    assert client.post("/audit", json={"finding": good, "span_id": 424242}).status_code == 404

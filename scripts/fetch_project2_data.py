"""Fetch public Drugs@FDA Pharmacology/Toxicology Review PDFs and paired Section 5/13 drug labels
via openFDA APIs, or populate the local database from bundled demo annotations.

Modes
-----
(default)          online discovery of Pharm/Tox review PDFs + paired openFDA label sections (manifest JSON)
--offline-demo     populate the local DB (``DATABASE_URL`` or SQLite default) from
                   ``data/benchmark_50nda/sample_gold_annotations.json`` (2 SYNTHETIC illustrative records)
--openfda-labels   fetch openFDA label nonclinical sections for ``--application-numbers`` and ingest them as
                   plain-text documents (page_number=1) with passage spans
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PDF_DIR = Path("data/drugsatfda_pdfs")
META_DIR = Path("data/processed")
DEMO_JSON = Path("data/benchmark_50nda/sample_gold_annotations.json")

DRUGSFDA_URL = "https://api.fda.gov/drug/drugsfda.json"
LABEL_URL = "https://api.fda.gov/drug/label.json"
LABEL_SECTIONS = (
    "nonclinical_toxicology",
    "carcinogenesis_and_mutagenesis_and_impairment_of_fertility",
    "animal_pharmacology_and_or_toxicology",
    "pregnancy",
    "warnings_and_cautions",
)


def _get_with_backoff(url: str, params: dict, tries: int = 4, timeout: int = 30) -> requests.Response | None:
    """openFDA occasionally returns 404/429/5xx under load; retry with exponential backoff."""
    resp = None
    for k in range(tries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
        except requests.RequestException:
            resp = None
        time.sleep(0.5 * (2 ** k))
    return resp


def discover_pharmtox_reviews(limit: int = 100, skip: int = 0) -> list[dict]:
    params = {
        "search": 'submissions.submission_type:"ORIG" AND submissions.submission_status:"AP"',
        "limit": limit,
        "skip": skip,
    }
    r = requests.get(DRUGSFDA_URL, params=params, timeout=30)
    r.raise_for_status()
    candidates = []
    for item in r.json().get("results", []):
        app_num = item.get("application_number", "")
        sponsor = item.get("sponsor_name", "")
        brand = (item.get("openfda", {}).get("brand_name") or ["UNKNOWN"])[0]
        for sub in item.get("submissions", []):
            for doc in sub.get("application_docs", []):
                doc_type = (doc.get("type") or "").lower()
                doc_url = doc.get("url") or ""
                is_pharm = (
                    "pharmacology" in doc_type
                    or "nonclinical" in doc_type
                    or "PharmR" in doc_url
                    or "MultiDisciplineR" in doc_url
                )
                if is_pharm and doc_url.lower().endswith(".pdf"):
                    candidates.append({
                        "application_number": app_num,
                        "brand_name": brand,
                        "sponsor": sponsor,
                        "doc_type": doc.get("type"),
                        "doc_date": doc.get("date"),
                        "pdf_url": doc_url,
                    })
    return candidates


def fetch_label_record(app_num: str) -> dict:
    params = {"search": f'openfda.application_number:"{app_num}"', "limit": 1}
    r = _get_with_backoff(LABEL_URL, params)
    if r is None or r.status_code != 200:
        return {}
    results = r.json().get("results", [])
    return results[0] if results else {}


def fetch_paired_label(app_num: str) -> dict:
    res = fetch_label_record(app_num)
    if not res:
        return {}
    return {
        "application_number": app_num,
        "warnings_and_cautions": res.get("warnings_and_cautions", []),
        "nonclinical_toxicology": res.get("nonclinical_toxicology", []),
        "carcinogenesis": res.get("carcinogenesis_and_mutagenesis_and_impairment_of_fertility", []),
        "animal_pharmacology": res.get("animal_pharmacology_and_or_toxicology", []),
    }


def download_pdfs(records: list[dict], max_files: int = 50) -> list[dict]:
    manifest, seen_apps = [], set()
    for rec in records:
        app_num = rec["application_number"]
        if app_num in seen_apps or len(manifest) >= max_files:
            continue
        out_path = PDF_DIR / f"{app_num}_{Path(rec['pdf_url']).name}"
        try:
            resp = requests.get(rec["pdf_url"], timeout=60)
            if resp.status_code == 200 and resp.content[:4] == b"%PDF":
                out_path.write_bytes(resp.content)
                rec["local_pdf_path"] = str(out_path)
                rec["label_sections"] = fetch_paired_label(app_num)
                manifest.append(rec)
                seen_apps.add(app_num)
                print(f"[{len(manifest)}/{max_files}] Downloaded {out_path.name}")
        except requests.RequestException as exc:
            print(f"Skip {rec['pdf_url']}: {exc}")
        time.sleep(0.3)
    return manifest


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s or "").strip("_").lower() or "doc"


def populate_offline_demo(database_url: str | None = None, src: Path = DEMO_JSON) -> dict:
    """Load the bundled (synthetic) demo annotations into the DB with spans, findings and audit logs."""
    from sqlalchemy import select

    from pharmtox_km.db.models import Application, AuditLog, ToxFinding
    from pharmtox_km.db.session import get_engine, session_scope
    from pharmtox_km.genai.hallucination_auditor import verify_finding_against_span
    from pharmtox_km.ingestion.pdf_provenance import Passage, extract_text_document, persist_document

    items = json.loads(Path(src).read_text(encoding="utf-8"))
    engine = get_engine(database_url)
    counts = {"applications": 0, "documents": 0, "findings": 0, "verified": 0}
    with session_scope(engine) as s:
        for it in items:
            app_num = it["application_number"]
            page = int(it.get("source_page") or 1)
            doc_id = f"{app_num}__{_slug(it.get('doc_type', 'review'))}__p{page}"
            text = it["source_text"]
            doc = extract_text_document(text, doc_id, page_number=page, source_kind="text",
                                        metadata={"synthetic_demo": True})
            passage = Passage(passage_id=f"{doc_id}__0000", doc_id=doc_id, page_number=page, start_char=0,
                              end_char=len(text), page_start_char=0, page_end_char=len(text), text=text)
            rd = persist_document(s, doc, application_number=app_num, brand_name=it.get("brand_name", ""),
                                  doc_type=it.get("doc_type", ""), title=f"{it.get('brand_name', '')} {it.get('doc_type', '')} (synthetic demo excerpt)",
                                  passages=[passage])
            app = s.scalar(select(Application).where(Application.application_number == app_num))
            if not app.brand_name:
                app.brand_name = it.get("brand_name", "")
            span = rd.spans[0]
            # idempotent: drop previous demo findings for this application
            for old in s.scalars(select(ToxFinding).where(ToxFinding.application_id == app.id,
                                                          ToxFinding.extraction_method == "gold_demo")).all():
                for log in s.scalars(select(AuditLog).where(AuditLog.finding_id == old.id)).all():
                    s.delete(log)
                s.delete(old)
            s.flush()
            g = it["gold_finding"]
            tf = ToxFinding(application=app, study_id=g.get("study_id", ""), species=g.get("species", ""),
                            species_text=g.get("species", ""), route=g.get("route", ""),
                            duration_weeks=g.get("duration_weeks"), noael_value=g.get("noael_value"),
                            noael_unit=g.get("noael_unit", ""), loael_value=g.get("loael_value"),
                            dose_value=g.get("noael_value"), dose_unit=g.get("noael_unit", ""), dose_role="NOAEL",
                            exposure_margin=g.get("exposure_margin"), exposure_basis=g.get("exposure_basis", ""),
                            target_organs_json=json.dumps(g.get("target_organs", [])), source_page=page,
                            source_span=text, source_span_id=span.id, passage_id=span.passage_id,
                            extraction_method="gold_demo")
            s.add(tf)
            s.flush()
            rep = verify_finding_against_span(g, span.text)
            tf.audit_status = rep.status
            s.add(AuditLog(finding_id=tf.id, source_span_id=span.id, action="audit", status=rep.status,
                           unsupported_claim_rate=rep.unsupported_claim_rate,
                           flagged_fields_json=json.dumps(rep.flagged_fields),
                           details_json=json.dumps({"source": "offline_demo", "synthetic": True})))
            counts["applications"] += 1
            counts["documents"] += 1
            counts["findings"] += 1
            counts["verified"] += int(rep.verified)
    return counts


def ingest_openfda_labels(app_numbers: list[str], database_url: str | None = None) -> dict:
    """Fetch openFDA label sections for each application and ingest them as text documents."""
    from pharmtox_km.db.session import get_engine, session_scope
    from pharmtox_km.ingestion.pdf_provenance import extract_text_document, persist_document

    engine = get_engine(database_url)
    stats = {"applications": 0, "sections": 0, "missing": []}
    for app in app_numbers:
        rec = fetch_label_record(app)
        if not rec:
            stats["missing"].append(app)
            continue
        brand = ((rec.get("openfda") or {}).get("brand_name") or [""])[0]
        with session_scope(engine) as s:
            for fld in LABEL_SECTIONS:
                vals = rec.get(fld) or []
                if not vals:
                    continue
                text = "\n".join(vals)
                doc = extract_text_document(text, f"{app}__{fld}", page_number=1, source_kind="openfda_label",
                                            metadata={"set_id": rec.get("set_id"), "effective_time": rec.get("effective_time")})
                persist_document(s, doc, application_number=app, brand_name=brand, doc_type="openFDA label section",
                                 title=f"{brand} label: {fld}", section_field=fld)
                stats["sections"] += 1
        stats["applications"] += 1
        time.sleep(0.25)
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline-demo", action="store_true", help="populate the local DB from the bundled synthetic demo JSON")
    parser.add_argument("--openfda-labels", action="store_true", help="ingest openFDA label sections for --application-numbers")
    parser.add_argument("--application-numbers", nargs="*", default=[], help="e.g. NDA021436 BLA125057")
    parser.add_argument("--database-url", default=None, help="overrides DATABASE_URL (default: SQLite data/processed/pharmtox_km.db)")
    parser.add_argument("--max-files", type=int, default=50)
    args = parser.parse_args(argv)
    META_DIR.mkdir(parents=True, exist_ok=True)
    if args.offline_demo:
        dst = META_DIR / "pharmtox_corpus_manifest.json"
        dst.write_text(DEMO_JSON.read_text(encoding="utf-8"), encoding="utf-8")
        counts = populate_offline_demo(args.database_url)
        from pharmtox_km.db.session import get_database_url
        print(f"Offline demo manifest written to {dst}")
        print(f"Offline demo DB populated ({get_database_url(args.database_url)}): {counts}")
        return
    if args.openfda_labels:
        if not args.application_numbers:
            parser.error("--openfda-labels requires --application-numbers")
        print(json.dumps(ingest_openfda_labels(args.application_numbers, args.database_url), indent=2))
        return
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    all_candidates = []
    for skip in (0, 100, 200, 300):
        all_candidates.extend(discover_pharmtox_reviews(limit=100, skip=skip))
        time.sleep(0.3)
    manifest = download_pdfs(all_candidates, max_files=args.max_files)
    (META_DIR / "pharmtox_corpus_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Manifest saved with {len(manifest)} NDA/BLA Pharm/Tox reviews.")


if __name__ == "__main__":
    main()

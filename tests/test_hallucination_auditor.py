import json
from pathlib import Path
from pharmtox_km.genai.hallucination_auditor import verify_finding_against_span


def test_gold_findings_pass_audit():
    items = json.loads(Path("data/benchmark_50nda/sample_gold_annotations.json").read_text())
    for item in items:
        report = verify_finding_against_span(item["gold_finding"], item["source_text"])
        assert report.verified, f"Unexpected flags: {report.flagged_fields}"
        assert report.unsupported_claim_rate == 0.0


def test_hallucinated_noael_and_species_are_caught():
    items = json.loads(Path("data/benchmark_50nda/sample_gold_annotations.json").read_text())
    corrupted = dict(items[0]["gold_finding"])
    corrupted["noael_value"] = 5.0        # Fabricated (true is 0.5)
    corrupted["species"] = "beagle dog"   # Fabricated (true is cynomolgus monkey)
    report = verify_finding_against_span(corrupted, items[0]["source_text"])
    assert not report.verified
    assert "noael_value:5.0" in report.flagged_fields
    assert "species:beagle dog" in report.flagged_fields

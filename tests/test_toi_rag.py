import numpy as np
import pytest

from pharmtox_km.genai.toi_rag import (
    BM25Retriever, DenseRetriever, HybridTOIRetriever, LSAEmbedder, expand_query, get_dense_backend, match_concepts,
    rrf_fuse, tokenize,
)

PASSAGES = [
    {"passage_id": "p_liver", "application_number": "NDA1", "text": "Centrilobular hepatocellular necrosis occurred in rats at 100 mg/kg/day."},
    {"passage_id": "p_thyroid", "application_number": "NDA1", "text": "C-cell hyperplasia and medullary carcinoma were seen in mice."},
    {"passage_id": "p_noael", "application_number": "NDA2", "text": "The no observed adverse effect level in beagles was 5 mg/kg."},
    {"passage_id": "p_eye", "application_number": "NDA1", "text": "Ocular examinations in monkeys revealed no cataracts."},
    {"passage_id": "p_kidney", "application_number": "NDA2", "text": "Renal tubular degeneration was observed in dogs at 30 mg/kg."},
]


def test_expansion_synonyms():
    eq = expand_query("liver findings NOAEL in dogs")
    assert {"liver", "noael", "dog"} <= set(eq.concepts)
    for t in ("hepatocellular", "no observed adverse effect level", "beagle"):
        assert t in eq.text
    assert "thyroid" in match_concepts("C-cell hyperplasia")
    assert "nonhuman_primate" in match_concepts("NHP study")


def test_tokenizer_keeps_compounds():
    toks = tokenize("C-cell hyperplasia at 0.5 mg/kg/day")
    assert "c-cell" in toks and "cell" in toks and "0.5" in toks and "mg/kg/day" in toks


def test_rrf_fuse():
    fused = dict(rrf_fuse([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert list(dict(rrf_fuse([["a", "b"], ["b", "c"]])).keys())[0] == "b"


def test_toi_expansion_beats_plain_bm25_on_synonym_query():
    plain = BM25Retriever().fit(PASSAGES)
    assert plain.search("liver toxicity", k=1)[0].score == 0.0  # no lexical overlap without expansion
    hyb = HybridTOIRetriever(LSAEmbedder(8)).fit(PASSAGES)
    assert hyb.search("liver toxicity", k=1)[0].passage_id == "p_liver"
    assert hyb.search("thyroid tumors", k=1)[0].passage_id == "p_thyroid"
    assert hyb.search("NOAEL dog", k=1)[0].passage_id == "p_noael"


def test_application_filter_and_components():
    hyb = HybridTOIRetriever(LSAEmbedder(8)).fit(PASSAGES)
    hits = hyb.search("kidney renal toxicity", k=5, application_number="NDA2")
    assert {h.application_number for h in hits} == {"NDA2"}
    assert hits[0].passage_id == "p_kidney" and hits[0].bm25_rank == 1
    assert all(h.rank == i for i, h in enumerate(hits, start=1))


def test_lsa_dense_is_deterministic():
    a = DenseRetriever(LSAEmbedder(4)).fit(PASSAGES)
    b = DenseRetriever(LSAEmbedder(4)).fit(PASSAGES)
    np.testing.assert_allclose(a.matrix, b.matrix)
    assert [h.passage_id for h in a.search("hepatocellular necrosis rats", 3)] == [h.passage_id for h in b.search("hepatocellular necrosis rats", 3)]
    assert a.search("hepatocellular necrosis rats", 1)[0].passage_id == "p_liver"


def test_backend_selection_falls_back_to_lsa(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    assert get_dense_backend("auto").name.startswith("lsa")
    assert get_dense_backend("lsa", n_components=16).name == "lsa-tfidf-svd16"

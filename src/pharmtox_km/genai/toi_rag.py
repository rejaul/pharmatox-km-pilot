"""Term-of-Interest (TOI) retrieval: BM25 + dense vectors fused by reciprocal-rank fusion (RRF).

* :data:`TOI_DICTIONARY` — curated SEND/MedDRA-style synonym groups for target organs and findings,
  toxicology endpoints (NOAEL/LOAEL/MRHD...), species and routes. Used for query expansion.
* Dense backends (pluggable): :class:`OllamaEmbedder` (``/api/embed`` or legacy ``/api/embeddings``)
  when an Ollama server is reachable, else :class:`LSAEmbedder` — deterministic numpy/scipy TF-IDF +
  truncated SVD (no torch / sentence-transformers).
* :class:`DenseRetriever` — vanilla dense-only retrieval (benchmark Arm A).
* :class:`HybridTOIRetriever` — TOI-expanded BM25 + dense, RRF-fused (Arms B-D).

Term groups are a curated, SEND/MedDRA-*style* vocabulary written for this project; they are not
an extract of the licensed MedDRA dictionary or the CDISC SEND controlled terminology.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

import numpy as np

# --------------------------------------------------------------------------- TOI dictionary
TOI_DICTIONARY: dict[str, dict[str, Any]] = {
    # --- target organs / findings
    "liver": {"category": "organ", "terms": ["liver", "hepatic", "hepatocellular", "hepatocyte", "hepatocytes", "hepatotoxicity",
              "hepatocellular necrosis", "hepatocellular hypertrophy", "centrilobular", "bile duct", "biliary", "cholestasis",
              "kupffer", "alt", "ast", "hepatobiliary"]},
    "thyroid": {"category": "organ", "terms": ["thyroid", "c-cell", "c-cell hyperplasia", "c-cell adenoma", "c-cell carcinoma",
                "c-cell tumors", "medullary thyroid carcinoma", "mtc", "follicular cell", "calcitonin", "thyroid follicular"]},
    "kidney": {"category": "organ", "terms": ["kidney", "kidneys", "renal", "nephropathy", "nephrotoxicity", "tubular",
               "tubular degeneration", "glomerular", "glomerulonephropathy"]},
    "heart": {"category": "organ", "terms": ["heart", "cardiac", "myocardial", "myocardium", "cardiomyopathy", "cardiovascular",
              "qt", "qtc", "herg", "qt prolongation", "arrhythmia"]},
    "hematopoietic": {"category": "organ", "terms": ["bone marrow", "hematopoietic", "hematologic", "anemia", "neutropenia",
                      "thrombocytopenia", "myelosuppression", "erythroid", "red blood cell"]},
    "lymphoid": {"category": "organ", "terms": ["thymus", "spleen", "lymph node", "lymphoid", "lymphoid depletion",
                 "immunosuppression", "immunotoxicity"]},
    "male_reproductive": {"category": "organ", "terms": ["testis", "testes", "testicular", "sperm", "spermatogenesis",
                          "epididymis", "seminiferous", "male fertility"]},
    "female_reproductive": {"category": "organ", "terms": ["ovary", "ovaries", "ovarian", "uterus", "uterine", "estrous",
                            "corpora lutea", "female fertility"]},
    "fertility": {"category": "endpoint", "terms": ["fertility", "impairment of fertility", "mating", "fertility study",
                  "reproductive performance"]},
    "embryofetal": {"category": "endpoint", "terms": ["embryo-fetal", "embryofetal", "embryo-fetal development", "teratogenic",
                    "teratogenicity", "malformations", "malformation", "fetal", "fetuses", "developmental toxicity",
                    "post-implantation loss", "postimplantation loss", "resorptions", "organogenesis"]},
    "pre_postnatal": {"category": "endpoint", "terms": ["pre- and postnatal", "prenatal and postnatal", "postnatal",
                      "lactation", "offspring", "pup", "pups", "f1"]},
    "gastrointestinal": {"category": "organ", "terms": ["gastrointestinal", "stomach", "gastric", "intestinal", "intestine",
                         "duodenum", "colon", "emesis", "vomiting", "diarrhea"]},
    "respiratory": {"category": "organ", "terms": ["lung", "lungs", "pulmonary", "respiratory", "nasal", "bronchial"]},
    "nervous": {"category": "organ", "terms": ["brain", "cns", "central nervous system", "neurotoxicity", "convulsions",
                "seizures", "tremors", "neuronal", "peripheral neuropathy"]},
    "eye": {"category": "organ", "terms": ["eye", "ocular", "retina", "retinal", "cataract", "cataracts", "lens", "cornea"]},
    "skin": {"category": "organ", "terms": ["skin", "dermal", "cutaneous", "injection site", "phototoxicity"]},
    "adrenal": {"category": "organ", "terms": ["adrenal", "adrenal gland", "adrenocortical"]},
    "pituitary": {"category": "organ", "terms": ["pituitary", "pituitary adenoma"]},
    "pancreas": {"category": "organ", "terms": ["pancreas", "pancreatic", "pancreatitis", "acinar", "islet"]},
    "muscle": {"category": "organ", "terms": ["skeletal muscle", "muscle", "myopathy", "rhabdomyolysis", "myofiber"]},
    "bone": {"category": "organ", "terms": ["bone", "osteosarcoma", "physis", "growth plate", "femur", "skeletal"]},
    "vascular": {"category": "organ", "terms": ["vascular", "vasculitis", "arteritis", "blood vessel", "hemorrhage"]},
    "carcinogenicity": {"category": "endpoint", "terms": ["carcinogenicity", "carcinogenic", "carcinogenesis", "tumor", "tumors",
                        "tumour", "neoplasm", "neoplasms", "neoplastic", "adenoma", "carcinoma", "oncogenic", "2-year"]},
    "genotoxicity": {"category": "endpoint", "terms": ["genotoxicity", "genotoxic", "mutagenic", "mutagenicity", "mutagenesis",
                     "ames", "bacterial reverse mutation", "micronucleus", "chromosomal aberration", "clastogenic"]},
    # --- toxicology endpoints / exposure
    "noael": {"category": "endpoint", "terms": ["noael", "no observed adverse effect level", "no-observed-adverse-effect level",
              "no-observed-adverse-effect-level", "no adverse effect level", "no adverse effects"]},
    "loael": {"category": "endpoint", "terms": ["loael", "lowest observed adverse effect level", "lowest-observed-adverse-effect level"]},
    "noel": {"category": "endpoint", "terms": ["noel", "no observed effect level", "no-observed-effect level", "no effect", "no effects"]},
    "exposure_margin": {"category": "endpoint", "terms": ["exposure margin", "safety margin", "mrhd", "maximum recommended human dose",
                        "human exposure", "times the human", "times the mrhd", "auc", "systemic exposure", "fold", "multiple"]},
    "body_surface_area": {"category": "endpoint", "terms": ["bsa", "body surface area", "mg/m2", "mg/m²"]},
    "repeat_dose": {"category": "study", "terms": ["repeat-dose", "repeated-dose", "repeat dose", "chronic", "subchronic",
                    "general toxicity", "13-week", "26-week", "39-week", "52-week", "4-week", "28-day", "3-month", "6-month", "9-month"]},
    # --- species
    "rat": {"category": "species", "terms": ["rat", "rats", "sprague-dawley", "wistar", "fischer", "f344", "long-evans"]},
    "mouse": {"category": "species", "terms": ["mouse", "mice", "cd-1", "b6c3f1", "rash2", "tg.rash2", "transgenic mouse", "murine"]},
    "dog": {"category": "species", "terms": ["dog", "dogs", "beagle", "beagles", "canine"]},
    "nonhuman_primate": {"category": "species", "terms": ["monkey", "monkeys", "cynomolgus", "cynomolgus monkey", "macaque",
                         "macaques", "nhp", "non-human primate", "nonhuman primate", "primate", "rhesus"]},
    "rabbit": {"category": "species", "terms": ["rabbit", "rabbits", "new zealand white"]},
    "minipig": {"category": "species", "terms": ["minipig", "minipigs", "gottingen", "göttingen", "swine"]},
    "hamster": {"category": "species", "terms": ["hamster", "hamsters"]},
    # --- routes
    "oral": {"category": "route", "terms": ["oral", "orally", "gavage", "oral gavage", "dietary", "diet", "p.o."]},
    "intravenous": {"category": "route", "terms": ["intravenous", "intravenously", "i.v.", "iv", "infusion"]},
    "subcutaneous": {"category": "route", "terms": ["subcutaneous", "subcutaneously", "s.c.", "sc"]},
    "inhalation": {"category": "route", "terms": ["inhalation", "inhaled", "intranasal"]},
}

_TERM_RES: dict[str, re.Pattern] = {
    cid: re.compile(r"(?<![a-z0-9])(?:" + "|".join(sorted((re.escape(t) for t in spec["terms"]), key=len, reverse=True)) + r")(?![a-z0-9])", re.I)
    for cid, spec in TOI_DICTIONARY.items()
}


@dataclass
class ExpandedQuery:
    original: str
    text: str
    concepts: list[str]
    added_terms: list[str]


def match_concepts(text: str, categories: Iterable[str] | None = None) -> list[str]:
    cats = set(categories) if categories else None
    return [cid for cid, rx in _TERM_RES.items()
            if (cats is None or TOI_DICTIONARY[cid]["category"] in cats) and rx.search(text)]


def expand_query(query: str, max_terms_per_concept: int = 12) -> ExpandedQuery:
    """Append the synonym set of every TOI concept mentioned in ``query``."""
    concepts = match_concepts(query)
    ql = query.lower()
    added: list[str] = []
    for cid in concepts:
        for t in TOI_DICTIONARY[cid]["terms"][:max_terms_per_concept]:
            if t not in ql and t not in added:
                added.append(t)
    return ExpandedQuery(query, (query + " " + " ".join(added)).strip(), concepts, added)


def concept_terms(concept: str) -> list[str]:
    return list(TOI_DICTIONARY.get(concept, {}).get("terms", []))


# --------------------------------------------------------------------------- tokenisation
STOPWORDS = frozenset("""a an the of in on at to for and or with without by from as is was were be been are this that these those
which who whom its it into than then there their at during after before over under up out not no""".split()) - {"no"}
_TOKEN = re.compile(r"[a-z0-9µμ]+(?:[.\-/][a-z0-9²µμ]+)*")


def tokenize(text: str) -> list[str]:
    toks: list[str] = []
    for t in _TOKEN.findall(text.lower()):
        if t in STOPWORDS:
            continue
        toks.append(t)
        if "-" in t or "/" in t:
            toks.extend(p for p in re.split(r"[-/]", t) if p and p not in STOPWORDS)
    return toks


# --------------------------------------------------------------------------- passages / hits
@dataclass
class RetrievalPassage:
    passage_id: str
    text: str
    application_number: str = ""
    doc_id: str = ""
    metadata: dict = field(default_factory=dict)

    @classmethod
    def coerce(cls, obj: Any) -> "RetrievalPassage":
        if isinstance(obj, cls):
            return obj
        d = obj if isinstance(obj, dict) else obj.__dict__
        meta = {k: v for k, v in d.items() if k not in ("passage_id", "text", "application_number", "doc_id")}
        return cls(str(d["passage_id"]), str(d["text"]), str(d.get("application_number", "") or ""),
                   str(d.get("doc_id", "") or ""), meta)


@dataclass
class RetrievalHit:
    passage_id: str
    text: str
    score: float
    rank: int
    application_number: str = ""
    doc_id: str = ""
    bm25_rank: int | None = None
    dense_rank: int | None = None
    metadata: dict = field(default_factory=dict)


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion: score(d) = sum_i w_i / (k + rank_i(d)), ranks starting at 1. Ties break by id."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for w_, ranking in zip(weights, rankings):
        for r, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + w_ / (k + r)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


# --------------------------------------------------------------------------- dense backends
class DenseBackend(Protocol):
    name: str

    def fit(self, texts: Sequence[str]) -> None: ...
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class LSAEmbedder:
    """Deterministic TF-IDF (sublinear tf, smoothed idf, l2) + truncated SVD (latent semantic analysis)."""

    def __init__(self, n_components: int = 128, min_df: int = 1):
        self.n_components = n_components
        self.min_df = min_df
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.components: np.ndarray | None = None  # (k, V) right singular vectors
        self.name = f"lsa-tfidf-svd{n_components}"

    def _tfidf(self, texts: Sequence[str]):
        from scipy import sparse

        rows, cols, vals = [], [], []
        for i, t in enumerate(texts):
            counts: dict[int, int] = {}
            for tok in tokenize(t):
                j = self.vocab.get(tok)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                rows.append(i)
                cols.append(j)
                vals.append((1.0 + math.log(c)) * float(self.idf[j]))
        m = sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), len(self.vocab)), dtype=np.float64)
        norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        return sparse.diags(1.0 / norms) @ m

    def fit(self, texts: Sequence[str]) -> None:
        df: dict[str, int] = {}
        for t in texts:
            for tok in set(tokenize(t)):
                df[tok] = df.get(tok, 0) + 1
        terms = sorted(t for t, c in df.items() if c >= self.min_df)
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = max(len(texts), 1)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in terms], dtype=np.float64)
        x = self._tfidf(texts)
        k = min(self.n_components, min(x.shape) - 1) if min(x.shape) > 1 else 0
        if k < 1:
            self.components = None
            return
        if min(x.shape) <= 1500:
            _, _, vt = np.linalg.svd(x.toarray(), full_matrices=False)
            vt = vt[:k]
        else:
            from scipy.sparse.linalg import svds

            v0 = np.random.RandomState(0).uniform(-1, 1, size=min(x.shape))
            _, s, vt = svds(x, k=k, v0=v0)
            vt = vt[np.argsort(-s)]
        signs = np.sign(vt[np.arange(vt.shape[0]), np.argmax(np.abs(vt), axis=1)])
        signs[signs == 0] = 1.0
        self.components = vt * signs[:, None]

    def _project(self, texts: Sequence[str]) -> np.ndarray:
        x = self._tfidf(texts)
        if self.components is None:
            return _l2(x.toarray())
        return _l2(np.asarray(x @ self.components.T))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._project(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._project([text])[0]


class OllamaEmbedder:
    """Embeddings from a local Ollama server. Tries ``/api/embed`` then legacy ``/api/embeddings``.

    ``cache_path`` (JSONL) persists vectors keyed by (model, sha1(text)) so long runs can resume.
    """

    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: float = 120.0,
                 cache_path: str | Path | None = None):
        self.model = model or os.environ.get("PHARMTOX_EMBED_MODEL", "nomic-embed-text")
        self.base_url = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{self.model}"
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, list[float]] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("model") == self.model:
                        self._cache[rec["key"]] = rec["embedding"]

    @staticmethod
    def is_available(base_url: str | None = None, model: str | None = None, timeout: float = 2.0) -> bool:
        import httpx

        base = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        try:
            r = httpx.get(f"{base}/api/tags", timeout=timeout)
            if r.status_code != 200:
                return False
            if model is None:
                return True
            names = {m.get("name", "") for m in r.json().get("models", [])}
            return model in names or f"{model}:latest" in names or any(n.split(":")[0] == model for n in names)
        except Exception:
            return False

    def _key(self, text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _embed_one(self, text: str) -> list[float]:
        import httpx

        key = self._key(text)
        if key in self._cache:
            return self._cache[key]
        r = httpx.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": text}, timeout=self.timeout)
        if r.status_code == 200 and r.json().get("embeddings"):
            vec = r.json()["embeddings"][0]
        else:
            r = httpx.post(f"{self.base_url}/api/embeddings", json={"model": self.model, "prompt": text}, timeout=self.timeout)
            r.raise_for_status()
            vec = r.json()["embedding"]
        self._cache[key] = vec
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"model": self.model, "key": key, "embedding": vec}) + "\n")
        return vec

    def fit(self, texts: Sequence[str]) -> None:  # stateless
        return None

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return _l2(np.array([self._embed_one(t) for t in texts], dtype=np.float64))

    def embed_query(self, text: str) -> np.ndarray:
        return _l2(np.array(self._embed_one(text), dtype=np.float64)[None, :])[0]


def get_dense_backend(kind: str = "auto", model: str | None = None, base_url: str | None = None,
                      n_components: int = 128, cache_path: str | Path | None = None) -> DenseBackend:
    """``kind``: ``auto`` (Ollama if reachable and model present, else LSA) | ``ollama`` | ``lsa``."""
    kind = (kind or "auto").lower()
    if kind == "lsa":
        return LSAEmbedder(n_components=n_components)
    if kind == "ollama":
        return OllamaEmbedder(model=model, base_url=base_url, cache_path=cache_path)
    m = model or os.environ.get("PHARMTOX_EMBED_MODEL", "nomic-embed-text")
    if OllamaEmbedder.is_available(base_url, m):
        return OllamaEmbedder(model=m, base_url=base_url, cache_path=cache_path)
    return LSAEmbedder(n_components=n_components)


# --------------------------------------------------------------------------- retrievers
class _Base:
    def __init__(self):
        self.passages: list[RetrievalPassage] = []

    def _candidates(self, application_number: str | None) -> np.ndarray:
        if application_number is None:
            return np.arange(len(self.passages))
        return np.array([i for i, p in enumerate(self.passages) if p.application_number == application_number], dtype=int)

    def _hit(self, i: int, score: float, rank: int, **kw) -> RetrievalHit:
        p = self.passages[i]
        return RetrievalHit(p.passage_id, p.text, float(score), rank, p.application_number, p.doc_id, metadata=p.metadata, **kw)


class DenseRetriever(_Base):
    """Vanilla dense-only retrieval (Arm A). No query expansion."""

    def __init__(self, backend: DenseBackend | None = None):
        super().__init__()
        self.backend = backend or LSAEmbedder()
        self.matrix: np.ndarray | None = None

    def fit(self, passages: Iterable[Any]) -> "DenseRetriever":
        self.passages = [RetrievalPassage.coerce(p) for p in passages]
        texts = [p.text for p in self.passages]
        self.backend.fit(texts)
        self.matrix = self.backend.embed_documents(texts) if texts else np.zeros((0, 1))
        return self

    def rank(self, query: str, application_number: str | None = None, depth: int = 50) -> list[tuple[int, float]]:
        cand = self._candidates(application_number)
        if cand.size == 0:
            return []
        q = self.backend.embed_query(query)
        sims = self.matrix[cand] @ q
        order = sorted(range(len(cand)), key=lambda j: (-sims[j], self.passages[cand[j]].passage_id))[:depth]
        return [(int(cand[j]), float(sims[j])) for j in order]

    def search(self, query: str, k: int = 5, application_number: str | None = None) -> list[RetrievalHit]:
        return [self._hit(i, s, r, dense_rank=r) for r, (i, s) in enumerate(self.rank(query, application_number, k), start=1)]


class BM25Retriever(_Base):
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        super().__init__()
        self.k1, self.b = k1, b
        self.bm25 = None

    def fit(self, passages: Iterable[Any]) -> "BM25Retriever":
        from rank_bm25 import BM25Okapi

        self.passages = [RetrievalPassage.coerce(p) for p in passages]
        corpus = [tokenize(p.text) or ["__empty__"] for p in self.passages]
        self.bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b) if corpus else None
        return self

    def rank(self, query: str, application_number: str | None = None, depth: int = 50) -> list[tuple[int, float]]:
        cand = self._candidates(application_number)
        if cand.size == 0 or self.bm25 is None:
            return []
        scores = np.asarray(self.bm25.get_scores(tokenize(query)))[cand]
        order = sorted(range(len(cand)), key=lambda j: (-scores[j], self.passages[cand[j]].passage_id))[:depth]
        return [(int(cand[j]), float(scores[j])) for j in order]

    def search(self, query: str, k: int = 5, application_number: str | None = None) -> list[RetrievalHit]:
        return [self._hit(i, s, r, bm25_rank=r) for r, (i, s) in enumerate(self.rank(query, application_number, k), start=1)]


class HybridTOIRetriever(_Base):
    """TOI-expanded BM25 + dense retrieval fused by RRF (Arms B/C/D)."""

    def __init__(self, backend: DenseBackend | None = None, use_expansion: bool = True, rrf_k: int = 60,
                 candidate_depth: int = 50, weights: tuple[float, float] = (1.0, 1.0)):
        super().__init__()
        self.dense = DenseRetriever(backend)
        self.bm25 = BM25Retriever()
        self.use_expansion = use_expansion
        self.rrf_k = rrf_k
        self.depth = candidate_depth
        self.weights = weights

    def fit(self, passages: Iterable[Any]) -> "HybridTOIRetriever":
        ps = [RetrievalPassage.coerce(p) for p in passages]
        self.passages = ps
        self.dense.fit(ps)
        self.bm25.fit(ps)
        return self

    def search(self, query: str, k: int = 5, application_number: str | None = None) -> list[RetrievalHit]:
        q = expand_query(query).text if self.use_expansion else query
        b = self.bm25.rank(q, application_number, self.depth)
        d = self.dense.rank(q, application_number, self.depth)
        b_ids = [self.passages[i].passage_id for i, _ in b]
        d_ids = [self.passages[i].passage_id for i, _ in d]
        b_rank = {pid: r for r, pid in enumerate(b_ids, start=1)}
        d_rank = {pid: r for r, pid in enumerate(d_ids, start=1)}
        idx = {p.passage_id: i for i, p in enumerate(self.passages)}
        fused = rrf_fuse([b_ids, d_ids], k=self.rrf_k, weights=self.weights)[:k]
        return [self._hit(idx[pid], s, r, bm25_rank=b_rank.get(pid), dense_rank=d_rank.get(pid))
                for r, (pid, s) in enumerate(fused, start=1)]

"""corpus_build.py -- public-data nonclinical-toxicology benchmark corpus from openFDA drug labels.

Stand-in for Drugs@FDA Pharm/Tox review PDFs (bot-blocked from this sandbox).
All text comes verbatim from https://api.fda.gov/drug/label.json responses.

Stages
  1. sweep()        deterministic per-pharm-class query sweep -> candidate applications
  2. select()       quantitative-animal-statement filter + seeded per-TA selection (50 apps)
  3. sections/passages  verbatim section text, sentence-aware passages with char offsets
  4. annotate()     LLM-silver extraction (Claude via host.llm) + deterministic validation
  5. spot_check()   seeded stratified sample, second differently-prompted Claude adjudicator

Stages 4-5 need the Claude Science python kernel (`host.llm`); run with
    exec(open('corpus_build.py').read()); main()
Stages 1-3 run anywhere with `requests` + `pandas`.
"""
import json, re, time, random, hashlib
import requests
import pandas as pd

API = "https://api.fda.gov/drug/label.json"
SEED = 20261210
N_TARGET = 50
PAGE = 100
MAX_PAGES = 5  # per class query (<=500 labels per class)

# Ordered (class, therapeutic area). A label's TA = TA of the FIRST class in this list that
# appears in its openfda.pharm_class_epc (so specific classes such as JAK inhibitors
# are listed before the generic 'Kinase Inhibitor').
CLASS_TA = [
    # immunology / inflammation
    ("Janus Kinase Inhibitor [EPC]", "immunology_inflammation"),
    ("Tumor Necrosis Factor Blocker [EPC]", "immunology_inflammation"),
    ("Interleukin-17A Antagonist [EPC]", "immunology_inflammation"),
    ("Interleukin-23 Antagonist [EPC]", "immunology_inflammation"),
    ("Interleukin-6 Receptor Antagonist [EPC]", "immunology_inflammation"),
    ("Phosphodiesterase 4 Inhibitor [EPC]", "immunology_inflammation"),
    ("Sphingosine 1-phosphate Receptor Modulator [EPC]", "immunology_inflammation"),
    ("Interleukin-4 Receptor alpha Antagonist [EPC]", "immunology_inflammation"),
    ("Integrin Receptor Antagonist [EPC]", "immunology_inflammation"),
    # oncology
    ("Kinase Inhibitor [EPC]", "oncology"),
    ("Poly(ADP-Ribose) Polymerase Inhibitor [EPC]", "oncology"),
    ("Programmed Death Receptor-1 Blocker [EPC]", "oncology"),
    ("Programmed Death Ligand-1 Blocker [EPC]", "oncology"),
    ("Androgen Receptor Inhibitor [EPC]", "oncology"),
    ("Alkylating Drug [EPC]", "oncology"),
    ("Microtubule Inhibitor [EPC]", "oncology"),
    ("CD20-directed Cytolytic Antibody [EPC]", "oncology"),
    ("HER2/Neu Receptor Antagonist [EPC]", "oncology"),
    # metabolic / endocrine
    ("Dipeptidyl Peptidase 4 Inhibitor [EPC]", "metabolic_endocrine"),
    ("Sodium-Glucose Cotransporter 2 Inhibitor [EPC]", "metabolic_endocrine"),
    ("GLP-1 Receptor Agonist [EPC]", "metabolic_endocrine"),
    ("HMG-CoA Reductase Inhibitor [EPC]", "metabolic_endocrine"),
    ("Insulin Analog [EPC]", "metabolic_endocrine"),
    ("PCSK9 Inhibitor [EPC]", "metabolic_endocrine"),
    ("Thiazolidinedione [EPC]", "metabolic_endocrine"),
    ("Bisphosphonate [EPC]", "metabolic_endocrine"),
    # CNS
    ("Atypical Antipsychotic [EPC]", "cns"),
    ("Serotonin Reuptake Inhibitor [EPC]", "cns"),
    ("Serotonin and Norepinephrine Reuptake Inhibitor [EPC]", "cns"),
    ("Orexin Receptor Antagonist [EPC]", "cns"),
    ("Calcitonin Gene-related Peptide Receptor Antagonist [EPC]", "cns"),
    ("Anti-epileptic Agent [EPC]", "cns"),
    ("Central Nervous System Stimulant [EPC]", "cns"),
    # cardiovascular
    ("Factor Xa Inhibitor [EPC]", "cardiovascular"),
    ("P2Y12 Platelet Inhibitor [EPC]", "cardiovascular"),
    ("Angiotensin 2 Receptor Blocker [EPC]", "cardiovascular"),
    ("Endothelin Receptor Antagonist [EPC]", "cardiovascular"),
    ("Direct Thrombin Inhibitor [EPC]", "cardiovascular"),
    ("beta-Adrenergic Blocker [EPC]", "cardiovascular"),
    ("Neprilysin Inhibitor [EPC]", "cardiovascular"),
    ("Soluble Guanylate Cyclase Stimulator [EPC]", "cardiovascular"),
    # anti-infective
    ("HIV Integrase Inhibitor [EPC]", "anti_infective"),
    ("Hepatitis C Virus NS5A Inhibitor [EPC]", "anti_infective"),
    ("Azole Antifungal [EPC]", "anti_infective"),
    ("Fluoroquinolone Antibacterial [EPC]", "anti_infective"),
    ("Oxazolidinone Antibacterial [EPC]", "anti_infective"),
    ("Human Immunodeficiency Virus Nucleoside Analog Reverse Transcriptase Inhibitor [EPC]", "anti_infective"),
    ("Echinocandin Antifungal [EPC]", "anti_infective"),
    ("Cephalosporin Antibacterial [EPC]", "anti_infective"),
    # other
    ("Proton Pump Inhibitor [EPC]", "other"),
    ("Phosphodiesterase 5 Inhibitor [EPC]", "other"),
    ("Muscarinic Antagonist [EPC]", "other"),
    ("Complement Inhibitor [EPC]", "other"),
    ("RANK Ligand Inhibitor [EPC]", "other"),
    ("Vasopressin V2 Receptor Antagonist [EPC]", "other"),
    ("beta3-Adrenergic Agonist [EPC]", "other"),
    ("Leukotriene Receptor Antagonist [EPC]", "other"),
]
TA_ORDER = ["oncology", "metabolic_endocrine", "cns", "immunology_inflammation",
            "cardiovascular", "anti_infective", "other"]
ANIMAL_FIELDS = ["nonclinical_toxicology",
                 "carcinogenesis_and_mutagenesis_and_impairment_of_fertility",
                 "animal_pharmacology_and_or_toxicology", "pregnancy"]
ALL_FIELDS = ANIMAL_FIELDS + ["warnings_and_cautions"]
MAX_BLA_PER_TA = 3

SPECIES_RE = re.compile(r"\b(rats?|mice|mouse|rabbits?|dogs?|monkeys?|cynomolgus|minipigs?|hamsters?|guinea pigs?|primates?|beagles?)\b", re.I)
DOSE_RE = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:mg|mcg|µg|g)/(?:kg|m2|m\^2|m²)", re.I)
MARGIN_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?\s*(?:times|-fold|fold)|MRHD|MRD\b|human exposure|clinical exposure|AUC)", re.I)

QUERY_LOG = []


def api_get(search, limit=PAGE, skip=0, tries=5):
    params = {"search": search, "limit": limit, "skip": skip}
    for a in range(tries):
        try:
            r = requests.get(API, params=params, timeout=90)
        except requests.RequestException:
            time.sleep(2 * (a + 1)); continue
        if r.status_code == 200:
            QUERY_LOG.append({"search": search, "skip": skip, "limit": limit, "status": 200,
                              "total": r.json()["meta"]["results"]["total"]})
            return r.json()
        if r.status_code == 404 and a >= 2:  # 404 under load is not reliably 'no match'
            QUERY_LOG.append({"search": search, "skip": skip, "limit": limit, "status": 404, "total": 0})
            return None
        time.sleep(2 * (a + 1))
    QUERY_LOG.append({"search": search, "skip": skip, "limit": limit, "status": "fail", "total": None})
    return None


def field_text(rec, f):
    v = rec.get(f)
    if not v:
        return ""
    return "\n".join(v) if isinstance(v, list) else str(v)


def quant_sentences(text):
    """Count sentences with species + dose (mg/kg or mg/m2) + exposure-multiple cue."""
    n = 0
    for s in re.split(r"(?<=[.;])\s+", text):
        if SPECIES_RE.search(s) and DOSE_RE.search(s) and MARGIN_RE.search(s):
            n += 1
    return n


def sweep():
    """Deterministic class sweep. Returns dict application_number -> best label record."""
    best = {}
    for cls, _ta in CLASS_TA:
        search = (f'openfda.pharm_class_epc:"{cls}" AND '
                  '(openfda.application_number:NDA* OR openfda.application_number:BLA*) AND '
                  '(_exists_:nonclinical_toxicology OR _exists_:carcinogenesis_and_mutagenesis_and_impairment_of_fertility)')
        for p in range(MAX_PAGES):
            j = api_get(search, PAGE, p * PAGE)
            if not j:
                break
            for rec in j["results"]:
                apps = [a for a in rec.get("openfda", {}).get("application_number", [])
                        if a.startswith(("NDA", "BLA"))]
                if len(apps) != 1:   # skip multi-application labels (kits/combination packs)
                    continue
                a = apps[0]
                key = (rec.get("effective_time", ""), rec.get("set_id", ""))
                if a not in best or key > (best[a].get("effective_time", ""), best[a].get("set_id", "")):
                    best[a] = rec
            if (p + 1) * PAGE >= j["meta"]["results"]["total"]:
                break
    return best


def assign_ta(rec):
    epc = rec.get("openfda", {}).get("pharm_class_epc", [])
    for cls, ta in CLASS_TA:
        if cls in epc:
            return ta, cls
    return None, None


def select(best):
    rows = []
    for a, rec in best.items():
        ta, cls = assign_ta(rec)
        if ta is None:
            continue
        txt = " ".join(field_text(rec, f) for f in ANIMAL_FIELDS)
        of = rec.get("openfda", {})
        rows.append({"application_number": a, "therapeutic_area": ta, "ta_basis_class": cls,
                     "brand_name": "; ".join(of.get("brand_name", [])),
                     "generic_name": "; ".join(of.get("generic_name", [])),
                     "n_quant_sentences": quant_sentences(txt)})
    cand = pd.DataFrame(rows).sort_values("application_number").reset_index(drop=True)
    cand["qualifies"] = cand.n_quant_sentences >= 2
    q = cand[cand.qualifies].copy()
    # one application per generic ingredient (lowest application_number kept) -> distinct drugs
    q["gkey"] = q.generic_name.str.upper().str.strip()
    q = q.sort_values("application_number").drop_duplicates("gkey", keep="first")
    rng = random.Random(SEED)
    per_ta = {}
    for ta in TA_ORDER:
        lst = q[q.therapeutic_area == ta].application_number.tolist()  # already sorted
        rng.shuffle(lst)
        per_ta[ta] = lst
    # quota: floor(50/7)=7 each, the remainder filled round-robin in TA_ORDER; shortfall redistributed
    quota = {ta: 0 for ta in TA_ORDER}
    avail = {ta: len(per_ta[ta]) for ta in TA_ORDER}
    left = N_TARGET
    while left > 0 and any(quota[t] < avail[t] for t in TA_ORDER):
        for ta in TA_ORDER:
            if left and quota[ta] < avail[ta]:
                quota[ta] += 1; left -= 1
    chosen = []
    for ta in TA_ORDER:
        lst = per_ta[ta]
        blas = [a for a in lst if a.startswith("BLA")][:MAX_BLA_PER_TA]
        ndas = [a for a in lst if a.startswith("NDA")]
        # BLAs first (up to MAX_BLA_PER_TA, to guarantee biologics), then NDAs, both in shuffled order
        pick = (blas + ndas)[:quota[ta]]
        if len(pick) < quota[ta]:
            pick += [a for a in lst if a not in pick][:quota[ta] - len(pick)]
        chosen += pick
    cand["selected"] = cand.application_number.isin(chosen)
    return cand, chosen


# ---------------- passages ----------------
ABBR = r"(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bapprox)(?<!\bFig)(?<!\bNo)(?<!\bet al)(?<!\bca)"
SENT_BOUND = re.compile(ABBR + r"(?<=[.;!?])\s+(?=[A-Z(\[0-9•])")
MAX_CHARS, MAX_SENT = 700, 4


def sentence_spans(text):
    spans, start = [], 0
    for m in SENT_BOUND.finditer(text):
        spans.append((start, m.start())); start = m.end()
    spans.append((start, len(text)))
    out = []
    for s, e in spans:   # trim whitespace, keep offsets exact
        while s < e and text[s].isspace(): s += 1
        while e > s and text[e - 1].isspace(): e -= 1
        if e > s:
            out.append((s, e))
    return out


def split_long(text, s, e):
    """Sentence > MAX_CHARS: split at '; ' or ', ' boundaries so passages stay <= MAX_CHARS."""
    if e - s <= MAX_CHARS:
        return [(s, e)]
    out, cur = [], s
    while e - cur > MAX_CHARS:
        window = text[cur:cur + MAX_CHARS]
        cut = max(window.rfind("; "), window.rfind(", "), window.rfind(" "))
        if cut <= 0:
            cut = MAX_CHARS - 1
        out.append((cur, cur + cut + 1)); cur = cur + cut + 1
        while cur < e and text[cur].isspace(): cur += 1
    out.append((cur, e))
    return [(a, b) for a, b in out if b > a]


def passages_for(text):
    sents = []
    for s, e in sentence_spans(text):
        sents += split_long(text, s, e)
    groups, cur = [], []
    for s, e in sents:
        if cur and (len(cur) >= MAX_SENT or e - cur[0][0] > MAX_CHARS):
            groups.append((cur[0][0], cur[-1][1])); cur = []
        cur.append((s, e))
    if cur:
        groups.append((cur[0][0], cur[-1][1]))
    return groups


def build_tables(best, cand, chosen):
    meta = cand.set_index("application_number")
    sec_rows, pas_rows = [], []
    for a in chosen:
        rec = best[a]
        for f in ALL_FIELDS:
            full = field_text(rec, f)
            if not full.strip():
                continue
            doc_id = f"{a}__{f}"
            sec_rows.append({"doc_id": doc_id, "application_number": a, "section_field": f, "full_text": full})
            for i, (s, e) in enumerate(passages_for(full)):
                pas_rows.append({"doc_id": doc_id, "application_number": a,
                                 "brand_name": meta.at[a, "brand_name"], "generic_name": meta.at[a, "generic_name"],
                                 "therapeutic_area": meta.at[a, "therapeutic_area"],
                                 "set_id": rec.get("set_id"), "spl_id": rec.get("id"),
                                 "effective_time": rec.get("effective_time"), "section_field": f,
                                 "passage_id": f"{doc_id}__p{i:03d}", "passage_index": i,
                                 "char_start": s, "char_end": e, "text": full[s:e]})
    return pd.DataFrame(sec_rows), pd.DataFrame(pas_rows)


# ---------------- stage 4: LLM-silver extraction + deterministic validation ----------------
PRIO = ["carcinogenesis_and_mutagenesis_and_impairment_of_fertility",
        "animal_pharmacology_and_or_toxicology", "pregnancy", "nonclinical_toxicology"]
SPECIES_NORM = [  # (regex on species_text, normalized) -- first match wins
    (r"cynomolgus", "cynomolgus monkey"), (r"minipig", "minipig"), (r"guinea pig", "guinea pig"),
    (r"hamster", "hamster"), (r"\bmonkeys?\b|\bprimates?\b|macaque", "monkey"),
    (r"\brats?\b", "rat"), (r"\bmice\b|\bmouse\b", "mouse"), (r"rabbit", "rabbit"),
    (r"\bdogs?\b|beagle", "dog")]
DOSE_ROLES = ["NOAEL", "LOAEL", "effect_dose", "no_effect_dose"]
EXPOSURE_BASES = ["AUC", "BSA", "Cmax", "mg/m2", "dose", ""]


def candidate_passages(secs, pas):
    """Animal-field passages with a species term and a digit; passages whose text is already
    contained in a higher-priority animal section of the same label (openFDA often repeats the
    13.1 subsection inside nonclinical_toxicology) are skipped to avoid duplicate findings."""
    keep, ndup = [], 0
    sec = secs.set_index(["application_number", "section_field"]).full_text
    for a, g in pas[pas.section_field.isin(PRIO)].groupby("application_number"):
        for i, f in enumerate(PRIO):
            earlier = [sec[(a, e)] for e in PRIO[:i] if (a, e) in sec.index]
            for r in g[g.section_field == f].itertuples():
                if not (SPECIES_RE.search(r.text) and re.search(r"\d", r.text)):
                    continue
                long_sents = [r.text[s:e] for s, e in sentence_spans(r.text) if e - s >= 40]
                if earlier and (any(r.text in t for t in earlier) or
                                (long_sents and all(any(ls in t for t in earlier) for ls in long_sents))):
                    ndup += 1; continue   # every substantive sentence already in a higher-priority section
                keep.append(r.passage_id)
    return keep, ndup


DOSE_UNIT_RE = re.compile(r"(mg|mcg|µg|ug|g|ng|IU|units?|U|mL|mmol)\s*(/|\bper\b)\s*(kg|m2|m\^2|m²|day|animal|week)", re.I)


EXTRACT_TOOL = {"name": "record_findings", "description": "Record animal-study findings stated in the passage.",
  "input_schema": {"type": "object", "properties": {"findings": {"type": "array", "items": {"type": "object",
    "properties": {
      "species_text": {"type": "string", "description": "species word exactly as written in the quote, e.g. 'rats', 'cynomolgus monkeys'"},
      "route": {"type": "string", "description": "oral, subcutaneous, intravenous, dermal, inhalation, dietary, or '' if not stated"},
      "duration_text": {"type": "string", "description": "study duration exactly as written in the quote (e.g. '2-year', '13 weeks', '6 months'); '' if not stated. Not gestation-day ranges."},
      "dose_value": {"type": "number", "description": "the dose as a number exactly as written in the quote"},
      "dose_unit": {"type": "string", "description": "e.g. mg/kg/day, mg/kg, mg/m2, mg/kg/week"},
      "dose_role": {"type": "string", "enum": DOSE_ROLES},
      "exposure_margin": {"type": ["number", "null"], "description": "the 'N times the human exposure/MRHD' multiple tied to this dose, exactly as written; null if none"},
      "exposure_basis": {"type": "string", "enum": EXPOSURE_BASES},
      "target_organs": {"type": "array", "items": {"type": "string"}},
      "quote": {"type": "string", "description": "exact contiguous copy of the passage text containing the species word, dose, margin and duration"}},
    "required": ["species_text", "route", "duration_text", "dose_value", "dose_unit", "dose_role",
                 "exposure_margin", "exposure_basis", "target_organs", "quote"]}}},
    "required": ["findings"]}}

EXTRACT_PROMPT = """You are annotating FDA drug-label text for a nonclinical toxicology benchmark.
Extract every quantitative ANIMAL study finding in the PASSAGE: a species, a dose (number + unit) and its role.
Rules:
- One finding per (species, study, dose) statement. A dose range stated as 'up to X' or 'at X' gives one finding for X.
- dose_role: NOAEL if the text calls it a NOAEL / no-observed-(adverse-)effect level; LOAEL only if the text explicitly says lowest-observed-adverse-effect level or lowest dose tested caused the effect; no_effect_dose if the text says there was no effect / no increase / no tumors at (or up to) that dose; effect_dose if effects were observed at that dose.
- exposure_margin: the multiple of human exposure linked to that dose (e.g. '9 times the MRHD' -> 9). exposure_basis: AUC if based on AUC/systemic exposure, mg/m2 or BSA if body-surface-area based, Cmax, dose if a mg/kg or mg comparison, '' if no margin.
- target_organs: organs/tissues/effects affected at that dose (e.g. 'liver', 'thyroid follicular cell tumors', 'embryofetal death'); [] if none.
- quote: copy EXACTLY (character-for-character) the shortest contiguous span of the passage that contains the species word, the dose number, the margin number and the duration. Do not paraphrase, do not fix typos, do not join separate pieces.
- Every number you output must appear verbatim in your quote. Do not compute or convert values.
- dose_value must be an administered ANIMAL dose with a dose unit (e.g. mg/kg/day, mg/m2, units/kg). Never put an exposure multiple ('50 times') in dose_value; if the passage gives only a multiple and no animal dose, do not record a finding.
- Ignore in vitro assays, genotoxicity tests without doses in animals, and human data. If there are no qualifying findings, return an empty list.

PASSAGE:
<<<{text}>>>"""


def num_forms(x):
    if x is None:
        return []
    x = float(x)
    forms = set()
    if x == int(x):
        i = int(x); forms |= {str(i), f"{i:,}"}
    else:
        s = repr(x).rstrip("0"); forms |= {s, s.lstrip("0") if s.startswith("0.") else s, f"{x:,}"}
    return forms


def num_in(x, quote):
    """True if a textual form of x appears in quote as a standalone number token."""
    for f in num_forms(x):
        for m in re.finditer(re.escape(f), quote):
            b = quote[m.start() - 1] if m.start() > 0 else " "
            e = quote[m.end()] if m.end() < len(quote) else " "
            if not (b.isdigit() or b in ".," and m.start() > 1 and quote[m.start() - 2].isdigit()) \
               and not (e.isdigit() or (e in ".," and m.end() + 1 < len(quote) and quote[m.end() + 1].isdigit())):
                return True
    return False


WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
           "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "twenty-four": 24, "twenty-six": 26}
DUR_RE = re.compile(r"(\d+(?:\.\d+)?|" + "|".join(sorted(WORDNUM, key=len, reverse=True)) +
                    r")[\s-]*(day|week|month|year)s?", re.I)
DUR_FACTOR = {"day": 1 / 7, "week": 1.0, "month": 52 / 12, "year": 52.0}


def duration_weeks(dt):
    m = DUR_RE.search(dt or "")
    if not m:
        return None, None
    n = m.group(1).lower()
    n = float(WORDNUM[n]) if n in WORDNUM else float(n)
    return round(n * DUR_FACTOR[m.group(2).lower()], 2), m.group(1)


def norm_species(st):
    for rx, n in SPECIES_NORM:
        if re.search(rx, st or "", re.I):
            return n
    return None


def locate_quote(quote, text):
    """Exact match, else whitespace-insensitive match (repair to the passage's own characters)."""
    i = text.find(quote)
    if quote and i >= 0:
        return i, i + len(quote), "exact"
    toks = quote.split()
    if not toks:
        return None
    m = re.search(r"\s+".join(re.escape(t) for t in toks), text)
    if m:
        return m.start(), m.end(), "repaired_whitespace"
    return None


def sentence_cover(text, s, e):
    """Expand [s,e) to whole sentences of the passage."""
    spans = sentence_spans(text)
    ss = [a for a, b in spans if a <= s] or [0]
    ee = [b for a, b in spans if b >= e] or [len(text)]
    return max(ss), min(ee)


def validate(item, text, log):
    loc = locate_quote(item.get("quote", ""), text)
    if loc is None:
        log["drop_quote_not_substring"] += 1; return None
    s, e, how = loc
    if how != "exact":
        log["repair_quote_whitespace"] += 1
    def ok(qs, qe, need_margin=True):
        q = text[qs:qe]
        if not num_in(item["dose_value"], q):
            return False
        if need_margin and item.get("exposure_margin") is not None and not num_in(item["exposure_margin"], q):
            return False
        if item.get("duration_text") and item["duration_text"] not in q:
            return False
        if item.get("species_text") and item["species_text"] not in q:
            return False
        return True
    if not ok(s, e):
        s2, e2 = sentence_cover(text, s, e)
        win = None
        if ok(s2, e2):
            win = (s2, e2)
        else:   # smallest window of consecutive passage sentences that contains everything
            sp_ = sentence_spans(text)
            for width in range(2, len(sp_) + 1):
                for k in range(len(sp_) - width + 1):
                    a_, b_ = sp_[k][0], sp_[k + width - 1][1]
                    if a_ <= s2 and b_ >= e2 and ok(a_, b_):
                        win = (a_, b_); break
                if win: break
        if win:
            s, e = win; log["repair_quote_expanded_to_sentence_window"] += 1
        else:
            # last resort for optional fields: null an unsupported margin / duration, keep core
            if ok(s, e, need_margin=False) and item.get("exposure_margin") is not None:
                item["exposure_margin"] = None; item["exposure_basis"] = ""; log["repair_margin_nulled"] += 1
            elif item.get("duration_text") and item["duration_text"] not in text[s:e] and num_in(item["dose_value"], text[s:e]) \
                    and item.get("species_text", "") in text[s:e]:
                item["duration_text"] = ""; log["repair_duration_nulled"] += 1
                if item.get("exposure_margin") is not None and not num_in(item["exposure_margin"], text[s:e]):
                    item["exposure_margin"] = None; item["exposure_basis"] = ""; log["repair_margin_nulled"] += 1
            if not ok(s, e):
                log["drop_numeric_or_species_not_in_quote"] += 1; return None
    q = text[s:e]
    sp = norm_species(item.get("species_text"))
    if not item.get("species_text") or sp is None or not SPECIES_RE.search(q):
        log["drop_species_missing_or_unmapped"] += 1; return None
    if not DOSE_UNIT_RE.search(item.get("dose_unit", "") or ""):
        log["drop_dose_unit_not_a_dose"] += 1; return None
    if item.get("dose_role") not in DOSE_ROLES:
        log["drop_bad_dose_role"] += 1; return None
    dw, dnum = duration_weeks(item.get("duration_text"))
    if item.get("duration_text") and dw is None:
        log["repair_duration_unparsed_nulled"] += 1
    basis = item.get("exposure_basis", "") if item.get("exposure_margin") is not None else ""
    return {"species": sp, "species_text": item["species_text"], "route": item.get("route", ""),
            "duration_text": item.get("duration_text", "") if dw is not None else "",
            "duration_weeks": dw, "dose_value": float(item["dose_value"]), "dose_unit": item.get("dose_unit", ""),
            "dose_role": item["dose_role"],
            "exposure_margin": None if item.get("exposure_margin") is None else float(item["exposure_margin"]),
            "exposure_basis": basis if basis in EXPOSURE_BASES else "",
            "target_organs": json.dumps(item.get("target_organs") or []),
            "quote": q, "quote_start": s, "quote_end": e}


BATCH_PROMPT_HEAD = EXTRACT_PROMPT.split("PASSAGE:")[0] + """The input below contains several PASSAGES, each tagged with an id. Treat each passage independently;
the quote must be copied from that passage alone, and every finding must carry its passage_id.

"""
BATCH_TOOL = json.loads(json.dumps(EXTRACT_TOOL))
BATCH_TOOL["input_schema"]["properties"]["findings"]["items"]["properties"]["passage_id"] = {"type": "string"}
BATCH_TOOL["input_schema"]["properties"]["findings"]["items"]["required"].append("passage_id")
PASSAGES_PER_REQUEST = 4


def _as_items(x):
    if isinstance(x, str):
        try: x = json.loads(x)
        except Exception: return []
    out = []
    for it in x or []:
        if isinstance(it, str):
            try: it = json.loads(it)
            except Exception: continue
        if isinstance(it, dict): out.append(it)
    return out


def annotate(pas, cand_ids, model):
    """Batches of PASSAGES_PER_REQUEST passages (same section) per Claude request, forced tool output."""
    from collections import Counter
    sub = pas[pas.passage_id.isin(cand_ids)].reset_index(drop=True)
    batches = []
    for _, g in sub.groupby("doc_id", sort=True):
        ids = g.passage_id.tolist()
        batches += [ids[i:i + PASSAGES_PER_REQUEST] for i in range(0, len(ids), PASSAGES_PER_REQUEST)]
    ptext = sub.set_index("passage_id").text
    reqs = [{"prompt": BATCH_PROMPT_HEAD + "\n\n".join(f"[passage_id={pid}]\n<<<{ptext[pid]}>>>" for pid in b),
             "model": model, "tools": [BATCH_TOOL], "tool_choice": {"type": "tool", "name": "record_findings"},
             "max_tokens": 8000} for b in batches]
    res = []
    for i in range(0, len(reqs), 200):
        res += host.llm(reqs[i:i + 200], max_concurrency=16)  # noqa: F821  (host = kernel object)
    return postprocess(pas, cand_ids, batches, res, model)


def make_batches(pas, cand_ids):
    sub = pas[pas.passage_id.isin(cand_ids)].reset_index(drop=True)
    batches = []
    for _, g in sub.groupby("doc_id", sort=True):
        ids = g.passage_id.tolist()
        batches += [ids[i:i + PASSAGES_PER_REQUEST] for i in range(0, len(ids), PASSAGES_PER_REQUEST)]
    return batches


def postprocess(pas, cand_ids, batches, res, model):
    """Deterministic validation/repair of raw LLM items (re-runnable without new LLM calls)."""
    from collections import Counter
    sub = pas[pas.passage_id.isin(cand_ids)].reset_index(drop=True)
    prow = sub.set_index("passage_id")
    log, rows, raw = Counter(), [], 0
    for r, b in zip(res, batches):
        if "error" in r or not r.get("tool_use"):
            log["llm_error_or_no_tool_batches"] += 1; continue
        if r.get("stop_reason") == "max_tokens":
            log["llm_truncated_batches"] += 1
        items = _as_items(r["tool_use"]["input"].get("findings"))
        raw += len(items)
        seen = set()
        for it in items:
            pid = it.get("passage_id")
            if pid not in b:
                log["drop_unknown_passage_id"] += 1; continue
            p = prow.loc[pid]
            try:
                float(it.get("dose_value"))
            except (TypeError, ValueError):
                log["drop_non_numeric_dose"] += 1; continue
            v = validate(dict(it), p.text, log)
            if v is None:
                continue
            key = (pid, v["species"], v["dose_value"], v["dose_unit"], v["dose_role"], v["quote_start"], v["quote_end"])
            if key in seen:
                log["drop_duplicate"] += 1; continue
            seen.add(key)
            rows.append({"application_number": p.application_number, "doc_id": p.doc_id,
                         "passage_id": pid, "study_id": "", **v,
                         "annotation_method": f"llm_silver:{model}:extract_v1+deterministic_validation",
                         "spot_check_status": ""})
    log["raw_items"] = raw; log["requests"] = len(batches)
    df = pd.DataFrame(rows)
    # cross-section dedup within an application: openFDA repeats subsection text in
    # nonclinical_toxicology; keep the finding from the highest-priority section (PRIO order)
    df["_prio"] = df.doc_id.str.split("__").str[1].map({f: i for i, f in enumerate(PRIO)})
    df = df.sort_values(["application_number", "_prio", "passage_id", "quote_start"])
    k = ["application_number", "species", "dose_value", "dose_unit", "dose_role", "exposure_margin"]
    dup = df.assign(_m=df.exposure_margin.fillna(-1)).duplicated(subset=k[:-1] + ["_m"], keep="first")
    log["drop_cross_section_duplicate"] = int(dup.sum())
    df = df[~dup].drop(columns="_prio").reset_index(drop=True)
    df.insert(0, "finding_id", [f"F{i:04d}" for i in range(len(df))])
    return df, log, res


# ---------------- stage 5: seeded stratified spot-check by a second, differently-prompted Claude pass ----------------
SPOT_N = 70
SPOT_FIELDS = ["species", "route", "duration", "dose_value", "dose_unit", "dose_role",
               "exposure_margin", "exposure_basis", "target_organs"]
ADJ_TOOL = {"name": "adjudicate", "input_schema": {"type": "object", "properties": {
    "is_valid_animal_dose_finding": {"type": "boolean"},
    **{f"{f}_correct": {"type": "boolean"} for f in SPOT_FIELDS},
    **{f"{f}_corrected": {"type": "string", "description": "correct value if wrong, else ''"} for f in SPOT_FIELDS},
    "comment": {"type": "string"}},
    "required": ["is_valid_animal_dose_finding"] + [f"{f}_correct" for f in SPOT_FIELDS] +
                [f"{f}_corrected" for f in SPOT_FIELDS] + ["comment"]}}
ADJ_PROMPT = """Act as a strict adjudicator auditing a structured record that another annotator derived from an FDA label.
Judge the record ONLY against the SOURCE QUOTE (the surrounding PASSAGE is given for context). Do not use outside knowledge.
For each field decide whether the recorded value is supported by the quote. Conventions:
- dose_role: NOAEL = text names a NOAEL / no-(adverse-)effect level; LOAEL = text explicitly names a lowest-(adverse-)effect level or says the lowest dose tested caused the effect; no_effect_dose = no effect / no increase stated at or up to the dose; effect_dose = effects observed at the dose.
- exposure_margin = the multiple of human exposure tied to this dose (null if the quote has none); exposure_basis = AUC, BSA/mg/m2, Cmax, dose, or '' when no margin.
- duration = study length (null if not stated with a number); route '' if not stated is acceptable.
- target_organs = affected organs/effects at this dose ([] acceptable for no-effect doses).
Mark is_valid_animal_dose_finding=false if the record does not describe an animal dose actually stated in the quote.

SOURCE QUOTE:
<<<{quote}>>>

PASSAGE:
<<<{passage}>>>

RECORD:
species={species} (text: '{species_text}'); route='{route}'; duration='{duration_text}' ({duration_weeks} weeks);
dose_value={dose_value}; dose_unit='{dose_unit}'; dose_role={dose_role};
exposure_margin={exposure_margin}; exposure_basis='{exposure_basis}'; target_organs={target_organs}"""


def stratified_sample(find, pas, n=SPOT_N, seed=SEED):
    ta = pas.drop_duplicates("application_number").set_index("application_number").therapeutic_area
    f = find.assign(_ta=find.application_number.map(ta))
    groups = sorted(f.groupby("_ta").groups.items())
    per = {k: max(1, round(n * len(v) / len(f))) for k, v in groups}
    while sum(per.values()) < n:    # top up deterministic (largest stratum first)
        per[max(per, key=lambda k: len(f[f._ta == k]) - per[k])] += 1
    out = []
    for k, _ in groups:
        g = f[f._ta == k].sort_values("finding_id")
        out.append(g.sample(n=min(per[k], len(g)), random_state=seed))
    return pd.concat(out).drop(columns="_ta")


def spot_check(find, pas, model):
    smp = stratified_sample(find, pas)
    ptext = pas.set_index("passage_id").text
    reqs = [{"prompt": ADJ_PROMPT.format(passage=ptext[r.passage_id], **{k: getattr(r, k) for k in
             ["quote", "species", "species_text", "route", "duration_text", "duration_weeks", "dose_value",
              "dose_unit", "dose_role", "exposure_margin", "exposure_basis", "target_organs"]}),
             "model": model, "tools": [ADJ_TOOL], "tool_choice": {"type": "tool", "name": "adjudicate"},
             "max_tokens": 3000} for r in smp.itertuples()]
    res = host.llm(reqs, max_concurrency=16)  # noqa: F821
    rows = []
    for r, (_, f) in zip(res, smp.iterrows()):
        if "error" in r or not r.get("tool_use"):
            rows.append({"finding_id": f.finding_id, "adjudication_error": True}); continue
        d = dict(r["tool_use"]["input"]); d["finding_id"] = f.finding_id; rows.append(d)
    adj = pd.DataFrame(rows)
    return smp, adj, res


def apply_spot_check(find, adj, log):
    """confirmed: valid + all fields correct; rejected: not a valid finding (row kept, flagged);
    corrected: valid but >=1 field wrong. Corrections are applied only to categorical/text fields or to
    numeric fields whose corrected value literally appears in the quote (else the numeric field is nulled
    where nullable, or the finding is rejected)."""
    find = find.copy().set_index("finding_id")
    for a in adj.itertuples():
        if getattr(a, "adjudication_error", False) is True:
            log["spot_adjudication_error"] += 1; continue
        fid = a.finding_id
        if not a.is_valid_animal_dose_finding:
            find.at[fid, "spot_check_status"] = "rejected"; continue
        wrong = [f for f in SPOT_FIELDS if not getattr(a, f"{f}_correct")]
        if not wrong:
            find.at[fid, "spot_check_status"] = "confirmed"; continue
        q = find.at[fid, "quote"]; status = "corrected"
        for f in wrong:
            c = (getattr(a, f"{f}_corrected") or "").strip().strip("'\"").strip()
            if f in ("dose_value", "exposure_margin"):
                try:
                    cv = float(c.replace(",", "")) if c and c.lower() not in ("null", "none") else None
                except ValueError:
                    cv = None
                if cv is not None and num_in(cv, q):
                    find.at[fid, f] = cv
                elif f == "exposure_margin":
                    find.at[fid, f] = None; find.at[fid, "exposure_basis"] = ""
                else:
                    status = "rejected"
            elif f == "duration":
                dw, _ = duration_weeks(c)
                if dw is not None and c in q:
                    find.at[fid, "duration_text"] = c; find.at[fid, "duration_weeks"] = dw
                else:
                    find.at[fid, "duration_text"] = ""; find.at[fid, "duration_weeks"] = None
            elif f == "species":
                n = norm_species(c)
                if n: find.at[fid, "species"] = n
                else: status = "rejected"
            elif f == "dose_role":
                if c in DOSE_ROLES: find.at[fid, "dose_role"] = c
                else: status = "rejected"
            elif f == "exposure_basis":
                find.at[fid, "exposure_basis"] = c if c in EXPOSURE_BASES else find.at[fid, "exposure_basis"]
            elif f == "target_organs":
                try:
                    lst = json.loads(c if c.startswith("[") else "x")
                    find.at[fid, "target_organs"] = json.dumps([str(x) for x in lst])
                except Exception:
                    log["spot_target_organs_correction_not_list_kept_original"] += 1
            elif f == "dose_unit":
                if DOSE_UNIT_RE.search(c): find.at[fid, "dose_unit"] = c
                else: status = "rejected"
            else:
                find.at[fid, f] = c
        find.at[fid, "spot_check_status"] = status
    return find.reset_index()


def agreement_table(adj):
    a = adj[adj.get("adjudication_error", pd.Series(False, index=adj.index)) != True]
    rows = [{"field": "finding_valid", "n": len(a), "agree": int(a.is_valid_animal_dose_finding.sum())}]
    v = a[a.is_valid_animal_dose_finding]
    for f in SPOT_FIELDS:
        rows.append({"field": f, "n": len(v), "agree": int(v[f"{f}_correct"].sum())})
    t = pd.DataFrame(rows); t["agreement_rate"] = (t.agree / t.n).round(3)
    return t


# ---------------- driver ----------------
def main(out_dir="."):
    from collections import Counter
    import os
    best = sweep()
    cand, chosen = select(best)
    secs, pas = build_tables(best, cand, chosen)
    full = secs.set_index("doc_id").full_text
    assert all(full[r.doc_id][r.char_start:r.char_end] == r.text for r in pas.itertuples())
    cands, ndup = candidate_passages(secs, pas)
    model = host.reasoning_model()  # noqa: F821
    find, log, raw = annotate(pas, cands, model)
    log["candidate_passages"] = len(cands); log["skipped_duplicate_passages"] = ndup
    smp, adj, ares = spot_check(find, pas, model)
    agr = agreement_table(adj)
    find = apply_spot_check(find, adj, log)
    cols = ["finding_id", "application_number", "doc_id", "passage_id", "study_id", "species", "species_text",
            "route", "duration_weeks", "duration_text", "dose_value", "dose_unit", "dose_role", "exposure_margin",
            "exposure_basis", "target_organs", "quote", "quote_start", "quote_end", "annotation_method",
            "spot_check_status"]
    find = find[cols]
    man = manifest(best, cand, chosen, secs, pas, find)
    for name, df in [("corpus_passages.csv", pas), ("corpus_sections.csv", secs), ("silver_findings.csv", find),
                     ("corpus_manifest.csv", man), ("selection_candidates.csv", cand),
                     ("openfda_query_log.csv", pd.DataFrame(QUERY_LOG)),
                     ("spot_check_adjudications.csv", adj), ("spot_check_agreement.csv", agr)]:
        df.to_csv(os.path.join(out_dir, name), index=False, encoding="utf-8")
    return dict(best=best, cand=cand, chosen=chosen, secs=secs, pas=pas, find=find, log=log, adj=adj, agr=agr, man=man)


def manifest(best, cand, chosen, secs, pas, find):
    meta = cand.set_index("application_number")
    rows = []
    for a in chosen:
        rec = best[a]
        rows.append({"application_number": a, "application_type": a[:3],
                     "brand": meta.at[a, "brand_name"], "generic": meta.at[a, "generic_name"],
                     "therapeutic_area": meta.at[a, "therapeutic_area"],
                     "ta_assignment": f"openfda.pharm_class_epc contains '{meta.at[a, 'ta_basis_class']}' (first match in CLASS_TA order)",
                     "set_id": rec.get("set_id"), "spl_id": rec.get("id"), "version": rec.get("version"),
                     "effective_time": rec.get("effective_time"),
                     "n_quant_sentences_selection": int(meta.at[a, "n_quant_sentences"]),
                     "n_passages": int((pas.application_number == a).sum()),
                     "n_findings": int((find.application_number == a).sum()),
                     "sections_present": ";".join(secs[secs.application_number == a].section_field)})
    return pd.DataFrame(rows)

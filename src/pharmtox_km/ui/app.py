"""Split-pane Reviewer Workbench (Streamlit).

Left pane : source document text with highlighted provenance spans (selected finding in orange,
            other findings in yellow, retrieved passages in blue).
Right pane: structured findings (editable, saved to DB and re-audited), live audit gauge (UCR /
            unverified rate), TOI-RAG query, cross-NDA precedent search, minute upload.

Talks to the database directly through :mod:`pharmtox_km.services` (``DATABASE_URL`` or the SQLite
default). Run:  ``streamlit run src/pharmtox_km/ui/app.py``
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # allow running from a source checkout

from pharmtox_km import services  # noqa: E402
from pharmtox_km.db.session import get_database_url, get_engine, session_scope  # noqa: E402


def highlight(text: str, spans: list[tuple[int, int, str]]) -> str:
    """HTML with <mark> for (start, end, color) spans; offsets index ``text``. Overlaps resolved by first span."""
    spans = sorted((max(0, s), min(len(text), e), c) for s, e, c in spans if e > s)
    out, pos = [], 0
    for s, e, c in spans:
        if s < pos:
            s = pos
        if s >= e:
            continue
        out.append(html.escape(text[pos:s]))
        out.append(f'<mark style="background:{c};padding:0 1px">{html.escape(text[s:e])}</mark>')
        pos = e
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\f", "<hr/>").replace("\n", "<br/>")


def gauge(value: float, title: str):
    import plotly.graph_objects as go

    fig = go.Figure(go.Indicator(mode="gauge+number", value=round(100 * value, 1), number={"suffix": "%"},
                                 title={"text": title},
                                 gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#d62728" if value > 0 else "#2ca02c"},
                                        "steps": [{"range": [0, 5], "color": "#e5f5e0"}, {"range": [5, 20], "color": "#fff7bc"},
                                                  {"range": [20, 100], "color": "#fee0d2"}]}))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def main() -> None:
    st.set_page_config(page_title="pharmtox-km-copilot workbench", layout="wide")
    engine = get_engine()
    st.sidebar.title("pharmtox-km-copilot")
    st.sidebar.caption(f"DB: {get_database_url().split('@')[-1]}")
    provider = st.sidebar.selectbox("Extraction provider", ["mock", "ollama"], index=0)
    mode = st.sidebar.selectbox("Decoding mode", ["schema", "free"], index=0)

    with st.sidebar.expander("Ingest document (PDF or text)"):
        up = st.file_uploader("File", type=["pdf", "txt"], key="ingest_file")
        app_no = st.text_input("Application number", key="ingest_app")
        brand = st.text_input("Brand name", key="ingest_brand")
        if st.button("Ingest", key="ingest_btn") and up is not None:
            with session_scope(engine) as s:
                res = services.ingest(s, content=up.getvalue(), filename=up.name, application_number=app_no or None,
                                      brand_name=brand)
            st.success(f"Ingested {res['doc_id']}: {res['n_pages']} page(s), {res['n_spans']} spans")

    with st.sidebar.expander("Upload meeting minutes"):
        mup = st.file_uploader("Minutes (.txt)", type=["txt", "md"], key="min_file")
        mapp = st.text_input("Application number", key="min_app")
        if st.button("Parse & store", key="min_btn") and mup is not None:
            with session_scope(engine) as s:
                res = services.store_minutes(s, mup.getvalue().decode("utf-8", errors="replace"), mapp or None, mup.name)
            st.success(f"{len(res['decisions'])} decisions, {len(res['action_items'])} action items captured")

    with session_scope(engine) as s:
        apps = services.list_applications(s)
    app_options = ["(all)"] + [a["application_number"] for a in apps]
    sel_app = st.sidebar.selectbox("Application", app_options)
    app_filter = None if sel_app == "(all)" else sel_app

    with session_scope(engine) as s:
        docs = [d for d in services.list_documents(s, app_filter) if d["source_kind"] != "minutes"]
        findings = services.list_findings(s, app_filter)
        summary = services.audit_summary(s, app_filter)

    left, right = st.columns([1.1, 1])
    with right:
        st.subheader("Structured findings")
        if findings:
            cols = ["id", "application_number", "study_id", "species", "route", "duration_weeks", "dose_value", "dose_unit",
                    "dose_role", "noael_value", "noael_unit", "exposure_margin", "exposure_basis", "target_organs",
                    "audit_status", "reviewer_note"]
            df = pd.DataFrame(findings)[cols]
            df["target_organs"] = df["target_organs"].apply(lambda v: "; ".join(v))
            edited = st.data_editor(df, key="findings_editor", disabled=["id", "application_number", "audit_status"],
                                    use_container_width=True, hide_index=True)
            if st.button("Save edits & re-audit"):
                n = 0
                with session_scope(engine) as s:
                    for orig, new in zip(df.to_dict("records"), edited.to_dict("records")):
                        changes = {k: v for k, v in new.items() if k not in ("id", "application_number", "audit_status") and v != orig[k]}
                        if changes:
                            services.update_finding(s, int(new["id"]), changes)
                            n += 1
                st.success(f"Saved {n} edited finding(s)")
                st.rerun()
            sel_id = st.selectbox("Highlight finding", [f["id"] for f in findings])
        else:
            st.info("No findings yet. Run `python scripts/fetch_project2_data.py --offline-demo` or a query below with 'persist'.")
            sel_id = None
        st.plotly_chart(gauge(summary["unverified_rate"], "Unverified findings (audit)"), use_container_width=True)

        st.subheader("TOI-RAG query")
        q = st.text_input("Question", "NOAEL and target organ findings in the repeat-dose study")
        persist = st.checkbox("Persist extracted findings", value=False)
        if st.button("Run query"):
            with session_scope(engine) as s:
                st.session_state["last_query"] = services.run_query(s, q, app_filter, 5, provider, mode, persist=persist)
        res = st.session_state.get("last_query")
        if res:
            if res.get("error"):
                st.error(res["error"])
            st.plotly_chart(gauge(res["ucr"] or 0.0, "Query UCR (claim level)"), use_container_width=True)
            st.dataframe(pd.DataFrame(res["findings"]), use_container_width=True)

        st.subheader("Cross-NDA precedent search")
        c1, c2, c3 = st.columns(3)
        organ = c1.text_input("Organ / finding", "liver")
        species = c2.text_input("Species", "")
        maxw = c3.number_input("Max duration (weeks)", min_value=0.0, value=0.0)
        if st.button("Search precedents"):
            with session_scope(engine) as s:
                prec = services.search_precedents(s, organ or None, species or None, None, maxw or None)
            st.dataframe(pd.DataFrame(prec)[["application_number", "brand_name", "species", "dose_value", "dose_unit",
                                              "dose_role", "duration_weeks", "target_organs", "audit_status"]]
                         if prec else pd.DataFrame(), use_container_width=True)

        with st.expander("Meeting minutes"):
            with session_scope(engine) as s:
                mins = services.list_minutes(s, app_filter)
            for m in mins:
                st.markdown(f"**{m['title'] or 'Minutes'}** ({m['meeting_date'] or 'undated'}) - attendees: {', '.join(m['attendees'])}")
                if m["decisions"]:
                    st.markdown("Decisions: " + " | ".join(d["text"] for d in m["decisions"]))
                if m["action_items"]:
                    st.dataframe(pd.DataFrame(m["action_items"])[["description", "owner", "due_date", "status"]], hide_index=True)

    with left:
        st.subheader("Source document")
        if not docs:
            st.info("No documents ingested.")
            return
        sel_finding = next((f for f in findings if f["id"] == sel_id), None)
        default_doc = 0
        with session_scope(engine) as s:
            if sel_finding and sel_finding.get("source_span_id"):
                for i, d in enumerate(docs):
                    full = services.get_document(s, d["doc_id"])
                    if any(sp["span_id"] == sel_finding["source_span_id"] for sp in full["spans"]):
                        default_doc = i
                        break
        doc_id = st.selectbox("Document", [d["doc_id"] for d in docs], index=default_doc)
        with session_scope(engine) as s:
            doc = services.get_document(s, doc_id)
        spans: list[tuple[int, int, str]] = []
        finding_span_ids = {f["source_span_id"]: f["id"] for f in findings if f.get("source_span_id")}
        res = st.session_state.get("last_query") or {}
        hit_ids = {h["span_id"] for h in res.get("hits", [])}
        for sp in doc["spans"]:
            if sel_finding and sp["span_id"] == sel_finding.get("source_span_id"):
                # highlight the exact quote inside the provenance span when available
                quote = sel_finding.get("quote") or ""
                rel = sp["text"].find(quote) if quote else -1
                if rel >= 0 and quote != sp["text"]:
                    spans.append((sp["start_char"] + rel, sp["start_char"] + rel + len(quote), "#ffa94d"))
                else:
                    spans.append((sp["start_char"], sp["end_char"], "#ffa94d"))
            elif sp["span_id"] in finding_span_ids:
                spans.append((sp["start_char"], sp["end_char"], "#fff3a3"))
            elif sp["span_id"] in hit_ids:
                spans.append((sp["start_char"], sp["end_char"], "#cfe8ff"))
        st.caption(f"{doc['title']} - {doc['n_pages']} page(s); page offsets: {json.dumps(doc['page_offsets'])}")
        st.markdown(f'<div style="font-family:Georgia,serif;font-size:0.95rem;line-height:1.5;max-height:75vh;overflow-y:auto;'
                    f'border:1px solid #ddd;padding:0.75rem">{highlight(doc["full_text"], spans)}</div>', unsafe_allow_html=True)
        if sel_finding and sel_finding.get("source_span_id"):
            sp = next((x for x in doc["spans"] if x["span_id"] == sel_finding["source_span_id"]), None)
            if sp:
                st.caption(f"Provenance: {sp['doc_id']} page {sp['page_number']} chars {sp['start_char']}-{sp['end_char']}")


if __name__ == "__main__":
    main()

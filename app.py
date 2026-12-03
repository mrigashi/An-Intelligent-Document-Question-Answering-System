"""
PDF RAG Q&A System — with evaluation tab
Run:  streamlit run app.py
Keys: set COHERE_API_KEY / GROQ_API_KEY env vars, or paste them in the sidebar.
"""
import hashlib
import os

import cohere
import pandas as pd
import streamlit as st
from groq import Groq

import evaluation as ev
import rag_core as rc

st.set_page_config(page_title="An Intelligent Document Question Answering System Using Generative AI",
                   layout="wide")
st.title("An Intelligent Document Question Answering System Using Generative AI")

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")
    cohere_key = st.text_input("Cohere API Key", type="password",
                               value=os.environ.get("COHERE_API_KEY", ""))
    groq_key = st.text_input("Groq API Key", type="password",
                             value=os.environ.get("GROQ_API_KEY", ""))
    st.markdown("---")
    chunk_size = st.slider("Chunk size (chars)", 200, 1500, 800, step=100)
    chunk_overlap = st.slider("Chunk overlap (chars)", 0, 300, 100, step=50)
    top_k = st.slider("Top-K chunks", 1, 8, 4)
    if st.button("List my available Groq models") and groq_key:
        try:
            st.code("\n".join(sorted(m.id for m in Groq(api_key=groq_key).models.list().data)))
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not list models: {e}")
    st.markdown("---")
    gen_model = st.text_input("Generation model (Groq)", rc.GROQ_MODEL)
    judge_model = st.text_input("Judge model (Groq)", rc.GROQ_JUDGE_MODEL,
                                help="Use a stronger model than the generator, or scores are unreliable.")
    st.caption(f"Embeddings: {rc.COHERE_EMBED_MODEL}")


# ─── Index building (cached: runs only when file or chunk params change) ──────
def ensure_index(co, file_bytes: bytes, size: int, overlap: int) -> rc.RagIndex:
    key = f"{hashlib.sha256(file_bytes).hexdigest()}|{size}|{overlap}|{rc.COHERE_EMBED_MODEL}"
    if st.session_state.get("index_key") == key:
        return st.session_state["rag"]

    with st.spinner("Extracting text…"):
        pages = rc.extract_pages(file_bytes)
    if not pages:
        raise ValueError("No text found — the PDF may be scanned/image-only (needs OCR).")
    chunks = rc.chunk_pages(pages, size, overlap)
    bar = st.progress(0, text=f"Embedding {len(chunks)} chunks…")
    rag = rc.build_rag_index(co, chunks, progress_cb=lambda f: bar.progress(f))
    bar.empty()

    st.session_state.update(index_key=key, rag=rag, pages=pages, n_pages=len(pages),
                            eval_df=None, eval_summary=None)
    return rag


uploaded = st.file_uploader("Upload a PDF", type="pdf")
rag = None
co = None
if uploaded:
    if not cohere_key:
        st.error("Enter your Cohere API key in the sidebar.")
    else:
        co = cohere.ClientV2(api_key=cohere_key)
        try:
            rag = ensure_index(co, uploaded.getvalue(), chunk_size, chunk_overlap)
            st.success(f"Indexed {len(rag.chunks)} chunks from {st.session_state['n_pages']} pages.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Indexing failed: {e}")

tab_ask, tab_eval = st.tabs(["Ask", "Evaluate"])

# ─── Ask tab ──────────────────────────────────────────────────────────────────
with tab_ask:
    if rag is None:
        st.info("Upload a PDF to get started.")
    else:
        def _use_suggestion(s: str):
            st.session_state["question"] = s

        query = st.text_input("Your question", key="question",
                              placeholder="e.g. What methodology is used?")
        st.caption("Try:")
        sug_cols = st.columns(4)
        for i, s in enumerate(["What is the main topic?", "Summarise the key findings.",
                               "What methodology is used?", "What are the conclusions?"]):
            sug_cols[i].button(s, key=f"sug_{i}", on_click=_use_suggestion, args=(s,))

        if st.button("Ask", type="primary", disabled=not query.strip()):
            if not groq_key:
                st.error("Enter your Groq API key in the sidebar.")
            else:
                try:
                    with st.spinner("Retrieving + generating…"):
                        hits = rc.retrieve(co, query, rag.chunks, rag.index, top_k)
                        answer = rc.generate_answer(Groq(api_key=groq_key), query, hits, gen_model)
                    st.markdown("**Answer**")
                    with st.container(border=True):
                        st.markdown(answer)   # no unsafe_allow_html: PDF/LLM text can't inject HTML
                    with st.expander(f"Retrieved context ({len(hits)} chunks)"):
                        for n, (c, score) in enumerate(hits, 1):
                            st.caption(f"[{n}] page {c.page} · cosine {score:.3f}")
                            st.text(c.text)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Error: {e}")

# ─── Evaluate tab ─────────────────────────────────────────────────────────────
with tab_eval:
    if rag is None:
        st.info("Upload a PDF first.")
    else:
        st.markdown(
            "Scores retrieval (Hit@k, MRR), generation (faithfulness, correctness) and "
            "abstention on out-of-document questions."
        )
        c1, c2 = st.columns(2)
        source = c1.radio("Question source", ["Synthetic (LLM-generated)", "My own CSV"])
        n_q = c2.slider("Number of synthetic questions", 5, 40, 15) if source.startswith("Synthetic") else None
        include_ood = c2.checkbox("Include out-of-document questions", value=True)
        csv_file = st.file_uploader("CSV: question, reference_answer (optional), gold_page (optional)",
                                    type="csv") if source == "My own CSV" else None

        if st.button("Run evaluation", type="primary"):
            if not groq_key:
                st.error("Enter your Groq API key in the sidebar.")
            elif source == "My own CSV" and csv_file is None:
                st.error("Upload a CSV.")
            else:
                try:
                    groq_client = Groq(api_key=groq_key)
                    if source.startswith("Synthetic"):
                        bar = st.progress(0, text="Generating questions…")
                        items = ev.generate_eval_set(groq_client, rag.chunks, n_q, judge_model,
                                                     progress_cb=lambda f: bar.progress(f))
                        bar.empty()
                        if not items:
                            raise ValueError("Could not generate questions (is the judge model name valid?).")
                    else:
                        items = ev.load_manual_eval_set(pd.read_csv(csv_file))
                    if include_ood:
                        items += ev.ood_items()

                    bar = st.progress(0, text=f"Evaluating {len(items)} questions…")
                    df = ev.run_evaluation(co, groq_client, rag, items, top_k, gen_model, judge_model,
                                           progress_cb=lambda f: bar.progress(f))
                    bar.empty()
                    st.session_state["eval_df"] = df
                    st.session_state["eval_summary"] = ev.summarize(df, top_k)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Evaluation failed: {e}")

        if st.session_state.get("eval_df") is not None:
            summary = st.session_state["eval_summary"]
            st.subheader("Summary")
            metric_items = [(k_, v) for k_, v in summary.items() if not k_.startswith("n_")]
            cols = st.columns(4)
            for i, (name, val) in enumerate(metric_items):
                shown = "n/a" if pd.isna(val) else (f"{val:.2f}s" if name.endswith("(s)") else f"{val:.2f}")
                cols[i % 4].metric(name, shown)
            st.caption(f"{summary['n_answerable']} answerable · {summary['n_out_of_doc']} out-of-document")
            st.subheader("Per-question results")
            df = st.session_state["eval_df"]
            st.dataframe(df, use_container_width=True)
            st.download_button("Download results CSV", df.to_csv(index=False).encode(),
                               "rag_eval_results.csv", "text/csv")


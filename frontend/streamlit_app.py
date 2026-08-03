"""
Streamlit frontend for the Medical Literature RAG system.

Talks to the FastAPI backend over HTTP (BACKEND_URL). Three tabs:
  1. Upload & Index   - upload PubMed PDFs, pick an embedding model
  2. Ask a Question   - citation-aware Q&A over the indexed corpus
  3. Evaluation        - run/inspect the RAGAS benchmark across models

Run with:
    streamlit run frontend/streamlit_app.py
"""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

EMBEDDING_MODELS = [
    "BAAI/bge-large-en-v1.5",
    "intfloat/e5-large-v2",
    "all-MiniLM-L6-v2",
]

st.set_page_config(page_title="Medical Literature RAG", layout="wide")
st.title("🩺 Medical Literature RAG")
st.caption(
    "Upload PubMed PDFs, ask grounded questions with inline citations, and "
    "benchmark embedding models with RAGAS."
)

tab_upload, tab_ask, tab_eval = st.tabs(["📤 Upload & Index", "💬 Ask a Question", "📊 Evaluation"])

# ----------------------------------------------------------------------
# Tab 1 — Upload & Index
# ----------------------------------------------------------------------
with tab_upload:
    st.subheader("Upload medical PDFs")
    embedding_model_upload = st.selectbox(
        "Embedding model for indexing", EMBEDDING_MODELS, key="embed_upload"
    )
    files = st.file_uploader(
        "Select one or more PubMed PDF files", type=["pdf"], accept_multiple_files=True
    )

    if st.button("Index documents", type="primary", disabled=not files):
        progress = st.progress(0.0, text="Starting...")
        for i, file in enumerate(files):
            resp = requests.post(
                f"{BACKEND_URL}/ingest",
                files={"file": (file.name, file.getvalue(), "application/pdf")},
                data={"embedding_model": embedding_model_upload},
            )
            if resp.ok:
                data = resp.json()
                st.success(f"{file.name}: indexed {data['num_chunks']} chunks into {data['collection']}")
            else:
                st.error(f"{file.name}: failed — {resp.text}")
            progress.progress((i + 1) / len(files), text=f"Indexed {i + 1}/{len(files)}")

    st.divider()
    st.subheader("Index status")
    if st.button("Refresh collection stats"):
        try:
            stats = requests.get(f"{BACKEND_URL}/query/collections").json()
            st.dataframe(pd.DataFrame(stats).T, use_container_width=True)
        except requests.exceptions.ConnectionError:
            st.warning("Backend not reachable. Is FastAPI running?")

# ----------------------------------------------------------------------
# Tab 2 — Ask a Question
# ----------------------------------------------------------------------
with tab_ask:
    st.subheader("Ask a question grounded in your indexed papers")
    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_area("Question", placeholder="e.g. What adverse events were reported?")
    with col2:
        embedding_model_query = st.selectbox("Embedding model", EMBEDDING_MODELS, key="embed_query")
        top_k = st.slider("Passages to retrieve (top-k)", 1, 10, 5)

    if st.button("Ask", type="primary", disabled=not question):
        with st.spinner("Retrieving passages and generating answer..."):
            resp = requests.post(
                f"{BACKEND_URL}/query",
                json={"question": question, "embedding_model": embedding_model_query, "top_k": top_k},
            )
        if resp.ok:
            data = resp.json()
            st.markdown("### Answer")
            st.markdown(data["answer"])
            st.caption(
                f"Retrieval: {data['retrieval_latency_ms']} ms · "
                f"Generation: {data['generation_latency_ms']} ms · "
                f"Model: {data['embedding_model']}"
            )

            st.markdown("### Supporting passages")
            for c in data["citations"]:
                with st.expander(f"{c['marker']} {c['source']} — p.{c['page']} (score {c['score']})"):
                    st.write(c["text"])
        else:
            st.error(resp.text)

# ----------------------------------------------------------------------
# Tab 3 — Evaluation dashboard
# ----------------------------------------------------------------------
with tab_eval:
    st.subheader("Embedding model benchmark (RAGAS)")
    st.caption(
        "Runs every question in the evaluation set through each selected "
        "embedding model and scores Recall@5, Faithfulness, Answer "
        "Correctness, and Hallucination Rate."
    )

    selected_models = st.multiselect(
        "Models to compare", EMBEDDING_MODELS, default=EMBEDDING_MODELS
    )
    eval_set_path = st.text_input(
        "Evaluation set path", value="./data/sample_eval_set/eval_questions.json"
    )

    if st.button("Run evaluation", type="primary", disabled=not selected_models):
        with st.spinner("Running RAGAS evaluation — this can take a while..."):
            resp = requests.post(
                f"{BACKEND_URL}/evaluate",
                json={"embedding_models": selected_models, "eval_set_path": eval_set_path, "top_k": 5},
            )
        if resp.ok:
            data = resp.json()
            df = pd.DataFrame(data["results"])
            st.session_state["eval_df"] = df
            st.success(f"Done. Raw results saved to {data['report_path']}")
        else:
            st.error(resp.text)

    if "eval_df" in st.session_state:
        df = st.session_state["eval_df"]
        st.markdown("### Results table")
        st.dataframe(df.set_index("embedding_model"), use_container_width=True)

        st.markdown("### Comparison chart")
        chart_df = df.set_index("embedding_model")[
            ["recall_at_5", "faithfulness", "answer_correctness", "hallucination_rate"]
        ]
        st.bar_chart(chart_df)

        best_recall = df.loc[df["recall_at_5"].idxmax(), "embedding_model"]
        best_faithful = df.loc[df["faithfulness"].idxmax(), "embedding_model"]
        st.info(f"Highest Recall@5: **{best_recall}** · Highest Faithfulness: **{best_faithful}**")

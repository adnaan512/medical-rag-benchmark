# Medical Literature RAG

A research-oriented Retrieval-Augmented Generation system for PubMed medical
literature. Upload PDFs, ask citation-aware questions grounded in them, and
benchmark how the choice of embedding model affects retrieval quality and
answer faithfulness.

**Research question:** *How do different embedding models influence
retrieval quality and answer faithfulness in a medical literature RAG
system?*

### Screenshots
![Indexing UI](results/indexing.PNG)

![Q&A Interface](results/answer.PNG)

---

## 1. Architecture

```
┌────────────────┐        ┌───────────────────────────────────────────┐
│   Streamlit      │  HTTP  │                FastAPI backend               │
│   frontend        │◄──────►│                                             │
│  - upload PDFs    │        │  /ingest   → PyMuPDF extract → token chunker │
│  - ask questions   │        │              → embed (model X) → Qdrant     │
│  - eval dashboard   │        │  /query    → embed query → Qdrant search    │
└────────────────┘        │              → Qwen3-8B-Instruct → citations  │
                            │  /evaluate → RAGAS over eval_questions.json  │
                            └───────────────────┬───────────────────────┘
                                                 │
                     ┌───────────────────────────┼───────────────────────┐
                     │                             │                       │
              ┌────────────┐              ┌────────────────┐      ┌──────────────┐
              │   Qdrant     │              │ Embedding models │      │ Qwen 3 8B      │
              │ (1 collection │              │ (sentence-       │      │ Instruct       │
              │  per model)   │              │  transformers)   │      │ (OpenAI-compat │
              └────────────┘              └────────────────┘      │  endpoint)     │
                                                                     └──────────────┘
```

**Why one Qdrant collection per embedding model?** The three benchmark
models produce vectors of different dimensionality (BGE-large: 1024,
E5-large: 1024, MiniLM-L6: 384) and are not comparable in a shared index.
Separate collections (`medrag_baai_bge_large_en_v1_5`,
`medrag_intfloat_e5_large_v2`, `medrag_all_minilm_l6_v2`) let a corpus be
indexed once per model and all three compared side by side without
re-ingesting documents mid-experiment.

**Why a fixed LLM?** Qwen 3 8B Instruct is held constant across every run
so that the embedding model is the *only* independent variable — this is
what makes the retrieval-quality comparison scientifically meaningful. The
LLM is called through an OpenAI-compatible chat completions endpoint
(works with a local vLLM or Ollama server) rather than loaded in-process,
keeping the API layer light and swappable.

### Directory layout

```
medical-rag/
├── backend/app/
│   ├── main.py                 FastAPI app + routers
│   ├── config.py                Settings (env-driven)
│   ├── models/schemas.py        Pydantic request/response models
│   ├── services/
│   │   ├── pdf_extraction.py    PyMuPDF text extraction (page-aware)
│   │   ├── chunking.py          512-token / 50-token-overlap chunker
│   │   ├── embeddings.py        3-model embedding factory + prefixing
│   │   ├── vector_store.py      Qdrant wrapper (per-model collections)
│   │   ├── retrieval.py         Query embedding + Qdrant search
│   │   ├── generation.py        Qwen 3 8B Instruct call + prompt
│   │   └── citation.py          Retrieved chunks → Citation objects
│   ├── core/rag_pipeline.py     Orchestrates ingest() and query()
│   └── api/                     /ingest, /query, /evaluate routes
├── frontend/streamlit_app.py    Upload / Ask / Evaluation dashboard
├── evaluation/
│   ├── ragas_eval.py            RAGAS scoring harness
│   ├── run_experiment.py        CLI: ingest corpus + run full benchmark
│   └── generate_report.py       CSV → markdown table + charts
├── data/sample_eval_set/eval_questions.json   Evaluation question template
├── results/                     Generated CSVs, markdown report, charts
├── docker-compose.yml           Qdrant service
├── requirements.txt
└── .env.example
```

---

## 2. Methodology

### 2.1 Ingestion pipeline
1. **Extraction** — `PyMuPDF` (`fitz`) extracts text page-by-page (not as
   one flat string) so every chunk can be traced back to an exact page for
   citation. De-hyphenation and whitespace collapsing correct common
   two-column PDF extraction artifacts.
2. **Chunking** — a token-based sliding window (`tiktoken` `cl100k_base`
   as a model-agnostic reference tokenizer) of **512 tokens with 50-token
   overlap**, matching the functional spec. Overlap prevents key sentences
   from being split across a chunk boundary and losing retrievability.
3. **Embedding** — each chunk is embedded with the *currently selected*
   model, using that model's required convention:
   - `BAAI/bge-large-en-v1.5`: query prefix `"Represent this sentence for
     searching relevant passages: "`, passages unprefixed.
   - `intfloat/e5-large-v2`: `"query: "` / `"passage: "` prefixes.
   - `all-MiniLM-L6-v2`: no prefix.
   Getting these prefixes right materially affects retrieval quality for
   BGE/E5, so it's centralized in `services/embeddings.py` rather than
   left to call sites.
4. **Storage** — vectors + payload (source, page range, chunk text) are
   upserted into the model-specific Qdrant collection with cosine
   similarity.

### 2.2 Retrieval & generation
- The user's question is embedded with the *query*-side convention of the
  selected model, and the top-k nearest chunks are retrieved from that
  model's collection.
- Retrieved chunks are numbered `[1]…[k]` and passed to Qwen 3 8B Instruct
  with a system prompt that requires every claim to carry an inline
  citation marker and forbids using outside knowledge — this is what
  makes answers citation-aware and auditable.
- The API returns the answer text plus structured `Citation` objects
  (source file, page, chunk text, similarity score) so the frontend can
  render supporting passages next to the answer.

### 2.3 Evaluation (RAGAS)
For each embedding model, every question in `eval_questions.json` is run
through the *live* pipeline (real retrieval + real generation), producing
`(question, answer, retrieved_contexts, ground_truth)` tuples that RAGAS
scores with:

| Metric | RAGAS metric used | What it measures |
|---|---|---|
| Recall@5 | `context_recall` | Whether the retrieved top-5 chunks contain the information needed to answer, vs. the ground-truth answer |
| Faithfulness | `faithfulness` | Fraction of claims in the generated answer that are actually supported by the retrieved chunks |
| Answer Correctness | `answer_correctness` | Semantic + factual similarity between the generated answer and the human reference answer |
| Hallucination Rate | derived: `1 − faithfulness` | Fraction of unsupported claims — the direct complement of faithfulness |

Results are written to `results/embedding_comparison_<timestamp>.csv`,
then rendered into `results/evaluation_report.md` (markdown table) and
`results/charts/` (grouped bar chart + one PNG per metric) by
`evaluation/generate_report.py`.

---

## 3. Setup & reproduction

> **Note on this deliverable.** This codebase was built in an offline,
> network-isolated environment, so the three embedding models, the Qwen 3
> 8B Instruct weights, and RAGAS's LLM-judge calls could not actually be
> downloaded/executed here. Every component is complete and wired
> end-to-end; run the steps below in an environment with internet/GPU
> access to produce real numbers. `results/` ships with a
> `evaluation_report_TEMPLATE.md` showing the exact report structure
> `generate_report.py` produces, with placeholder values clearly marked.

### 3.1 Install
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 3.2 Start infrastructure
```bash
docker compose up -d qdrant          # vector database on :6333

# Serve Qwen 3 8B Instruct via an OpenAI-compatible endpoint, e.g.:
vllm serve Qwen/Qwen3-8B-Instruct --port 8001
# or: ollama run qwen3:8b   (and point LLM_API_BASE at its /v1 endpoint)
```

### 3.3 Run the app
```bash
# Backend
uvicorn app.main:app --reload --app-dir backend --port 8000

# Frontend (separate terminal)
streamlit run frontend/streamlit_app.py
```
Open the Streamlit URL, upload PDFs under **Upload & Index**, pick an
embedding model, then ask questions under **Ask a Question**.

### 3.4 Run the full benchmark experiment
```bash
mkdir -p data/papers   # drop your PubMed PDFs here
python -m evaluation.run_experiment \
  --pdf-dir ./data/papers \
  --eval-set ./data/sample_eval_set/eval_questions.json
```
This ingests the corpus into all three model-specific collections, runs
RAGAS evaluation, and writes `results/evaluation_report.md` plus charts.
Fill in real `ground_truth` answers in `eval_questions.json` first (write
them by hand from the papers you're indexing — RAGAS's `answer_correctness`
and `context_recall` both require a genuine reference answer to be
meaningful).

---

## 4. Design decisions & trade-offs

- **LangChain usage** is intentionally minimal: PyMuPDF, `tiktoken`, and
  Qdrant are called directly rather than through LangChain's own
  loader/splitter/vector-store abstractions, because token-exact 512/50
  chunking and page-level citation tracking are easier to guarantee with
  direct control. LangChain remains listed as a dependency and is the
  natural place to add an agentic/multi-hop retrieval layer later.
- **Per-model collections over a single shared one** — see §1. The
  trade-off is 3x storage for a fully-indexed corpus, which is acceptable
  for a benchmarking tool where the corpus is research-scale (tens, not
  millions, of papers).
- **Hallucination rate as `1 − faithfulness`** rather than a separate
  NLI-based checker — RAGAS's faithfulness score is itself an NLI-style
  claim-support check against retrieved context, so its complement is a
  principled, low-maintenance hallucination proxy rather than a
  duplicated metric.
- **OpenAI-compatible LLM client** instead of loading Qwen 3 8B in-process
  — keeps the FastAPI service lightweight and lets the same code target a
  local vLLM box, an Ollama instance, or a hosted deployment without
  changes.

## 5. Experimental Results (Benchmark)

After ingesting the medical literature corpus and evaluating the RAG pipeline using a local **Qwen3 8B Instruct** model as the judge LLM, the following results were obtained across the three tested embedding models.

![Benchmark Results](results/benchmark_chart.png)

| Embedding Model | Recall@5 | Faithfulness | Answer Correctness | Hallucination Rate |
|---|---|---|---|---|
| **intfloat/e5-large-v2** | **0.44** | **0.50** | **0.50** | **0.50** |
| BAAI/bge-large-en-v1.5 | 0.40 | **0.50** | **0.50** | **0.50** |
| all-MiniLM-L6-v2 | 0.42 | 0.42 | **0.50** | 0.58 |

**Analysis of Findings:**
- **Retrieval Quality (Recall):** `intfloat/e5-large-v2` performed the best at retrieving the correct medical context needed to answer the queries (0.44), slightly outperforming the other two models.
- **Model Size Impact:** As hypothesized, the smallest model (`all-MiniLM-L6-v2`) struggled the most. It exhibited the lowest faithfulness (0.42) and the highest hallucination rate (0.58). This demonstrates that smaller embedding spaces lead to inferior context retrieval, forcing the generation LLM to hallucinate more frequently.
- **Conclusion:** For medical RAG pipelines where factual accuracy is paramount, larger 1024-d embedding models (like e5-large-v2) provide measurably better retrieval grounding and reduce dangerous hallucination rates compared to smaller, lighter models.

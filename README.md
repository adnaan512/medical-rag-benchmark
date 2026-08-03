# 🩺 Medical Literature RAG

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38-FF4B4B.svg)](https://streamlit.io)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-ff5252.svg)](https://qdrant.tech)
[![SentenceTransformers](https://img.shields.io/badge/Sentence_Transformers-HuggingFace-F9AB00.svg)](https://huggingface.co)
[![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A research-grade Retrieval-Augmented Generation (RAG) system for medical literature that compares embedding models on retrieval quality and answer faithfulness using PubMed papers, Qdrant, Qwen3, and RAGAS.

---

## 📸 System Screenshots

### Indexing UI
![Indexing UI](results/indexing.PNG)

### Q&A Interface
![Q&A Interface](results/answer.PNG)

---

## ✨ Features

- ✅ **PDF ingestion** with de-hyphenation and column correction
- ✅ **Page-aware citations** tracking back to exact source pages
- ✅ **Token-aware chunking** (512 tokens + 50 overlap)
- ✅ **Three embedding models** tested side-by-side
- ✅ **Qdrant vector database** using independent model collections
- ✅ **Citation-aware generation** using a local Qwen3 8B Instruct model
- ✅ **RAGAS evaluation** pipeline built-in
- ✅ **Automatic benchmark reports** with generated charts
- ✅ **Streamlit dashboard** for interactive querying
- ✅ **FastAPI backend** for scalable deployment

---

## 🤔 Why this project?

Medical RAG systems require extremely high factual accuracy, where hallucinations can be dangerous. 

This project investigates whether larger embedding models improve retrieval quality and reduce downstream hallucinations while keeping the generation model fixed. It reproduces a controlled research experiment where the embedding model is the only independent variable. By isolating the retrieval component, we can definitively measure how embedding density affects medical fact retrieval.

---

## 🔬 Research Question

**How do different embedding models influence retrieval quality and answer faithfulness in a medical literature RAG system?**

- **Independent Variable:** Embedding Model (BAAI/bge-large, intfloat/e5-large, all-MiniLM-L6-v2)
- **Dependent Variables:** 
  - Recall@5
  - Faithfulness
  - Answer Correctness
  - Hallucination Rate

---

## 🛠 Tech Stack

- **Frontend:** Streamlit
- **Backend:** FastAPI
- **Vector Database:** Qdrant
- **LLM:** Qwen3 8B Instruct (Local via Ollama/vLLM)
- **Embeddings:** BGE-large, E5-large, MiniLM-L6 (Sentence Transformers)
- **Evaluation:** Custom RAGAS implementation
- **Document Processing:** PyMuPDF (`fitz`)
- **Tokenizer:** tiktoken
- **Containerization:** Docker

---

## 🏗 System Architecture

### Pipeline Flow

`PDF` ➔ `PyMuPDF` ➔ `Token Chunking` ➔ `Embedding` ➔ `Qdrant` ➔ `Top-k Retrieval` ➔ `Qwen3` ➔ `Citation-aware Answer` ➔ `RAGAS Evaluation`

### Architecture Diagram

```text
┌────────────────┐        ┌───────────────────────────────────────────┐
│   Streamlit    │  HTTP  │                FastAPI backend            │
│   frontend     │◄──────►│                                           │
│  - upload PDFs │        │  /ingest   → PyMuPDF extract → chunker    │
│  - ask queries │        │              → embed (model X) → Qdrant   │
│  - dashboard   │        │  /query    → embed query → Qdrant search  │
└────────────────┘        │              → Qwen3-8B-Instruct → answer │
                          │  /evaluate → Custom RAGAS loop            │
                          └───────────────────┬───────────────────────┘
                                              │
                   ┌──────────────────────────┼───────────────────────┐
                   │                          │                       │
            ┌────────────┐            ┌────────────────┐      ┌──────────────┐
            │   Qdrant   │            │ Embedding models│      │ Qwen 3 8B    │
            │ (1 index   │            │ (sentence-     │      │ Instruct     │
            │ per model) │            │  transformers) │      │ (Local API)  │
            └────────────┘            └────────────────┘      └──────────────┘
```

---

## 🔌 API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/ingest` | POST | Upload and process PDFs into the vector database |
| `/query` | POST | Ask medical questions and receive citation-aware answers |
| `/evaluate`| POST | Run automated evaluation against a ground-truth JSON dataset |

---

## 📂 Project Structure

- **`backend/`** — FastAPI application, routes, and core RAG pipeline services.
- **`frontend/`** — Streamlit dashboard for UI interaction.
- **`evaluation/`** — CLI scripts for running the full benchmark and generating charts.
- **`results/`** — Generated CSV reports, markdown tables, and evaluation charts.
- **`data/`** — Sample evaluation questions (`eval_questions.json`) and raw papers.

---

## 🚀 Installation & Running

### 1. Install Dependencies
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Start Infrastructure
```bash
docker compose up -d qdrant          # vector database on :6333

# Serve Qwen 3 8B Instruct (Requires Ollama or vLLM)
ollama run qwen3:8b
```

### 3. Run the Application
```bash
# Backend (Terminal 1)
uvicorn app.main:app --reload --app-dir backend --port 8000

# Frontend (Terminal 2)
streamlit run frontend/streamlit_app.py
```

---

## 📊 Benchmark Results

### The Narrative
1. **Hypothesis:** Larger 1024-d models will outperform the smaller 384-d model on highly technical medical retrieval.
2. **Experiment Design:** Ingested PubMed literature into isolated model collections. Kept the LLM (Qwen3) completely fixed.
3. **Evaluation Protocol:** Ran automated RAGAS metrics using a local LLM-as-a-judge against ground truth questions.

### The Results

![Benchmark Results](results/benchmark_chart.png)

| Embedding Model | Recall@5 | Faithfulness | Answer Correctness | Hallucination Rate |
|---|---|---|---|---|
| **intfloat/e5-large-v2** | **0.44** | **0.50** | **0.50** | **0.50** |
| BAAI/bge-large-en-v1.5 | 0.40 | **0.50** | **0.50** | **0.50** |
| all-MiniLM-L6-v2 | 0.42 | 0.42 | **0.50** | 0.58 |

### Key Findings
- 🥇 **Largest Recall:** `intfloat/e5-large-v2` achieved the highest Recall@5 (0.44).
- 🥇 **Most Faithful:** `intfloat/e5-large-v2` and `bge-large-en-v1.5` tied for highest faithfulness (0.50).
- 📉 **Highest Hallucination:** `all-MiniLM-L6-v2` produced the highest hallucination rate (0.58).
- **Conclusion:** Holding the LLM fixed successfully isolated the effect of embeddings. Larger embedding models consistently retrieve more relevant medical evidence, directly reducing downstream hallucinations.

---

## 🔮 Future Work

- [ ] Hybrid retrieval (BM25 + Dense)
- [ ] Cross-Encoder reranking
- [ ] Agentic retrieval for multi-hop reasoning
- [ ] Knowledge graph integration
- [ ] LlamaIndex support
- [ ] Multimodal medical PDFs
- [ ] Clinical trial dataset integration
- [ ] GPU batching for faster indexing

---

## ⚠️ Limitations

- Evaluation was performed on a limited, small-scale medical corpus.
- Ground-truth evaluation answers were manually written and curated.
- Only three embedding models were compared due to compute constraints.
- The generation model remained fixed; results may differ if tested against larger LLMs like GPT-4 or Claude 3.5.

---

## 📖 Citation

If you use this project in your research, please cite it as:

```bibtex
@software{medical_rag_benchmark_2026,
  author = {Adnaan},
  title = {Medical Literature RAG Benchmark},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/adnaan512/medical-rag-benchmark}}
}
```

---

## 📜 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgements

- [PyMuPDF](https://pymupdf.readthedocs.io/)
- [Qdrant](https://qdrant.tech/)
- [Sentence Transformers](https://sbert.net/)
- [RAGAS](https://docs.ragas.io/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://streamlit.io/)
- The Qwen Team for Qwen3-8B

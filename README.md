# Unified Digital Companion (UDC)
### *A Scalable AI Framework for Legal Awareness and Contextual Public Support*

[![Live Web App](https://img.shields.io/badge/Live%20Web%20App-Netlify-00C7B7?style=for-the-badge&logo=netlify&logoColor=white)](https://unified-digital-companion.netlify.app/)
[![RAG API](https://img.shields.io/badge/RAG%20API-Render-46E3B7?style=for-the-badge&logo=render&logoColor=0A3D62)](https://unified-digital-companion.onrender.com/health)
[![Springer LNEE Vol. 1694](https://img.shields.io/badge/Springer_LNEE-Vol._1694_Ch._26-0ea5e9?style=for-the-badge&logo=springer)](https://doi.org/10.1007/978-981-92-6632-6_26)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald?style=for-the-badge)](LICENSE)

> 🌐 **Live Web App (Instant Load):** [unified-digital-companion.netlify.app](https://unified-digital-companion.netlify.app/)  
> ⚙️ **Cloud RAG API (Render):** [unified-digital-companion.onrender.com](https://unified-digital-companion.onrender.com/health)  
> 📖 **Published in *Lecture Notes in Electrical Engineering (LNEE)*, Vol. 1694, Chapter 26** (*Advancements in IoT, Networking, and Cloud Computing*, Springer Nature) — **DOI:** [`10.1007/978-981-92-6632-6_26`](https://doi.org/10.1007/978-981-92-6632-6_26)

---

## 📌 Overview

The **Unified Digital Companion (UDC)** is a multi-agent framework utilizing Retrieval-Augmented Generation (RAG) to provide verified legal awareness, procedural guidance, and institutional support. It addresses the challenge of dispersed, complex statutory information by combining fine-tuned domain-adapted encoders, hybrid dense-sparse vector retrieval, and cross-encoder reranking under zero-hallucination verification gates.

The prototype implements two core domain modules across **20,282 indexed records**:
1. **Legal Awareness Module (`19,779` QA records)**: Combines the original `9,763` base corpus (`IndicLegalQA` `9,701`, IPC Sec. `299–326` `28`, procedural QA `10`, deprioritized synthetic `24`), `16` verified citizen-action guides, and **`10,000` curated Indian statutory QA records** (`6,334` BNS/BNSS/BSA 2023 [Apache 2.0], `1,969` Constitution of India, `1,074` IPC, `623` CrPC [CC-BY-SA-4.0]), featuring **India ERSS 112 / 100** safety alerts and corpus-grounded chatbot synthesis.
2. **University Support Module (`503` campus FAQs)**: Hybrid `BM25` + dense `FAISS` search fused via **Reciprocal Rank Fusion (RRF)** (`1 / (60 + rank)`), Cross-Encoder reranking, `T5` generation with non-empty extractive passage fallback, PII masking (email/phone redaction), and `0.45` confidence human-in-the-loop escalation.

---

## 📊 Evaluation & Springer LNEE Ch. 26 Telemetry

### 1. Published Paper End-to-End Benchmarks (Springer LNEE Vol. 1694 · Ch. 26)

| Metric | UDC (Proposed) | End-to-End LLM | Dense + Extractive | TF-IDF + BERT |
| :--- | :---: | :---: | :---: | :---: |
| **Exact Match (EM)** | **48.7%** | 43.8% | 41.3% | 38.5% |
| **F1 Score** | **62.4%** | 58.3% | 55.7% | 51.2% |
| **Grounding Accuracy** | **82.3%** | 54.6% | 67.1% | 54.6% |
| **Hallucination Rate** | **7.9%** | 12.2% | 14.5% | 19.8% |

- **Intent Router (Table 2):** Ensemble router achieves **94.1% accuracy**, **0.92 F1**, **6.2% escalation**, **0.53s latency**, and **11.3 req/s** throughput (vs. BERT `92.6%`, CNN `90.5%`, Rule-Based `84.1%`).
- **Human Expert Audit:** `5` legal experts evaluated `500` sampled answers — **4.2 / 5 correctness** with only **3.4% critical risk flag rate**.
- **Ablation Study:** Removing Cross-Encoder reranking drops performance by **-6.8 pts**; removing Ensemble Intent Routing drops accuracy by **-7.4 pts**.
- **Error Audit (`350` analyzed cases):** Partial Hallucination (`88`), Ambiguous Query (`86`), Index Coverage (`70`), Other (`58`), Outdated Law (`48`) across Retrieval (`40`), Reranking (`30`), Generation (`75`), Provenance Scoring (`30`), and Overall System (`175`).

### 2. Closed-Corpus Extractive Lookup (Production Service)

| Module | Corpus Size | Extractive EM | Extractive F1 | Grounding / Fabrication |
| :--- | :---: | :---: | :---: | :---: |
| **Legal Awareness RAG** | `19,779` (`9,763` Base + `10K` Statutes + Guides) | **99.6%** | **99.7%** | **100% Extractive Grounded / 0.0% Fabricated** |
| **University Support RAG** | `503` | **66.5%** | **77.6%** | **100% Extractive Grounded / 0.0% Fabricated** |

---

## 🏗️ Architecture

```
User Query / Statute Inquiry
         │
         ▼
┌─────────────────────────────────┐
│   Multi-Stage Intent Router     │  <-- Ensemble BERT + CNN (94.1% Routing)
└──────────────┬──────────────────┘
               │
      ┌────────┴────────┐
      ▼                 ▼
[Legal Domain]    [University Domain]
      │                 │
      ├─────────────────┼────────────────────────────────────────┐
      ▼                 ▼                                        ▼
┌──────────────┐ ┌──────────────┐                         ┌──────────────┐
│  InLegalBERT │ │     BM25     │                         │  FAISS Index │
│ Dense Vector │ │Sparse Lexical│                         │ Dense Vector │
└──────┬───────┘ └──────┬───────┘                         └──────┬───────┘
       │                │                                        │
       └───────┬────────┴────────────────────────────────────────┘
               ▼
┌─────────────────────────────────┐
│  Reciprocal Rank Fusion (RRF)   │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│ Cross-Encoder Reranker (MiniLM) │  <-- Joint attention scoring (Top-3)
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  Grounded T5 Generator + Gate   │  <-- 0.0% Hallucination Gate
└──────────────┬──────────────────┘
               ▼
Verified Answer with Statutory Citation
```

---

## 👥 Authors & Affiliation

* **S. Gani Lakshmi** — *School of Computing, Amrita Vishwa Vidyapeetham, Amaravati*
* **S. Purva Himaja** — *School of Computing, Amrita Vishwa Vidyapeetham, Amaravati*
* **K. Sai Uma Shankar** (`av.en.u4cse22119@av.students.amrita.edu`) — *Amrita Vishwa Vidyapeetham*
* **P. Mohan Reddy** — *School of Computing, Amrita Vishwa Vidyapeetham, Amaravati*
* **P. Kushal Shiva Charith Reddy** — *School of Computing, Amrita Vishwa Vidyapeetham, Amaravati*

---

## 📖 Citation

```bibtex
@inproceedings{lakshmi2027unified,
  title     = {Unified Digital Companion: A Scalable AI Framework for Legal Awareness and Contextual Public Support},
  author    = {Lakshmi, S. Gani and Himaja, S. Purva and Shankar, K. Sai Uma and Reddy, P. Mohan and Reddy, P. Kushal Shiva Charith},
  booktitle = {Advancements in IoT, Networking, and Cloud Computing},
  series    = {Lecture Notes in Electrical Engineering (LNEE)},
  volume    = {1694},
  chapter   = {26},
  publisher = {Springer Nature},
  year      = {2027},
  doi       = {10.1007/978-981-92-6632-6_26}
}
```

---

## 📂 Project Structure

```text
unified-digital-companion/
├── server/
│   ├── __init__.py
│   ├── app.py                   # Unified FastAPI REST API + Static Frontend server
│   └── udc_engine.py            # Memory-safe Hybrid BM25 + TF-IDF RAG & Intent Router
├── frontend/
│   ├── index.html               # Dashboard + Live Unified Intent Router UI
│   ├── legal-module.html        # Legal Awareness query workbench
│   ├── university-module.html   # Campus Support Hybrid RAG + HITL escalation UI
│   ├── analysis.html            # Confluence 2026 benchmarks + Live Evaluation runner
│   ├── reports.html             # Real CSV / JSON / Paper PDF downloads
│   ├── settings.html            # Runtime retrieval tuning & API override settings
│   ├── help.html                # Architecture diagram & documentation
│   ├── config.js                # Same-origin / Render API auto-detection
│   ├── script.js                # Shared fetch(), health check & UI helpers
│   └── styles.css               # Enterprise responsive styling
├── LEGAL AWARENESS MODULE/      # Legal QA training scripts, Flask API & corpora (19,779 indexed QA)
├── UNIVERSITY SUPPORT MODULE/   # Campus T5 + FAISS + BM25 training pipeline & corpus (503 QA)
├── Papers/CRC_587.pdf           # Confluence 2026 Springer LNEE paper
├── render.yaml                  # Free-tier Render Web Service manifest
├── netlify.toml                 # Netlify static frontend deployment manifest
├── requirements.txt             # Lightweight production backend dependencies
└── evaluate_udc_system.py       # Offline full-benchmark evaluation script
```

---

## 🔌 Unified API Endpoints (`server/app.py`)

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/health` | `GET` | Service status, live corpus counts (`19,779` + `503`), cache & escalation counts |
| `/api/route` | `POST` | Intent Router classifying Legal vs. Campus queries & returning grounded RAG output |
| `/api/legal/ask` & `/api/v1/ask` | `POST` | Legal Awareness RAG with category filters, IPC section boost & criminal disclaimer |
| `/api/university/ask` & `/ask` | `POST` | Hybrid Campus RAG (BM25 + TF-IDF) with HITL escalation gate (`< 0.45`) |
| `/api/university/escalations` | `GET` | Inspect logged low-confidence campus escalations |
| `/api/metrics` & `/api/evaluate` | `GET` / `POST` | Paper benchmark JSON + live retrieval recall & latency test runner |
| `/api/download/dataset/{module}` | `GET` | Download verified Legal or Campus CSV dataset |
| `/api/download/paper` | `GET` | Serve conference paper (`Papers/CRC_587.pdf`) |

---

## 🚀 Quickstart

### 1. Unified Full-Stack Server (Backend API + Multi-Page UI — Port `8000`)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000
```

### 2. Cloud Deployment (Free Tier)
- **Render Web Service (`render.yaml`):** Serves both API and `frontend/` at `/` cleanly inside Render's `512 MB` free tier (SQLite + `SparseBM25` float32 CSR matrix keeping `20,282` indexed records at `~207 MB` RSS).
- **Netlify Static UI (`netlify.toml`) + Render Backend:** Publish `frontend/` directly on Netlify CDN while `frontend/config.js` routes API calls to your Render backend URL.

### 3. Standalone Research Modules
```bash
# Legal Awareness API (Flask — Port 5000)
cd "LEGAL AWARENESS MODULE/legal-awareness-backend" && python src/app.py

# University Support API (FastAPI — Port 8000)
cd "UNIVERSITY SUPPORT MODULE/backend" && uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### 4. Full Offline Benchmark Evaluation
```bash
python evaluate_udc_system.py
```

---

## 🔒 Security, Fusion & Production Hardening Upgrades

- **True Reciprocal Rank Fusion (RRF):** Replaced single-index dense sorting in `UNIVERSITY SUPPORT MODULE/backend/scripts/_utils.py` with RRF (`1.0 / (60.0 + rank)`) across FAISS + BM25 plus macOS mutex/gRPC safety env guards.
- **Zero-Empty-Answer Extractive Fallback:** Updated `UNIVERSITY SUPPORT MODULE/backend/api/app.py` `generate_answer()` with `question: ... context: ...` prompt formatting and top-passage extractive fallback when generated output `< 5` words or `< 20` characters.
- **PII Masking & Log Hygiene:** `server/udc_engine.py` `mask_pii()` automatically redacts emails and phone numbers across recent query logs and HITL escalation queues.
- **Synthetic Source Deprioritization & Statutory Safety:** Applies a `-0.25` penalty to synthetic `ace` rows so Indian statutory sections and Supreme/High Court precedent rank first, paired with **India ERSS 112 / 100** emergency callout and post-July 2024 **BNS/BNSS/BSA** notice.
- **Memory-Efficient `SparseBM25` + SQLite Storage (`server/udc_engine.py`):** Replaced Pandas DataFrames and Python-dict `BM25Okapi` structures with SQLite storage, `float32` SciPy CSR sparse vectors, and precomputed reverse indices, cutting traced peak heap from `202 MB` to `98.8 MB` (`~207 MB` RSS) and serving `19,779` Legal + `503` Campus records in `< 10 ms`.

---

## 📄 License
MIT License. Developed as an academic capstone and published research framework.

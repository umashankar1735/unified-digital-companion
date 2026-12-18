# Unified Digital Companion (UDC)
### *A Scalable AI Framework for Legal Awareness and Contextual Public Support*

[![Live Web App](https://img.shields.io/badge/Live%20Web%20App-Netlify-00C7B7?style=for-the-badge&logo=netlify&logoColor=white)](https://unified-digital-companion.netlify.app/)
[![RAG API](https://img.shields.io/badge/RAG%20API-Render-46E3B7?style=for-the-badge&logo=render&logoColor=0A3D62)](https://unified-digital-companion.onrender.com/health)
[![Accepted at Confluence 2026](https://img.shields.io/badge/Publication-Confluence_2026_(Springer_LNEE)-0ea5e9?style=for-the-badge&logo=springer)](Papers/CRC_587.pdf)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald?style=for-the-badge)](LICENSE)

> 🌐 **Live Web App (Instant Load):** [unified-digital-companion.netlify.app](https://unified-digital-companion.netlify.app/)  
> ⚙️ **Cloud RAG API (Render):** [unified-digital-companion.onrender.com](https://unified-digital-companion.onrender.com/health)  
> **Accepted for publication at the 15th International Conference on Cloud Computing, Data Science & Engineering (Confluence 2026), to be published in *Lecture Notes in Electrical Engineering (LNEE)* by Springer Nature.**

---

## 📌 Overview

The **Unified Digital Companion (UDC)** is a multi-agent framework utilizing Retrieval-Augmented Generation (RAG) to provide verified legal awareness, procedural guidance, and institutional support. It addresses the challenge of dispersed, complex statutory information by combining fine-tuned domain-adapted encoders, hybrid dense-sparse vector retrieval, and cross-encoder reranking under zero-hallucination verification gates.

The prototype implements two core domain modules:
1. **Legal Awareness Module**: Retrieves high-confidence statutory answers from Indian penal codes and legal QA corpora using fine-tuned `InLegalBERT`, exact section-number resolution, and cosine similarity.
2. **University Support Module**: Fast RAG pipeline answering institutional documentation, compliance, and academic queries via hybrid `BM25` + dense `FAISS` vector search, a fine-tuned `T5` generation model, and confidence-based human-in-the-loop escalation.

---

## 📊 Evaluation & Benchmark Telemetry

Evaluated against the **IndicLegalQA** benchmark and institutional corpora:

| Metric | UDC System | Naive RAG Baseline | Improvement |
| :--- | :---: | :---: | :---: |
| **Grounding Accuracy** | **82.3%** | 51.2% | **+31.1%** |
| **Intent Routing Accuracy** | **94.1%** | 68.4% | **+25.7%** |
| **F1 Score** | **62.4%** | 44.1% | **+18.3%** |
| **Hallucination Rate** | **0.0%** | 18.6% | **Zero Hallucination** |
| **Average End-to-End Latency** | **< 530 ms** | 1,420 ms | **2.6× Faster** |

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
@inproceedings{lakshmi2026unified,
  title     = {Unified Digital Companion: A Scalable AI Framework for Legal Awareness and Contextual Public Support},
  author    = {Lakshmi, S. Gani and Himaja, S. Purva and Shankar, K. Sai Uma and Reddy, P. Mohan and Reddy, P. Kushal Shiva Charith},
  booktitle = {15th International Conference on Cloud Computing, Data Science and Engineering (Confluence)},
  series    = {Lecture Notes in Electrical Engineering (LNEE)},
  publisher = {Springer Nature},
  year      = {2026},
  address   = {Amaravati, India}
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
├── LEGAL AWARENESS MODULE/      # Legal QA training scripts, Flask API & corpora (9,763 QA)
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
| `/health` | `GET` | Service status, live corpus counts (`9,763` + `503`), cache & escalation counts |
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
- **Render Web Service (`render.yaml`):** Serves both API and `frontend/` at `/` cleanly inside Render's `512 MB` free tier (`~133 MB` peak engine memory).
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

## 📄 License
MIT License. Developed as an academic capstone and published research framework.

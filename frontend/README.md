# UDC System Frontend Documentation

## Overview
Minimalist research dashboard and interactive QA portal for the **Unified Digital Companion (UDC)** (Springer LNEE Vol. 1694, Ch. 26 · DOI: `10.1007/978-981-92-6632-6_26`).

- **Live UI**: `https://unified-digital-companion.netlify.app` (hosted on Netlify)
- **Live Backend**: `https://unified-digital-companion.onrender.com` (FastAPI + SQLite + SparseBM25/TF-IDF over 20,282 QA pairs)

## Design System
- **Layout**: Centered narrow workspace with 56px sticky hairline header (`styles.css`)
- **Typography**: `Inter` + `JetBrains Mono`
- **Palette**: Canvas `#FAFAFA`, Surface `#FFFFFF`, Ink `#09090B`, Muted Ink `#52525B`, Borders `#E4E4E7`

## Pages
1. **`index.html` (Ask)**: Unified auto-routed Legal & Campus composer (`POST /api/route`, `/api/legal/ask`, `/api/university/ask`), live corpus count badge, primary synthesized card, safety/escalation notices, and collapsible supporting matches.
2. **`legal-module.html` (Legal)**: Dedicated Legal Awareness workbench across `19,779` records (IndicLegalQA `9,701`, Indian statutory extension `10,000`, IPC `28`, procedural `10`, synthetic `24`, citizen guides `16`), category filter, ERSS `112` criminal safety notice, and low-confidence advisories.
3. **`university-module.html` (Campus)**: Dedicated Campus Support workbench across `503` Amrita Amaravati FAQ entries, category filtering, RRF hybrid weights, PII masking, and `< 0.45` Student Affairs escalation alerts.
4. **`analysis.html` (Metrics)**: Springer Ch. 26 comparison tables, ablation study, human evaluation (`n=500`, `4.2/5`), live `POST /api/evaluate` sampled benchmark runner, and JSON/CSV export.
5. **`reports.html` (Reports)**: Springer LNEE Ch. 26 PDF download (`/api/download/paper`), BibTeX citation copy, CSV/compressed corpus downloads (`/api/download/dataset/{legal,legal-10k,university}`), live sample predictions, and runtime telemetry.
6. **`settings.html` (Settings)**: Live backend URL override (`localStorage.udc_api_base`), Legal & University RAG thresholds/Top-K/hybrid weights/cache toggle (`POST /api/settings`), cache clearing (`/api/cache/clear`), SQLite/index rebuild (`/api/indices/rebuild`), and masked server log + escalation viewer.
7. **`help.html` (Help)**: System overview, intent routing workflow guide, FAQ, troubleshooting reference, and contact details.

## Shared Assets
- `config.js`: Environment-aware API base resolution (`localhost:8000` local dev, Render production URL for Netlify hosts, same-origin fallback when served from FastAPI, optional `udc_api_base` override).
- `script.js`: Health polling (`#apiStatusPill`), `apiFetch` timeout wrapper, HTML escaping, bot-reply bullet formatter, loading indicator, toast notifications, and CSV export helper.
- `styles.css`: Responsive minimalist tokens, topbar, segmented composer, alert banners, tables, and drawers.
- `favicon.svg`: Four-point sparkle emblem shared with header brand badge.

## Local Preview
```bash
# Serve full stack (API + static UI) cleanly from repo root:
uvicorn server.app:app --reload --port 8000
# Open http://localhost:8000/
```

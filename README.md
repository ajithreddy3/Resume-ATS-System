# ATS Resume Scorer — AI-Powered Resume Analysis & Optimization Platform

A full-stack web application that scores how well a resume will perform against **Applicant Tracking Systems (ATS)** and against a specific **job description (JD)**, then returns granular, actionable feedback on exactly what to fix. It combines a custom **5-component weighted scoring engine**, **LLM-based structured parsing** (Groq + Llama 3.3 70B), and **transformer semantic-similarity matching** (Sentence-BERT) behind a **FastAPI** service, with a **Streamlit** front end, **Supabase** auth/persistence, and downloadable multi-page **PDF reports**.

> This README is intentionally exhaustive. It documents the architecture, the algorithms, **every file in the repository**, the data flow, the scoring math, the setup steps, and the engineering decisions — so the project can be understood end-to-end, discussed precisely in interviews, and distilled into resume bullets (see [Resume Bullet Points](#resume-bullet-points) at the end).

---

## Table of Contents

1. [What It Does](#what-it-does)
2. [System Architecture](#system-architecture)
3. [Tech Stack](#tech-stack)
4. [Repository Layout](#repository-layout)
5. [The Analysis Pipeline (End to End)](#the-analysis-pipeline-end-to-end)
6. [The Scoring Engine in Detail](#the-scoring-engine-in-detail)
7. [JD Matching & Semantic Similarity](#jd-matching--semantic-similarity)
8. [Skill Validation (Evidence-Based)](#skill-validation-evidence-based)
9. [Feedback & Recommendation Engine](#feedback--recommendation-engine)
10. [Authentication & Security](#authentication--security)
11. [PDF Report Generation](#pdf-report-generation)
12. [Persistence (Supabase)](#persistence-supabase)
13. [Frontend (Streamlit) in Detail](#frontend-streamlit-in-detail)
14. [ML Research (Jupyter Notebooks)](#ml-research-jupyter-notebooks)
15. [API Reference](#api-reference)
16. [File-by-File Reference](#file-by-file-reference)
17. [Configuration & Environment Variables](#configuration--environment-variables)
18. [Setup & Running Locally](#setup--running-locally)
19. [Engineering Highlights](#engineering-highlights)
20. [Known Limitations & Notes](#known-limitations--notes)
21. [Resume Bullet Points](#resume-bullet-points)

---

## What It Does

1. A user signs in (email/password or **Google OAuth**) and uploads a resume (**PDF / DOCX**, ≤ 5 MB), optionally pasting a **job description**.
2. The backend extracts the text, parses the resume into structured fields with an **LLM**, and scores it across **five weighted dimensions**.
3. When a JD is supplied, it computes a **match percentage** blending keyword overlap and transformer-based **semantic similarity**, and surfaces **matched / missing keywords** and a **skills gap**.
4. The user receives an **overall ATS score (0–100)**, a per-component breakdown, a prioritized list of concrete issues (each with severity, where it appears, how to fix, action items, and a **before/after** example), and a list of validated strengths.
5. Results are persisted per user and can be **revisited from history** or **exported as a multi-page PDF report**.

---

## System Architecture

```
┌──────────────────────────┐         ┌───────────────────────────────────────────┐
│   Streamlit Frontend      │         │            FastAPI Backend                  │
│  (views, components, CSS) │         │                                             │
│                           │  HTTPS  │  POST   /api/v1/analyze-resume              │
│  • Auth UI (Supabase)     │ ──────▶ │  GET    /api/v1/history                     │
│  • Upload + JD input      │  Bearer │  DELETE /api/v1/history/{id}                │
│  • Results dashboard      │  JWT    │  POST   /api/v1/generate-pdf                │
│  • History + PDF export   │ ◀────── │  GET    /api/v1/history/{id}/pdf            │
└──────────────────────────┘  JSON   │  GET    /api/v1/health                      │
            │                         │  ┌─────────────────────────────────────┐    │
            │ Supabase auth           │  │  Analysis Pipeline (orchestrator)    │    │
            │ (anon key, PKCE)        │  │  parse → validate → match → score →  │    │
            ▼                         │  │  feedback → persist                  │    │
┌──────────────────────────┐         │  └─────────────────────────────────────┘    │
│        Supabase           │         │     │          │          │         │        │
│  • Auth (JWT, OAuth)      │ ◀─────  │     ▼          ▼          ▼         ▼        │
│  • Postgres (`analyses`)  │  REST   │  Groq LLM   spaCy NER  Sentence-  Scoring   │
│    via service_role key   │ (httpx) │  (parsing)  (chunks)   BERT       engine    │
└──────────────────────────┘         └───────────────────────────────────────────┘
                                                          │
                                                          ▼
                                          External: Groq API (Llama 3.3 70B)
```

**Design principle:** heavy ML models (spaCy `en_core_web_md`, Sentence-Transformer `all-MiniLM-L6-v2`) are loaded **once at startup** via FastAPI's `lifespan` context manager and stored on `app.state`, so they're shared across all requests instead of being reloaded per call.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit (multi-view SPA: landing, scorer, history, resources) |
| **Backend** | FastAPI + Uvicorn (async), Pydantic v2 schemas |
| **LLM parsing** | Groq API running **Llama 3.3 70B** (`llama-3.3-70b-versatile`) |
| **NLP** | spaCy (`en_core_web_md`, with `en_core_web_sm` fallback) — NER + noun-chunks |
| **Semantic similarity** | Sentence-Transformers (`all-MiniLM-L6-v2`), cosine similarity (NumPy) |
| **Fuzzy matching** | RapidFuzz (`token_sort_ratio`) + a curated skill-alias normalization map |
| **File parsing** | pdfplumber (primary) → PyPDF2 (fallback), python-docx, python-magic (MIME sniffing) |
| **Auth & DB** | Supabase (email/password, Google OAuth via PKCE, Postgres) |
| **Auth verification** | PyJWT — verifies Supabase access tokens (RS256/ES256 via JWKS, HS256 via shared secret) |
| **PDF export** | WeasyPrint + Jinja2 HTML templates |
| **ML research** | PyTorch, Sentence-Transformers, pandas, BERT (`all-mpnet-base-v2`) for fine-tuning experiments |

---

## Repository Layout

```
ai-resume-ats/
├── backend/
│   ├── main.py                       FastAPI app, lifespan model loading, CORS, root route
│   ├── api/
│   │   ├── routes.py                 Endpoints (analyze, history, PDF, health)
│   │   └── auth.py                   JWT verification (JWKS RS256/ES256 + HS256)
│   ├── core/
│   │   └── config.py                 Config, score weights, model names, env vars
│   ├── models/
│   │   └── schemas.py                Pydantic request/response schemas
│   ├── services/
│   │   ├── resume_analyzer.py        Pipeline orchestrator (analyze_full_resume)
│   │   ├── resume_parser.py          File validation + text/hyperlink extraction
│   │   ├── groq_parser.py            LLM structured parsing (resume + JD)
│   │   ├── ats_scorer.py             5-component scoring engine + PII detection
│   │   ├── jd_matcher.py             Semantic + fuzzy JD matching
│   │   ├── feedback_engine.py        Rule-based issue detection (10 categories)
│   │   ├── recommendation_engine.py  Prioritized recommendations (5 generators)
│   │   ├── report_generator.py       Jinja2 HTML report assembly
│   │   └── pdf_export.py             WeasyPrint PDF merge
│   ├── database/
│   │   └── supabase_db.py            Async Supabase REST persistence (httpx)
│   ├── templates/                    Jinja2 report templates (4 HTML files)
│   │   ├── summary.html
│   │   ├── action_items.html
│   │   ├── quick_actions.html
│   │   └── jd_comparison.html
│   └── utils/
│       ├── file_utils.py             Logging, error classes, fallback helper, default stubs
│       └── matching.py               Fuzzy matching + skill-alias normalization
├── frontend/
│   ├── streamlit_app.py              Entry point: auth state, OAuth callback, navigation
│   ├── .streamlit/
│   │   └── config.toml               Theme + server config (secrets.toml is git-ignored)
│   ├── assets/
│   │   └── styles.css                Custom CSS
│   ├── views/
│   │   ├── landing.py                Marketing/hero landing page
│   │   ├── scorer.py                 Upload + analyze + export flow
│   │   ├── history.py                Past analyses with delete
│   │   └── resources.py              Static ATS tips & keyword guidance
│   ├── components/
│   │   ├── dashboard.py              Orchestrates the full results page
│   │   ├── score_display.py          Overall score card + 5 progress bars
│   │   ├── strengths_issues.py       Strengths + critical issues blocks
│   │   ├── skill_validation.py       Validated vs unvalidated skills
│   │   ├── jd_comparison.py          JD match %, matched/missing keywords
│   │   ├── detailed_feedback.py      Per-issue expanders grouped by severity
│   │   ├── action_items.py           Flattened action-item checklist
│   │   ├── recommendations.py        Recommendations passthrough
│   │   └── _helpers.py               Score colors, emojis, severity styling
│   └── services/
│       ├── api_client.py             Typed HTTP client for the backend
│       └── supabase_client.py        Supabase auth (password, sign-up, Google OAuth/PKCE)
├── jupyter notebooks/                EDA, BERT embeddings, fine-tuning research
│   ├── 01_EDA_and_DATA_prep.ipynb
│   ├── 02_BERT_EMBEDDINGS.ipynb
│   └── 03_BERT_FINETUNEipynb.ipynb
├── requirements.txt                  Combined backend + frontend dependencies
├── .gitignore
└── README.md
```

---

## The Analysis Pipeline (End to End)

The orchestrator [`analyze_full_resume`](backend/services/resume_analyzer.py) coordinates the full flow. Each request that reaches `POST /api/v1/analyze-resume` runs through these stages:

1. **File validation & text extraction** ([`resume_parser.py`](backend/services/resume_parser.py))
   - Validates size (≤ 5 MB), rejects empty files, and checks the **true MIME type** via `python-magic` (not just the file extension — this defends against spoofed extensions).
   - Extracts text from PDF with a **graceful fallback chain**: `pdfplumber` → `PyPDF2`. Also extracts **embedded hyperlinks** from PDF `/Link` annotations and DOCX relationship targets (so LinkedIn/GitHub URLs aren't lost when they're hidden behind link text). Legacy `.doc` is explicitly rejected with conversion guidance.

2. **LLM structured parsing** ([`groq_parser.py`](backend/services/groq_parser.py))
   - Sends the raw text to **Llama 3.3 70B** with a strict JSON-only system prompt at `temperature=0.0` for deterministic extraction (`max_tokens=4096`).
   - Extracts: name, contact info (email/phone/LinkedIn/GitHub), professional summary, skills, experience (each with a computed `duration_months`), education, certifications, projects, action verbs, and ATS keywords.
   - **Robustness:** strips markdown code fences, retries once with a stricter prompt on invalid JSON, and runs every result through a schema-validator (`_validate_resume_result`) that fills defaults and coerces types (e.g. `duration_months` → `int`) so downstream code never crashes on a malformed field.

3. **Skill validation** ([`ats_scorer.validate_skills_with_projects`](backend/services/ats_scorer.py)) — cross-references each claimed skill against project and combined-experience text (substring fast path + semantic-similarity slow path).

4. **JD comparison** ([`jd_matcher.py`](backend/services/jd_matcher.py)) — only when a JD is provided. The JD is parsed by the same LLM into `required_skills` / `preferred_skills` / `keywords`, then compared semantically (cosine) and lexically (fuzzy) against the resume.

5. **Scoring** ([`ats_scorer.calculate_overall_score`](backend/services/ats_scorer.py)) — the 5-component weighted engine produces the overall score, component scores, penalties, and bonuses.

6. **Feedback generation** ([`feedback_engine.analyze_issues`](backend/services/feedback_engine.py)) — rule-based engine emits up to **10 categories** of structured, actionable issues.

7. **Strengths generation** — a small helper derives "what the resume does well" from the structured data.

8. **Persistence** — the full result is saved to Supabase **non-blockingly**: a save failure logs a warning but never fails the user's request.

---

## The Scoring Engine in Detail

Implemented in [`ats_scorer.py`](backend/services/ats_scorer.py). Five components, each capped at its own max, then combined into a weighted 0–100 score with penalties and bonuses.

| Component | Max pts | What it measures |
|---|---:|---|
| **Formatting** | 20 | Presence of standard sections, bullet-point density (tiered), section completeness |
| **Keywords** | 25 | Keyword count, skill count, and (if a JD is present) fuzzy keyword match rate |
| **Content** | 25 | Action-verb count, **quantifiable achievements** (regex for `%`, `$`, `10k`, "increased by N"…), and a grammar allowance |
| **Skill Validation** | 15 | % of listed skills actually evidenced in projects/experience |
| **ATS Compatibility** | 15 | Starts at full marks, then deducts for privacy risks, box-drawing/special characters, and thin sections |

**Final score formula** (each component score is first converted to a percentage of its max):

```
skills_keywords_pct = keywords_pct * 0.6 + skill_validation_pct * 0.4

base_score = skills_keywords_pct   * 0.40
           + content_pct           * 0.30
           + formatting_pct        * 0.15
           + ats_compatibility_pct * 0.15
```

**Penalties** (subtracted): grammar errors, location/privacy risk, and a JD-keyword-gap penalty of **−5 / −10 / −15** as the share of missing JD keywords crosses 30% / 50% / 70%.

**Bonuses** (added): **+2** for excellent skill validation (≥ 90%) or **+1** for good (≥ 80%), plus **+1** for zero grammar errors.

The result is clamped to `[0, 100]` and mapped to a human interpretation band (`Excellent ≥ 90` … `Poor < 50`).

**Tiered scoring** is a reusable helper (`_tier_score(n, tiers)`) — e.g. bullet-point count maps `15→5pts, 10→4pts, 5→3pts…` — which avoids brittle if/else ladders and makes the rubric easy to tune in one place.

### Privacy / PII detection
A dedicated detector (`detect_location_info`) combines **three signals**: spaCy NER (`GPE`/`LOC` entities), a regex for street addresses, and a regex for ZIP/PIN codes. It grades privacy risk (`none → low → medium → high`) and computes an ATS-compatibility penalty, because over-sharing location data is both a privacy risk and ATS noise.

> **Note on the live pipeline:** grammar checking and location detection are *implemented* in the scoring engine, but the current orchestrator passes **neutral default stubs** (`get_default_grammar_results()` / `get_default_location_results()` from [`file_utils.py`](backend/utils/file_utils.py)) for these two inputs — so in practice they contribute **no penalty** today. The hooks and scoring math are fully in place to enable a real grammar checker / live PII penalty by swapping the stubs for real results. See [Known Limitations & Notes](#known-limitations--notes).

---

## JD Matching & Semantic Similarity

Implemented in [`jd_matcher.py`](backend/services/jd_matcher.py).

- **Semantic similarity:** both resume and JD are truncated to 5,000 chars, encoded with Sentence-BERT, and similarity is the **cosine** of the two embedding vectors (`A·B / (‖A‖‖B‖)`), clipped to `[0, 1]`.
- **Keyword overlap:** fuzzy-matched (RapidFuzz `token_sort_ratio`, threshold 80) after **alias normalization** (`reactjs → react`, `k8s → kubernetes`, `ml → machine learning`, etc. — see [`matching.py`](backend/utils/matching.py)).
- **Match percentage** blends the two: `keyword_overlap * 0.6 + semantic_similarity * 0.4`, expressed as a percentage and clipped to `[0, 100]`.
- **Skills gap:** extracts candidate skills from the JD via spaCy noun-chunks (1–4 words) + entity labels (`PRODUCT`/`ORG`/`LANGUAGE`), normalizes them, and reports JD skills with no canonical or fuzzy match (≥ 75) in the resume.

This hybrid lexical + semantic approach catches both exact ATS keyword matches **and** conceptual overlap that pure keyword matching would miss (e.g. "built REST APIs" ↔ "backend service development").

---

## Skill Validation (Evidence-Based)

`validate_skills_with_projects` answers: *"Does the candidate actually demonstrate the skills they claim?"*

For every skill, it checks each project description and the combined experience text using a **two-stage match** (`_skill_matches`):
1. **Fast path:** case-insensitive substring check (O(n), similarity = 1.0).
2. **Slow path:** Sentence-BERT cosine similarity ≥ **0.6** threshold (catches paraphrases the substring check misses).

Skills are bucketed into **validated** (with the list of backing projects, plus an `"Experience Section"` marker when matched there) vs **unvalidated**. The validation percentage drives both the Skill-Validation score (`validation_pct × 15`) and a tailored recommendation telling the user exactly which skills to back up with evidence or remove.

---

## Feedback & Recommendation Engine

Two complementary systems:

- **Issue analyzer** ([`feedback_engine.py`](backend/services/feedback_engine.py)) — emits up to **10 categories** of issues: missing Projects / Experience / Education / Skills sections, skills lacking supporting evidence, weak action verbs, no quantifiable achievements, incomplete contact info, poor formatting, and missing professional summary. Each issue is a structured `IssueDetail`: title, severity, ATS impact, explanation, where it appears, how to fix, concrete **action items**, and a **before/after example**. Missing-section detection uses **keyword-signal heuristics** (e.g. it won't flag a missing Experience section if the text clearly contains "intern", "engineer", "worked at"…) so it doesn't false-positive when the LLM mislabels a section that's actually present. **This engine drives the live `detailed_feedback` shown to users.**

- **Recommendation engine** ([`recommendation_engine.py`](backend/services/recommendation_engine.py)) — five domain generators (skill, grammar, location, keyword, formatting) produce `Recommendation` dataclasses with a `Priority` enum (`CRITICAL → LOW`) and an impact score. A prioritizer sorts critical-first / highest-impact-first, groups by priority, and estimates total point upside (capped at 30). *This module is fully implemented and unit-test-ready, but is not currently wired into `analyze_full_resume`* — the live feedback path uses the issue analyzer above. It's ready to be plugged in (or exposed as a separate endpoint).

---

## Authentication & Security

[`backend/api/auth.py`](backend/api/auth.py) implements **stateless JWT verification**:

- **Algorithm-aware verification:** it reads the JWT header and verifies asymmetric tokens (**RS256 / ES256**) against Supabase's **JWKS endpoint** (`/auth/v1/.well-known/jwks.json`, cached with a 1-hour lifespan) and symmetric tokens (**HS256**) against the shared `SUPABASE_JWT_SECRET` — supporting both of Supabase's signing schemes. The audience is pinned to `authenticated`.
- Every protected endpoint depends on `get_current_user`, which extracts the `sub` (user id) claim. The user identity comes from the **verified token, not the request body**, so users can only read or delete **their own** analyses (`user_id` is matched server-side in every Supabase query).
- Token errors are mapped to precise `401`s (expired → "sign in again", invalid → reason, JWKS fetch failure → surfaced as 401 rather than a confusing 500).
- Frontend auth ([`supabase_client.py`](frontend/services/supabase_client.py)) supports email/password sign-in, sign-up with email confirmation, and **Google OAuth via the PKCE flow** — the code-verifier is persisted across Streamlit reruns through a `@st.cache_resource` client singleton, and the `?code=...` redirect is exchanged for a session exactly once on return.
- Secrets are read from `.env` / Streamlit secrets and **never committed**. `.gitignore` covers datasets (`*.csv`), models (`*.safetensors`, `*.pkl`), and logs (`*.log`); `secrets.toml` and `.env` are kept out of version control.

---

## PDF Report Generation

- [`report_generator.py`](backend/services/report_generator.py) builds **one shared Jinja2 context** (overall score + interpretation, the five component scores with progress-bar percentages, severity-grouped feedback, strengths, skill validation, JD analysis, and a color-coded score band) and renders **four HTML templates**:

  | Output key | Template file |
  |---|---|
  | `summary` | `summary.html` |
  | `skill_report` | `action_items.html` |
  | `jd_report` | `quick_actions.html` |
  | `recommendations` | `jd_comparison.html` |

  It normalizes inputs defensively — every section accepts either plain dicts or Pydantic objects (`model_dump()` / `__dict__`) — and registers a `format_date` Jinja filter for human-readable timestamps.

- [`pdf_export.py`](backend/services/pdf_export.py) renders each HTML doc with **WeasyPrint** and **merges them page-by-page into a single combined PDF**, returned as a downloadable attachment (`Content-Disposition: attachment`). WeasyPrint is imported defensively so the rest of the API still runs if its native libraries are unavailable (PDF generation then raises a clear `ImportError`).

PDFs can be generated for a fresh analysis (`POST /api/v1/generate-pdf`) or regenerated for any stored analysis (`GET /api/v1/history/{id}/pdf`).

---

## Persistence (Supabase)

[`backend/database/supabase_db.py`](backend/database/supabase_db.py) talks to Supabase's **PostgREST** API over async `httpx` using the **service_role** key (server-side only — it bypasses RLS, which is why ownership is enforced explicitly in code):

- `save_analysis(user_id, filename, result)` — JSON-serializes the result (handling Pydantic objects via a custom `default`), and inserts a row into the `analyses` table with `user_id`, `filename`, `ats_score`, `keyword_match`, `missing_keywords`, `created_at` (UTC ISO), and the full `analysis_result` JSON. Returns the new row id or `None` on failure (never raises into the request path).
- `get_user_history(user_id)` — selects the user's rows ordered by `created_at` descending and reshapes them for the frontend.
- `delete_analysis(analysis_id, user_id)` — deletes by **both** `id` **and** `user_id`, so a user can never delete another user's row.

Expected `analyses` table columns: `id`, `user_id`, `filename`, `ats_score`, `keyword_match`, `missing_keywords`, `created_at`, `analysis_result` (jsonb).

---

## Frontend (Streamlit) in Detail

[`streamlit_app.py`](frontend/streamlit_app.py) is the single entry point. It:
- initializes the auth session state (`access_token`, `refresh_token`, `user_id`, `user_email`, plus transient `auth_error` / `auth_info`),
- handles the **Google OAuth callback** by exchanging the `?code=` query param for a session on return,
- loads custom CSS from `assets/styles.css`,
- renders a sidebar with **navigation** (Home / ATS Scorer / History / Resources) and an **account panel** (sign-in / sign-up tabs + a "Continue with Google" button, or the signed-in email + sign-out),
- routes to one of four **views** based on `st.session_state.current_view`.

**Views** ([`frontend/views/`](frontend/views/)):
- `landing.py` — hero section, feature cards, and a "How it works" walkthrough.
- `scorer.py` — the core flow: pick **General ATS Score** or **Job Description Comparison**, upload a resume (PDF/DOC/DOCX) and optionally paste/upload a JD, call the backend, render the results dashboard, and export (**PDF** via backend, or a quick client-side **.txt summary**). Handles `requests` errors with friendly messages and caches the last result in session state so the page survives reruns.
- `history.py` — lists saved analyses in expanders with per-component metrics and a delete button.
- `resources.py` — static ATS do's/don'ts and industry keyword tips.

**Components** ([`frontend/components/`](frontend/components/)) are small, single-responsibility render functions. `dashboard.py` composes them in order: overall score → breakdown → strengths → critical issues → skill validation → JD comparison (only if a JD was submitted) → detailed feedback → action items → recommendations. `_helpers.py` centralizes score colors, emojis, and severity styling so the look stays consistent.

**Services** ([`frontend/services/`](frontend/services/)):
- `api_client.py` — a thin typed wrapper over `requests` for every backend endpoint, reading the backend URL from `st.secrets["backend"]["url"]` (defaults to `http://localhost:8000`) and attaching the `Bearer` token.
- `supabase_client.py` — all auth operations, reading config from env or `secrets.toml`, with human-friendly error translation.

---

## ML Research (Jupyter Notebooks)

The `jupyter notebooks/` directory documents the offline research that informed the production design (not required at runtime):

1. **`01_EDA_and_DATA_prep`** — loads a resume↔JD pairs dataset, performs EDA, assesses quality, and cleans/prepares data for modeling.
2. **`02_BERT_EMBEDDINGS`** — generates 768-dim embeddings with BERT (`all-mpnet-base-v2`), analyzes intra-category semantic similarity, and builds labeled training pairs.
3. **`03_BERT_FINETUNE`** — fine-tunes a Sentence-BERT model on resume/JD pairs with a cosine-similarity objective for domain-specific matching.

The production app uses the lighter, faster `all-MiniLM-L6-v2` for low-latency inference — a deliberate accuracy/latency trade-off informed by these experiments.

---

## API Reference

Base prefix: `/api/v1`. All endpoints except `/health` and the root require an `Authorization: Bearer <supabase_access_token>` header.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/analyze-resume` | Analyze a resume. Multipart: `resume` file (PDF/DOCX, ≤ 5 MB) + optional `job_description` form field. Returns an `AnalysisResponse`. |
| `GET` | `/api/v1/history` | List the signed-in user's past analyses. |
| `DELETE` | `/api/v1/history/{analysis_id}` | Delete one analysis (ownership enforced; 404 if not owned). |
| `POST` | `/api/v1/generate-pdf` | Generate a combined PDF report from an `AnalysisResponse` body. |
| `GET` | `/api/v1/history/{analysis_id}/pdf` | Regenerate a PDF for a stored analysis. |
| `GET` | `/api/v1/health` | Health check — confirms the NLP + embedder models are loaded. |
| `GET` | `/` | Service metadata + endpoint map. |

Interactive docs at **`/docs`** (Swagger UI) and **`/redoc`**.

**`AnalysisResponse` (key fields):** `ATS_score` / `ats_score`, `component_scores` (formatting, keywords, content, skill_validation, ats_compatibility), `issues_summary`, `detailed_feedback[]` (`IssueDetail`), `jd_match_analysis` (`JDComparison`), `skill_validation_details`, `matched_keywords`, `missing_keywords`, `skills`, `strengths`, and `interpretation`. (Several legacy/duplicate fields are kept for retro-compatibility with the frontend.)

---

## File-by-File Reference

### Backend

| File | Responsibility |
|---|---|
| [`backend/main.py`](backend/main.py) | Creates the FastAPI app; the `lifespan` context manager loads spaCy + Sentence-Transformer **once** onto `app.state`; configures CORS; mounts the router; exposes `/` metadata. |
| [`backend/core/config.py`](backend/core/config.py) | Loads `.env` explicitly (robust under uvicorn reload); defines app metadata, allowed CORS origins, file-size/MIME limits, model names, `SCORE_WEIGHTS`, JD blend weights, and reads all Supabase/Groq secrets. |
| [`backend/api/routes.py`](backend/api/routes.py) | All HTTP endpoints. Reads the upload, runs the pipeline, shapes the `AnalysisResponse`, saves history non-blockingly, and serves PDF generation. Uses lazy imports to keep startup light. |
| [`backend/api/auth.py`](backend/api/auth.py) | Stateless JWT verification (JWKS RS256/ES256 + HS256), `get_current_user` dependency, precise 401 mapping. |
| [`backend/models/schemas.py`](backend/models/schemas.py) | Pydantic v2 models: `ComponentScores`, `JDComparison`, `SkillValidationDetails`, `IssueDetail`, `AnalysisResponse`. |
| [`backend/services/resume_analyzer.py`](backend/services/resume_analyzer.py) | **Orchestrator.** Calls parse → validate skills → JD compare → score → feedback → strengths, then assembles the result dict. |
| [`backend/services/resume_parser.py`](backend/services/resume_parser.py) | File validation (size/MIME), PDF extraction with pdfplumber→PyPDF2 fallback, DOCX extraction (paragraphs + tables), hyperlink recovery, explicit `.doc` rejection. |
| [`backend/services/groq_parser.py`](backend/services/groq_parser.py) | LLM client singleton; resume & JD prompts; JSON-fence stripping; retry-on-invalid-JSON; schema validators that fill defaults and coerce types. |
| [`backend/services/ats_scorer.py`](backend/services/ats_scorer.py) | The 5-component scoring engine, tiered scoring helper, skill validation, PII/location detector, strengths/critical-issues/improvements generators, score interpretation. |
| [`backend/services/jd_matcher.py`](backend/services/jd_matcher.py) | Cosine semantic similarity, matched/missing keyword identification, skills-gap analysis, blended match percentage. |
| [`backend/services/feedback_engine.py`](backend/services/feedback_engine.py) | Rule-based detection of 10 issue categories, each returned as a rich `IssueDetail`; `generate_issues_summary` for titles. |
| [`backend/services/recommendation_engine.py`](backend/services/recommendation_engine.py) | Five recommendation generators, priority enum, prioritizer, API formatter, summary text (ready to wire in). |
| [`backend/services/report_generator.py`](backend/services/report_generator.py) | Builds the shared Jinja2 context and renders the four report templates. |
| [`backend/services/pdf_export.py`](backend/services/pdf_export.py) | WeasyPrint rendering + page-by-page PDF merge; defensive import. |
| [`backend/database/supabase_db.py`](backend/database/supabase_db.py) | Async PostgREST persistence: save / fetch / delete with server-side ownership. |
| [`backend/utils/file_utils.py`](backend/utils/file_utils.py) | Logger setup (file + console handlers), custom error classes, `with_fallback` helper, and the default "unavailable" result stubs. |
| [`backend/utils/matching.py`](backend/utils/matching.py) | `SKILL_ALIASES` normalization map, `normalize_skill`, and `fuzzy_match_keywords` (canonical + RapidFuzz). |
| [`backend/templates/*.html`](backend/templates/) | Four Jinja2 report templates rendered into the combined PDF. |

### Frontend

| File | Responsibility |
|---|---|
| [`frontend/streamlit_app.py`](frontend/streamlit_app.py) | App entry: page config, auth state, OAuth callback, CSS, sidebar nav + account panel, view routing. |
| [`frontend/views/landing.py`](frontend/views/landing.py) | Hero + feature/how-it-works marketing page. |
| [`frontend/views/scorer.py`](frontend/views/scorer.py) | Upload → analyze → dashboard → export flow with robust error handling. |
| [`frontend/views/history.py`](frontend/views/history.py) | Lists saved analyses with metrics and delete. |
| [`frontend/views/resources.py`](frontend/views/resources.py) | Static ATS tips and keyword guidance. |
| [`frontend/components/dashboard.py`](frontend/components/dashboard.py) | Composes all result components in order. |
| [`frontend/components/score_display.py`](frontend/components/score_display.py) | Overall score card + 5 component progress bars. |
| [`frontend/components/strengths_issues.py`](frontend/components/strengths_issues.py) | Strengths and critical-issues blocks. |
| [`frontend/components/skill_validation.py`](frontend/components/skill_validation.py) | Validated vs unvalidated skills view. |
| [`frontend/components/jd_comparison.py`](frontend/components/jd_comparison.py) | JD match %, matched/missing keywords, skills gap. |
| [`frontend/components/detailed_feedback.py`](frontend/components/detailed_feedback.py) | Per-issue expanders grouped by severity. |
| [`frontend/components/action_items.py`](frontend/components/action_items.py) | Flattened action-item checklist. |
| [`frontend/components/recommendations.py`](frontend/components/recommendations.py) | Recommendations passthrough/render. |
| [`frontend/components/_helpers.py`](frontend/components/_helpers.py) | Score colors, emojis, severity styling. |
| [`frontend/services/api_client.py`](frontend/services/api_client.py) | Typed HTTP client for every backend endpoint. |
| [`frontend/services/supabase_client.py`](frontend/services/supabase_client.py) | Supabase auth: password, sign-up, Google OAuth/PKCE, sign-out. |
| [`frontend/.streamlit/config.toml`](frontend/.streamlit/config.toml) | Theme + server settings (`maxUploadSize = 10`, headless, etc.). |
| [`frontend/assets/styles.css`](frontend/assets/styles.css) | Custom CSS. |

---

## Configuration & Environment Variables

Create a `.env` in the project root (read by both backend and the Streamlit auth client):

```
SUPABASE_URL=...                # your Supabase project URL
SUPABASE_KEY=...                # service_role key — backend DB writes (bypasses RLS)
SUPABASE_ANON_KEY=...           # public anon key — frontend auth
SUPABASE_JWT_SECRET=...         # to verify HS256 access tokens
GROQ_API_KEY=...                # from console.groq.com
# optional:
SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2
AUTH_REDIRECT_URL=http://localhost:8501   # Google OAuth redirect target
```

The Streamlit frontend can alternatively read these from `frontend/.streamlit/secrets.toml`, including a `[backend] url = "..."` for the API base and a `[supabase]` section. **Never commit `.env` or `secrets.toml`.**

Key tunables live in [`backend/core/config.py`](backend/core/config.py): `MAX_FILE_SIZE_MB` (5), `SUPPORTED_MIME_TYPES`, `SPACY_MODEL_PRIMARY` / `_SECONDARY`, `SCORE_WEIGHTS`, and the JD blend weights (`0.6` keyword / `0.4` semantic). The CORS `ALLOWED_ORIGINS` list must include your deployed Streamlit URL.

---

## Setup & Running Locally

### 1. Clone & create a virtual environment

```bash
git clone https://github.com/ajithreddy3/Resume-ATS-System.git
cd Resume-ATS-System
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

`python-magic` needs `libmagic`: on Windows install `python-magic-bin`; on macOS `brew install libmagic`; on Debian/Ubuntu `sudo apt install libmagic1`.

WeasyPrint (PDF export) needs system libraries on Linux:

```bash
sudo dnf install -y cairo pango gdk-pixbuf2 libffi                                  # Fedora
sudo apt install -y libcairo2 libpango-1.0-0 libpangoft2-1.0-0 libffi-dev           # Debian/Ubuntu
```

### 3. Configure environment variables

Create the `.env` shown in [Configuration](#configuration--environment-variables), and create the Supabase `analyses` table with the columns listed in [Persistence](#persistence-supabase).

### 4. Run the backend

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Run the frontend (new terminal, venv active)

```bash
streamlit run frontend/streamlit_app.py     # opens at http://localhost:8501
```

**Notes:** the first run downloads the Sentence-Transformer model (~80 MB, cached afterward). Without a Groq key, LLM parsing is unavailable and analysis will fail. Without Supabase config, auth and history are disabled.

---

## Engineering Highlights

- **Startup-time model loading** via FastAPI `lifespan` — expensive NLP/embedding models load once and are shared on `app.state`, eliminating per-request reload cost.
- **Defensive parsing everywhere** — MIME sniffing over extensions, a PDF extractor fallback chain, hyperlink recovery from PDF/DOCX, LLM JSON repair + retry + schema validation, and `None`-safe field handling so a single bad field never crashes the pipeline.
- **Hybrid matching** — combines lexical (fuzzy + alias-normalized) and semantic (transformer cosine) signals rather than relying on either alone.
- **Stateless, ownership-safe auth** — JWTs verified against Supabase JWKS/secret; identity always derived from the verified token, and Supabase queries are scoped by `user_id` server-side.
- **Non-blocking persistence** — history saves never degrade the user-facing response.
- **Separation of concerns** — parsing, scoring, matching, feedback, recommendations, reporting, and persistence are independent, individually testable modules behind a thin orchestrator.

---

## Known Limitations & Notes

These are documented honestly so the system's actual behavior is clear:

- **Grammar & location penalties are stubbed in the live pipeline.** The scoring engine fully supports grammar-error and PII/location penalties, but `analyze_full_resume` currently feeds neutral defaults for both, so they contribute no penalty today. Real implementations can be dropped in without touching the scoring math.
- **The recommendation engine is not yet wired in.** `recommendation_engine.py` is complete but unused by the live path; the user-facing feedback comes from `feedback_engine.py`. It's ready to enable as a richer recommendations section or a dedicated endpoint.
- **JD upload supports `.txt` only** in the frontend; PDF/DOCX job descriptions should be pasted as text (there's no public JD-parsing endpoint).
- **Marketing copy vs. reality:** the landing page mentions "runs locally / no external API calls" — in fact, parsing uses the **Groq** API. Treat the landing text as aspirational; the backend does call an external LLM.
- **LLM dependency:** analysis requires a valid `GROQ_API_KEY`; there is no offline parsing fallback.

---

## Resume Bullet Points

Ready-to-adapt bullets (tune metrics to your actual numbers):

- Built a **full-stack AI resume-analysis platform** (FastAPI + Streamlit) that scores resumes against ATS criteria and job descriptions, integrating an **LLM (Llama 3.3 70B via Groq)** for structured parsing and **Sentence-BERT** for semantic matching.
- Designed a **5-component weighted scoring engine** (formatting, keywords, content, skill validation, ATS compatibility) with tiered rubrics, penalty/bonus rules, and a 0–100 normalized output mapped to interpretation bands.
- Implemented a **hybrid JD-matching algorithm** combining RapidFuzz keyword matching (with a skill-alias normalization layer) and transformer **cosine semantic similarity**, weighted 60/40, to compute match percentage and surface missing keywords + skills gaps.
- Engineered an **evidence-based skill-validation** system that cross-references claimed skills against project/experience text via a fast substring path plus a Sentence-BERT semantic fallback (0.6 threshold).
- Developed a robust **document ingestion pipeline** with MIME-type verification, a pdfplumber→PyPDF2 fallback chain, and PDF/DOCX hyperlink recovery; hardened LLM output with markdown-fence stripping, retry-on-invalid-JSON, and schema validation.
- Built a **rule-based feedback engine** generating prioritized, actionable recommendations (severity, ATS impact, fix steps, before/after examples) across 10 issue categories.
- Implemented **stateless JWT authentication** supporting Supabase RS256/ES256 (JWKS) and HS256 tokens plus **Google OAuth (PKCE)**, with per-user data isolation enforced from verified token claims.
- Optimized inference latency by **loading NLP/embedding models once at startup** (FastAPI lifespan) and choosing `all-MiniLM-L6-v2` over heavier BERT variants after benchmarking in fine-tuning experiments.
- Added **multi-page PDF report generation** (Jinja2 + WeasyPrint) and per-user analysis history backed by Supabase Postgres with non-blocking writes.
- Conducted supporting **ML research in Jupyter** — EDA on resume/JD pairs, BERT (`all-mpnet-base-v2`) embedding analysis, and Sentence-BERT fine-tuning with a cosine-similarity objective.

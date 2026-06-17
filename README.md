# 🎯 ATS Resume Scorer

An AI-powered platform that scores resumes against **Applicant Tracking Systems (ATS)** and specific **job descriptions**, then returns actionable feedback on what to fix.

Built with **FastAPI** + **Streamlit**, powered by **Llama 3.3 70B** (Groq) for parsing and **Sentence-BERT** for semantic matching.

---

## ✨ Features

- **5-component ATS score (0–100)** — formatting, keywords, content, skill validation, ATS compatibility
- **Job-description matching** — semantic + fuzzy keyword similarity, with matched/missing keywords and skills gap
- **Evidence-based skill validation** — checks that claimed skills actually appear in your projects/experience
- **Actionable feedback** — prioritized issues with severity, how-to-fix steps, and before/after examples
- **Auth & history** — Supabase email/password + Google OAuth, per-user saved analyses
- **PDF reports** — downloadable multi-page report (Jinja2 + WeasyPrint)

---

## 🧰 Tech Stack

| Layer | Tech |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI + Uvicorn, Pydantic v2 |
| LLM | Groq — Llama 3.3 70B (`llama-3.3-70b-versatile`) |
| NLP / ML | spaCy, Sentence-Transformers (`all-MiniLM-L6-v2`), RapidFuzz |
| File parsing | pdfplumber, PyPDF2, python-docx, python-magic |
| Auth & DB | Supabase (Postgres, JWT, OAuth) |
| PDF | WeasyPrint + Jinja2 |

---

## 📁 Project Structure

```
ai-resume-ats/
├── backend/
│   ├── main.py              FastAPI app + startup model loading
│   ├── api/                 routes + JWT auth
│   ├── core/config.py       config, score weights, env vars
│   ├── models/schemas.py    Pydantic schemas
│   ├── services/            parsing, scoring, matching, feedback, PDF
│   ├── database/            Supabase persistence
│   ├── templates/           Jinja2 report templates
│   └── utils/               helpers + fuzzy matching
├── frontend/
│   ├── streamlit_app.py     entry point (auth, navigation)
│   ├── views/               landing, scorer, history, resources
│   ├── components/          dashboard + result widgets
│   └── services/            API client + Supabase auth
├── jupyter notebooks/       EDA + BERT fine-tuning research
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone & set up a virtual environment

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

> **WeasyPrint** (PDF export) needs system libraries on Linux:
> ```bash
> sudo apt install -y libcairo2 libpango-1.0-0 libpangoft2-1.0-0 libffi-dev   # Debian/Ubuntu
> ```

### 3. Configure environment variables

Create a `.env` in the project root:

```env
SUPABASE_URL=...
SUPABASE_KEY=...            # service_role — backend DB writes
SUPABASE_ANON_KEY=...       # public anon — frontend auth
SUPABASE_JWT_SECRET=...     # verifies access tokens
GROQ_API_KEY=...            # from console.groq.com
```

### 4. Run the backend

```bash
uvicorn backend.main:app --reload --port 8000
```

### 5. Run the frontend (new terminal)

```bash
streamlit run frontend/streamlit_app.py     # http://localhost:8501
```

---

## 📡 API

Base prefix `/api/v1` — all endpoints (except `/health`) require `Authorization: Bearer <token>`.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/analyze-resume` | Analyze a resume (+ optional job description) |
| `GET` | `/history` | List the user's past analyses |
| `DELETE` | `/history/{id}` | Delete an analysis |
| `POST` | `/generate-pdf` | Generate a PDF report |
| `GET` | `/health` | Health check |

Interactive docs at `/docs` (Swagger) and `/redoc`.

---

## 📝 Notes

- First run downloads the Sentence-Transformer model (~80 MB, cached afterward).
- A valid `GROQ_API_KEY` is required for resume parsing.
- Never commit `.env` or `secrets.toml`.

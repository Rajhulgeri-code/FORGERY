# VeriDoc Forensics

VeriDoc Forensics is a document-classification and forgery-review application. It combines a FastAPI backend with a React reviewer dashboard and an image-analysis pipeline.

## Features

- Document classification for PAN cards, Aadhaar cards, cheques, bank statements, salary slips, loan applications, and KYC forms.
- OCR and format validation using EasyOCR, Tesseract, spaCy, and NLTK.
- Image-forensics signals including error-level analysis, metadata inspection, edge and frequency features, and localization overlays.
- Confidence-based routing to cleared, manual-review, or forgery-flagged outcomes.
- Token-authenticated API, reviewer workflows, and an append-only audit trail.
- PostgreSQL support with a local SQLite fallback.

## Requirements

- Python 3.11 or newer
- Node.js 20 or newer and npm
- Tesseract OCR for OCR fallback (optional)
- PostgreSQL for a shared database (optional; SQLite is used when PostgreSQL is unavailable)

## Local setup

From the repository root, create a Python environment and install the backend dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
Copy-Item .env.example .env
```

In a second terminal, install the frontend dependencies:

```powershell
Set-Location frontend
npm install
```

The application generates random development-only values for `SECRET_KEY` and `BANK_API_TOKEN` when they are not configured. For stable authentication across restarts or any deployment, set unique values in `.env` and never commit that file. Configure `DATABASE_URL` in `.env` if using PostgreSQL; otherwise the backend falls back to SQLite.

## Run the application

Start the backend from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Start the frontend from the `frontend` directory:

```powershell
npm run dev -- --host 127.0.0.1
```

Open the dashboard at <http://127.0.0.1:5173>. The API health check is at <http://127.0.0.1:8000/api/v1/health>, and interactive API documentation is at <http://127.0.0.1:8000/docs>.

## Tests and production build

Run backend tests from the repository root:

```powershell
python -m pytest backend/tests
```

Build the frontend:

```powershell
Set-Location frontend
npm run build
```

## Datasets and generated files

Dataset images and archives, uploaded documents, local databases, model checkpoints, and generated evaluation artifacts are intentionally excluded from Git. These can be large, locally sensitive, or subject to third-party dataset terms. The repository retains dataset manifests and the provenance file at `dataset/external/dataset_sources.json`. Obtain datasets from their original sources and review their licenses before using them. The optional download utility is `python -m backend.ml.download_datasets`.

# VeriDoc Forensics

VeriDoc Forensics is a document-classification and forgery-review application. It combines a FastAPI backend with a React reviewer dashboard and an image-analysis pipeline.

## Features

- Document classification for PAN cards, Aadhaar cards, cheques, bank statements, salary slips, loan applications, and KYC forms.
- OCR and format validation using EasyOCR, Tesseract, spaCy, and NLTK.
- Image-forensics signals including error-level analysis, metadata inspection, edge and frequency features, and localization overlays.
- Confidence-based routing to cleared, manual-review, or forgery-flagged outcomes.
- Token-authenticated API with server-enforced bank, reviewer, and compliance roles.
- Compliance-only evaluation and audit views, with reviewer decisions recorded in an append-only audit trail.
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

The bundled reviewer accounts are development/demo accounts only:

| Role | Username | Password |
|---|---|---|
| Senior reviewer | `senior.reviewer@veridoc.bank` | `reviewer123` |
| Compliance officer | `compliance.officer@veridoc.bank` | `officer123` |

Bank integrations should use a configured API token. Do not use the bundled demo credentials in production.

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

The current local model checkpoints were trained on 7,000 generated classification images and 2,100 generated copy-move examples. Their synthetic-only metrics do not estimate real-document performance. Prototype mode exposes classification and forgery outputs as experimental previews, never as findings or automated decisions; every document still requires human review. OCR text cues, when present, are suggestions only.

Correction to the earlier inventory: `dataset/external` does contain data. It has 112 IDRBT cheque images with field boxes (IssueBank, ReceiverName, account number, amount, cheque number, date, and signature), 316 bank-check segmentation images, and 14,626 genuine/forged signature crops arranged in 686 paired signer folders. The signature set matches the Kaggle listing for [akashgundu/signature-verification-dataset](https://www.kaggle.com/datasets/akashgundu/signature-verification-dataset). The user confirms permission for this project's use, but the upstream license remains Unknown. A separate signer-disjoint experiment evaluates only cropped-signature image classification; it does not train or validate document classification or full-document forgery. These data do not supply all seven full-document classes; cheque annotations are field boxes and the signature samples are not complete cheques. The local `dataset/external/casia_v2.zip` is 2.9 GB but fails ZIP validation (missing end-of-central-directory); its extracted folder is empty. It is not a usable KYC archive. No KYC-named ZIP is currently present under `dataset`.

The real-data search also found:

- [Official DocTamper](https://github.com/qcf-568/DocTamper) is restricted to approved, non-commercial university/research use; it is not cleared for general or commercial use.
- [CIT Hackathon PS13](https://huggingface.co/datasets/Tarakeshwaran/CIT_Hackathon_PS13_doctamper) is receipt-focused, event/non-commercial-only, and its underlying source dataset has no stated license.
- [Receipts, Invoices & Bank Statements](https://huggingface.co/datasets/devpatel18042004/receipts-invoices-bank-statements) has no license metadata and the Hub reports no supported data files.

Follow-up catalog checks found more non-solutions: the [4,262-image invoice/receipt/cheque/bank-statement set](https://huggingface.co/datasets/rikeshVertex/invoice-receipt-cheque-bankstatement-dataset) has only a train split and no license/source provenance; a separate bank-statement image set has no license and advertises account-holder/address/account-number fields; available PAN/Aadhaar hits are synthetic (including a generated 3,000-image KYC set), while another PAN result is only 186 text Q&A rows. The [consented payslip source](https://huggingface.co/datasets/useKled/payslips) is commercial and request-gated, and is payslips-only. None is appropriate to download and train this seven-class model as-is. Full findings are in `dataset/external/dataset_sources.json`.

The [Mendeley Aadhaar set](https://data.mendeley.com/datasets/wk6n8fhx3c) is CC BY 4.0 but explicitly synthetic. The supplied [SSBI source](https://github.com/dfki-av/bank-check-security) is a 4,360-image synthetic cheque/signature dataset under CC BY-NC 4.0; it is not real-document validation. The official [IDRBT release](https://www.idrbt.ac.in/idrbt-cheque-image-dataset/) is cheque-only and its page requests citation but gives no explicit license. The supplied [CASIA ground-truth repository](https://github.com/namtpham/casia2groundtruth) contains only masks; no usable source images are available from the current incomplete archive. A catalog search found [KYC selfie/official-ID photo pairs](https://www.kaggle.com/datasets/axondata/selfie-and-official-id-photo-dataset-18k-images), but the CC BY-NC license, biometric content, and face-verification labels make it unsuitable for this document classifier. No authorized, labeled real source was found for PAN, Aadhaar, bank statements, salary slips, loan applications, and KYC forms as a complete seven-class set.

Uploads run preprocessing, OCR, metadata checks, and ELA/edge/frequency map generation even when validated model checkpoints are unavailable. If prototype checkpoints are present, the UI also displays their class suggestion, forgery score, and Grad-CAM/ELA overlay as experimental previews. Those outputs are explicitly unvalidated, do not affect routing, and never clear or reject a document; manual review remains required. Visual maps are not proof of manipulation. No model was retrained from the external data: the available labels and licenses do not support validated seven-class classification or full-document forgery training.

These are not a lawful, verified seven-class training set. No model can responsibly be reported as above 90% on real PAN, Aadhaar, cheque, bank-statement, salary-slip, loan-application, and KYC documents without labeled, representative test examples. Do not train on customer identity documents without authorization; redact personal identifiers where feasible. See `dataset/external/dataset_sources.json` for the source audit.

The signature-only experiment can be run separately and writes metrics to the ignored `artifacts/evaluation/signature_experiment_results.json` report. Its signer-disjoint test score is limited to unseen signers in this cropped-signature dataset and must not be interpreted as document-fraud accuracy:

```powershell
.\.venv\Scripts\python.exe -m backend.ml.signature_experiment
```

The initial 8-epoch run reached 66.80% accuracy, 66.29% macro-F1, and 76.05% ROC-AUC on 2,208 held-out images from 103 unseen signers. This is a limited experimental result; no checkpoint was saved or promoted.

For an authorized dataset, arrange images in pre-separated directories with the exact configured class names. Keep the same document, template/source, and identity out of other splits:

```text
dataset/
  classification/
    train/<document class>/*.{jpg,jpeg,png,tif,tiff,bmp}
    val/<document class>/*.{jpg,jpeg,png,tif,tiff,bmp}
    test/<document class>/*.{jpg,jpeg,png,tif,tiff,bmp}
```

The seven class directory names are `PAN card`, `Aadhaar card`, `Cheque`, `Bank statement`, `Salary slip`, `Loan application`, and `KYC form`.

Before training, update `dataset/classification_data_provenance.json` with the exact source and license, `"data_type": "real"`, `"labels_verified": true`, `"intended_use_authorized": true`, `"split_strategy": "source_disjoint"`, and `"source_disjoint_verified": true`. These verification fields are explicit operator attestations; verify rights, labels, and document/source separation before setting them. All seven classes must be represented in each split. The trainer writes candidate checkpoints and only promotes them if the untouched test set has both accuracy and macro-F1 above 90%; otherwise the current model remains unchanged:

```powershell
.\.venv\Scripts\python.exe -m backend.ml.build_dataset_manifests
.\.venv\Scripts\python.exe -m backend.ml.train_classifier --training-data-provenance "Exact dataset source; exact license name"
```

For real forgery training, provide a separately labeled `dataset/forgery_manifest.csv` and `dataset/forgery_data_provenance.json` with the same real-data provenance requirements plus original/tampered labels and source-disjoint splits. The provenance argument must include the exact source and license. The forgery trainer only promotes a candidate if held-out test accuracy, precision, and recall each exceed 90%:

```powershell
.\.venv\Scripts\python.exe -m backend.ml.train_forgery --training-data-provenance "Exact dataset source; exact license name"
```

Both trainers reject synthetic-only, unknown-license, unverified-label, or non-source-disjoint data before training. They do not download training data automatically. Downloaded datasets, model checkpoints, uploads, local databases, and evaluation artifacts are excluded from Git.

"""FastAPI application entrypoint for VeriDoc Forensics."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import settings
from backend.app.database import DB_BACKEND, Base, engine
from backend.app.routers import auth, documents, evaluation, review


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="End-to-end Banking Document Classification, OCR/NLP Validation & Hybrid Forgery Detection API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(review.router)
app.include_router(evaluation.router)


@app.get("/api/v1/health")
def health_check():
    classifier_metadata_path = settings.MODELS_DIR / "vit_classifier.metadata.json"
    classifier_training_provenance = "unreported"
    if classifier_metadata_path.is_file():
        classifier_metadata = json.loads(classifier_metadata_path.read_text(encoding="utf-8"))
        if not isinstance(classifier_metadata, dict):
            raise ValueError(f"Invalid classifier metadata in {classifier_metadata_path}.")
        classifier_training_provenance = classifier_metadata.get("training_data_provenance", "unreported")

    forgery_metadata_path = settings.MODELS_DIR / "hybrid_forgery.metadata.json"
    forgery_training_provenance = "unreported"
    if forgery_metadata_path.is_file():
        forgery_metadata = json.loads(forgery_metadata_path.read_text(encoding="utf-8"))
        if not isinstance(forgery_metadata, dict):
            raise ValueError(f"Invalid forgery metadata in {forgery_metadata_path}.")
        forgery_training_provenance = forgery_metadata.get("training_data_provenance", "unreported")

    provenance_values = (classifier_training_provenance, forgery_training_provenance)
    prototype_mode = any(
        not isinstance(provenance, str)
        or not provenance.strip()
        or provenance.casefold().startswith(("synthetic-only", "unreported"))
        for provenance in provenance_values
    )

    return {
        "status": "ok",
        "model_version": settings.MODEL_VERSION,
        "db_backend": DB_BACKEND,
        "thresholds": {"tau_l": settings.TAU_LOW, "tau_h": settings.TAU_HIGH},
        "models": {
            "classification_ready": (settings.MODELS_DIR / "vit_classifier.pt").is_file(),
            "forgery_ready": (settings.MODELS_DIR / "hybrid_forgery.pt").is_file(),
            "classification_training_provenance": classifier_training_provenance,
            "forgery_training_provenance": forgery_training_provenance,
            "prototype_mode": prototype_mode,
        },
    }

"""FastAPI application entrypoint for VeriDoc Forensics."""
from __future__ import annotations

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
    return {
        "status": "ok",
        "model_version": settings.MODEL_VERSION,
        "db_backend": DB_BACKEND,
        "thresholds": {"tau_l": settings.TAU_LOW, "tau_h": settings.TAU_HIGH},
    }

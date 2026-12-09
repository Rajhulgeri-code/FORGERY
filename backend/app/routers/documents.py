"""Document upload, concurrent analysis, retrieval, and forensic artifact endpoints (Section IV-B)."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.auth import get_current_actor
from backend.app.config import BASE_DIR, settings
from backend.app.database import get_db
from backend.app.models import DocumentRecord
from backend.app.schemas import (
    AuditLogOut,
    DocumentDetailOut,
    DocumentSummaryOut,
    ExtractedFieldOut,
    LocalizationBoxOut,
)
from backend.app.worker import submit_inference_job

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])

ALLOWED_ARTIFACTS = {"original", "enhanced", "ela", "edge", "freq", "heatmap", "overlay"}


def _to_summary(doc: DocumentRecord) -> DocumentSummaryOut:
    return DocumentSummaryOut(
        id=doc.id,
        filename=doc.filename,
        source_format=doc.source_format,
        status=doc.status,
        predicted_class=doc.predicted_class,
        classification_confidence=doc.classification_confidence,
        fused_score_s=doc.fused_score_s,
        forgery_verdict=doc.forgery_verdict,
        routing_decision=doc.routing_decision,
        review_status=doc.review_status,
        processing_time_ms=doc.processing_time_ms,
        model_version=doc.model_version,
        created_at=doc.created_at,
    )


def _to_detail(doc: DocumentRecord) -> DocumentDetailOut:
    def _loads(val: Optional[str], default):
        if not val:
            return default
        try:
            return json.loads(val)
        except Exception:
            return default

    artifacts = {}
    out_dir = settings.UPLOADS_DIR / doc.id
    for kind in ALLOWED_ARTIFACTS:
        if (out_dir / f"{kind}.png").exists():
            artifacts[kind] = f"/api/v1/documents/{doc.id}/artifacts/{kind}"

    return DocumentDetailOut(
        id=doc.id,
        filename=doc.filename,
        source_format=doc.source_format,
        status=doc.status,
        error_message=doc.error_message,
        predicted_class=doc.predicted_class,
        classification_confidence=doc.classification_confidence,
        class_probabilities=_loads(doc.class_probabilities_json, {}),
        ocr_engine=doc.ocr_engine,
        ocr_confidence=doc.ocr_confidence,
        raw_text=doc.raw_text,
        validation_penalty_v=doc.validation_penalty_v,
        all_validations_passed=doc.all_validations_passed,
        consistency_notes=_loads(doc.consistency_notes_json, []),
        cnn_score_pc=doc.cnn_score_pc,
        ela_stat_e=doc.ela_stat_e,
        metadata_risk_m=doc.metadata_risk_m,
        field_penalty_v=doc.field_penalty_v,
        fused_score_s=doc.fused_score_s,
        forgery_verdict=doc.forgery_verdict,
        localization_boxes=[LocalizationBoxOut(**b) for b in _loads(doc.localization_boxes_json, [])],
        metadata_flags=_loads(doc.metadata_flags_json, []),
        metadata_summary=_loads(doc.metadata_summary_json, {}),
        quality=_loads(doc.quality_json, {}),
        routing_decision=doc.routing_decision,
        routing_reason=doc.routing_reason,
        review_status=doc.review_status,
        processing_time_ms=doc.processing_time_ms,
        model_version=doc.model_version,
        submitted_by=doc.submitted_by,
        created_at=doc.created_at,
        fields=[
            ExtractedFieldOut(
                field_name=f.field_name,
                value=f.value,
                confidence=f.confidence,
                valid=f.valid,
                validation_message=f.validation_message,
            )
            for f in doc.fields
        ],
        audit_logs=[
            AuditLogOut(
                id=a.id,
                document_id=a.document_id,
                reviewer=a.reviewer,
                timestamp=a.timestamp,
                decision=a.decision,
                remarks=a.remarks,
                model_version=a.model_version,
                previous_status=a.previous_status,
                new_status=a.new_status,
            )
            for a in doc.audit_logs
        ],
        artifacts=artifacts,
    )


@router.post("/upload", response_model=DocumentDetailOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    wait: bool = Query(default=True, description="Wait for worker inference completion or return immediately."),
    db: Session = Depends(get_db),
    actor: dict = Depends(get_current_actor),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB limit.")

    doc_id = f"doc_{uuid.uuid4().hex[:12]}"
    filename = file.filename or f"{doc_id}.jpg"
    doc = DocumentRecord(
        id=doc_id,
        filename=filename,
        status="QUEUED",
        review_status="PENDING",
        model_version=settings.MODEL_VERSION,
        submitted_by=actor["name"],
    )
    db.add(doc)
    db.commit()

    future = submit_inference_job(doc_id=doc_id, file_bytes=raw_bytes, filename=filename, actor_name=actor["name"])
    if wait:
        future.result(timeout=300)

    db.expire_all()
    refreshed = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
    assert refreshed is not None
    return _to_detail(refreshed)


@router.get("/samples/list")
def list_demo_samples(actor: dict = Depends(get_current_actor)):
    samples_dir = BASE_DIR / "samples"
    if not samples_dir.exists():
        return {"samples": []}
    files = sorted(p.name for p in samples_dir.iterdir() if p.is_file())
    return {"samples": files}


@router.post("/samples/{sample_name}", response_model=DocumentDetailOut)
def analyze_demo_sample(
    sample_name: str,
    db: Session = Depends(get_db),
    actor: dict = Depends(get_current_actor),
):
    samples_dir = BASE_DIR / "samples"
    target = (samples_dir / sample_name).resolve()
    if not target.exists() or target.parent != samples_dir.resolve():
        raise HTTPException(status_code=404, detail="Sample document not found.")

    raw_bytes = target.read_bytes()
    doc_id = f"doc_{uuid.uuid4().hex[:12]}"
    doc = DocumentRecord(
        id=doc_id,
        filename=target.name,
        status="QUEUED",
        review_status="PENDING",
        model_version=settings.MODEL_VERSION,
        submitted_by=actor["name"],
    )
    db.add(doc)
    db.commit()

    future = submit_inference_job(doc_id=doc_id, file_bytes=raw_bytes, filename=target.name, actor_name=actor["name"])
    future.result(timeout=300)
    db.expire_all()
    refreshed = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
    assert refreshed is not None
    return _to_detail(refreshed)


@router.get("", response_model=List[DocumentSummaryOut])
def list_documents(
    routing_decision: Optional[str] = None,
    review_status: Optional[str] = None,
    predicted_class: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    actor: dict = Depends(get_current_actor),
):
    q = db.query(DocumentRecord)
    if routing_decision:
        q = q.filter(DocumentRecord.routing_decision == routing_decision)
    if review_status:
        q = q.filter(DocumentRecord.review_status == review_status)
    if predicted_class:
        q = q.filter(DocumentRecord.predicted_class == predicted_class)
    docs = q.order_by(DocumentRecord.created_at.desc()).limit(limit).all()
    return [_to_summary(d) for d in docs]


@router.get("/{doc_id}", response_model=DocumentDetailOut)
def get_document(
    doc_id: str,
    db: Session = Depends(get_db),
    actor: dict = Depends(get_current_actor),
):
    doc = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return _to_detail(doc)


@router.get("/{doc_id}/artifacts/{kind}")
def get_artifact_image(
    doc_id: str,
    kind: str,
    actor: dict = Depends(get_current_actor),
):
    if kind not in ALLOWED_ARTIFACTS:
        raise HTTPException(status_code=400, detail="Unsupported artifact kind.")
    path = settings.UPLOADS_DIR / doc_id / f"{kind}.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(path, media_type="image/png")

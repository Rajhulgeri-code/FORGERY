"""Reviewer queue, human-in-the-loop decisions, and append-only audit log endpoints (Section IV-C)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.app.auth import get_current_actor, require_roles
from backend.app.config import settings
from backend.app.database import DB_BACKEND, get_db
from backend.app.models import AuditLogRecord, DocumentRecord
from backend.app.routers.documents import _to_detail, _to_summary
from backend.app.schemas import (
    AuditLogOut,
    DashboardMetricsOut,
    DocumentDetailOut,
    DocumentSummaryOut,
    ReviewDecisionRequest,
)

router = APIRouter(prefix="/api/v1/review", tags=["Review & Audit"])


@router.get("/metrics", response_model=DashboardMetricsOut)
def get_dashboard_metrics(
    db: Session = Depends(get_db),
    actor: dict = Depends(require_roles("SENIOR_REVIEWER", "COMPLIANCE_OFFICER")),
):
    total = db.query(func.count(DocumentRecord.id)).scalar() or 0
    cleared = db.query(func.count(DocumentRecord.id)).filter(DocumentRecord.routing_decision == "CLEARED").scalar() or 0
    manual = db.query(func.count(DocumentRecord.id)).filter(DocumentRecord.routing_decision == "MANUAL_REVIEW").scalar() or 0
    flagged = db.query(func.count(DocumentRecord.id)).filter(DocumentRecord.routing_decision == "FLAGGED_FORGERY").scalar() or 0
    approved = db.query(func.count(DocumentRecord.id)).filter(DocumentRecord.review_status == "APPROVED").scalar() or 0
    rejected = db.query(func.count(DocumentRecord.id)).filter(DocumentRecord.review_status == "REJECTED").scalar() or 0
    pending = db.query(func.count(DocumentRecord.id)).filter(DocumentRecord.review_status == "PENDING").scalar() or 0
    avg_ms = db.query(func.avg(DocumentRecord.processing_time_ms)).scalar() or 0.0

    return DashboardMetricsOut(
        total_documents=int(total),
        cleared_count=int(cleared),
        manual_review_count=int(manual),
        flagged_forgery_count=int(flagged),
        approved_count=int(approved),
        rejected_count=int(rejected),
        pending_review_count=int(pending),
        avg_processing_time_ms=round(float(avg_ms), 1),
        db_backend=DB_BACKEND,
        model_version=settings.MODEL_VERSION,
        thresholds={"tau_l": settings.TAU_LOW, "tau_h": settings.TAU_HIGH},
    )


@router.get("/queue", response_model=List[DocumentSummaryOut])
def get_review_queue(
    include_resolved: bool = Query(default=False),
    db: Session = Depends(get_db),
    actor: dict = Depends(require_roles("SENIOR_REVIEWER", "COMPLIANCE_OFFICER")),
):
    q = db.query(DocumentRecord).filter(
        DocumentRecord.routing_decision.in_(["MANUAL_REVIEW", "FLAGGED_FORGERY"])
    )
    if not include_resolved:
        q = q.filter(DocumentRecord.review_status == "PENDING")
    docs = q.order_by(DocumentRecord.fused_score_s.desc(), DocumentRecord.created_at.desc()).limit(100).all()
    return [_to_summary(d) for d in docs]


@router.post("/{doc_id}/decision", response_model=DocumentDetailOut)
def submit_review_decision(
    doc_id: str,
    payload: ReviewDecisionRequest,
    db: Session = Depends(get_db),
    actor: dict = Depends(require_roles("SENIOR_REVIEWER", "COMPLIANCE_OFFICER")),
):
    doc = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    prev_status = doc.review_status
    doc.review_status = payload.decision
    doc.updated_at = datetime.now(timezone.utc)

    # Append-only audit trail entry (Section IV-C)
    audit = AuditLogRecord(
        document_id=doc.id,
        reviewer=actor["name"],
        decision=payload.decision,
        remarks=payload.remarks.strip() or f"Marked as {payload.decision} by reviewer.",
        model_version=doc.model_version,
        previous_status=prev_status,
        new_status=payload.decision,
    )
    db.add(audit)
    db.commit()
    db.refresh(doc)
    return _to_detail(doc, include_audit=actor["role"] == "COMPLIANCE_OFFICER")


@router.get("/audit-logs", response_model=List[AuditLogOut])
def list_audit_logs(
    document_id: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
    actor: dict = Depends(require_roles("COMPLIANCE_OFFICER")),
):
    q = db.query(AuditLogRecord)
    if document_id:
        q = q.filter(AuditLogRecord.document_id == document_id)
    rows = q.order_by(AuditLogRecord.timestamp.desc(), AuditLogRecord.id.desc()).limit(limit).all()
    return [
        AuditLogOut(
            id=r.id,
            document_id=r.document_id,
            reviewer=r.reviewer,
            timestamp=r.timestamp,
            decision=r.decision,
            remarks=r.remarks,
            model_version=r.model_version,
            previous_status=r.previous_status,
            new_status=r.new_status,
        )
        for r in rows
    ]

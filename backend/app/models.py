"""SQLAlchemy ORM models for Documents, Extracted Fields, and Append-Only Audit Trail (Section IV-C)."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, event
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DocumentRecord(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    source_format: Mapped[str] = mapped_column(String(32), default="image")
    status: Mapped[str] = mapped_column(String(32), default="QUEUED", index=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Classification (ViT-B/16)
    predicted_class: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    classification_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    class_probabilities_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    # OCR & NLP Extraction
    ocr_engine: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ocr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    validation_penalty_v: Mapped[float] = mapped_column(Float, default=0.0)
    all_validations_passed: Mapped[bool] = mapped_column(Boolean, default=True)
    consistency_notes_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Hybrid Forgery Signals & Localization
    cnn_score_pc: Mapped[float | None] = mapped_column(Float, nullable=True)
    ela_stat_e: Mapped[float | None] = mapped_column(Float, nullable=True)
    metadata_risk_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    field_penalty_v: Mapped[float | None] = mapped_column(Float, nullable=True)
    fused_score_s: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    forgery_verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)
    localization_boxes_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_flags_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    quality_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Confidence-based routing & Reviewer workflow
    routing_decision: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    routing_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    review_status: Mapped[str] = mapped_column(String(32), default="PENDING", index=True)

    processing_time_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), default="vit-hybrid-v1.0.0")
    submitted_by: Mapped[str] = mapped_column(String(128), default="reviewer@bank.local")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    fields: Mapped[list[ExtractedFieldRecord]] = relationship(
        "ExtractedFieldRecord", back_populates="document", cascade="all, delete-orphan"
    )
    audit_logs: Mapped[list[AuditLogRecord]] = relationship(
        "AuditLogRecord", back_populates="document", order_by="AuditLogRecord.timestamp.desc()"
    )


class ExtractedFieldRecord(Base):
    __tablename__ = "extracted_fields"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    field_name: Mapped[str] = mapped_column(String(128), nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    valid: Mapped[bool] = mapped_column(Boolean, default=True)
    validation_message: Mapped[str] = mapped_column(Text, default="")

    document: Mapped[DocumentRecord] = relationship("DocumentRecord", back_populates="fields")


class AuditLogRecord(Base):
    """Append-only compliance audit log (Section IV-C)."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(String(64), ForeignKey("documents.id"), index=True)
    reviewer: Mapped[str] = mapped_column(String(128), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
    decision: Mapped[str] = mapped_column(String(64), nullable=False)
    remarks: Mapped[str] = mapped_column(Text, default="")
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    previous_status: Mapped[str] = mapped_column(String(32), default="PENDING")
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)

    document: Mapped[DocumentRecord] = relationship("DocumentRecord", back_populates="audit_logs")


# Enforce append-only semantics at ORM level
@event.listens_for(AuditLogRecord, "before_update")
def _forbid_audit_update(_mapper, _connection, _target):
    raise ValueError("AuditLogRecord is append-only and cannot be modified.")


@event.listens_for(AuditLogRecord, "before_delete")
def _forbid_audit_delete(_mapper, _connection, _target):
    raise ValueError("AuditLogRecord is append-only and cannot be deleted.")

"""Pydantic schemas for FastAPI REST endpoints (Section IV-B, IV-C)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TokenRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    reviewer_name: str
    role: str


class ExtractedFieldOut(BaseModel):
    field_name: str
    value: str
    confidence: float
    valid: bool
    validation_message: str


class LocalizationBoxOut(BaseModel):
    x: int
    y: int
    w: int
    h: int
    x_norm: float
    y_norm: float
    w_norm: float
    h_norm: float
    confidence: float
    reason: str


class AuditLogOut(BaseModel):
    id: int
    document_id: str
    reviewer: str
    timestamp: datetime
    decision: str
    remarks: str
    model_version: str
    previous_status: str
    new_status: str


class DocumentSummaryOut(BaseModel):
    id: str
    filename: str
    source_format: str
    status: str
    predicted_class: Optional[str] = None
    classification_confidence: Optional[float] = None
    fused_score_s: Optional[float] = None
    forgery_verdict: Optional[str] = None
    routing_decision: Optional[str] = None
    review_status: str
    processing_time_ms: Optional[float] = None
    model_version: str
    created_at: datetime


class DocumentDetailOut(DocumentSummaryOut):
    error_message: Optional[str] = None
    class_probabilities: Dict[str, float] = Field(default_factory=dict)
    ocr_engine: Optional[str] = None
    ocr_confidence: Optional[float] = None
    raw_text: Optional[str] = None
    validation_penalty_v: float = 0.0
    all_validations_passed: bool = True
    consistency_notes: List[str] = Field(default_factory=list)
    cnn_score_pc: Optional[float] = None
    ela_stat_e: Optional[float] = None
    metadata_risk_m: Optional[float] = None
    field_penalty_v: Optional[float] = None
    localization_boxes: List[LocalizationBoxOut] = Field(default_factory=list)
    metadata_flags: List[Dict[str, str]] = Field(default_factory=list)
    metadata_summary: Dict[str, Any] = Field(default_factory=dict)
    quality: Dict[str, Any] = Field(default_factory=dict)
    routing_reason: Optional[str] = None
    submitted_by: str
    fields: List[ExtractedFieldOut] = Field(default_factory=list)
    audit_logs: List[AuditLogOut] = Field(default_factory=list)
    artifacts: Dict[str, str] = Field(default_factory=dict)


class ReviewDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(APPROVED|REJECTED)$")
    remarks: str = Field(default="", max_length=1000)


class DashboardMetricsOut(BaseModel):
    total_documents: int
    cleared_count: int
    manual_review_count: int
    flagged_forgery_count: int
    approved_count: int
    rejected_count: int
    pending_review_count: int
    avg_processing_time_ms: float
    db_backend: str
    model_version: str
    thresholds: Dict[str, float]

"""Background inference worker pool for concurrent document processing (Section IV-B)."""
from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone

from backend.app.database import SessionLocal
from backend.app.models import AuditLogRecord, DocumentRecord, ExtractedFieldRecord
from backend.ml.pipeline import get_pipeline

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="veridoc-worker")
_pipeline_lock = threading.Lock()


def _run_inference_job(doc_id: str, file_bytes: bytes, filename: str, actor_name: str) -> None:
    db = SessionLocal()
    try:
        doc = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        if not doc:
            return
        doc.status = "PROCESSING"
        db.commit()

        # Run unified ML pipeline (serialize PyTorch GPU/Grad-CAM calls safely)
        with _pipeline_lock:
            pipeline = get_pipeline()
            result = pipeline.process_document(doc_id=doc_id, file_bytes=file_bytes, filename=filename)

        doc.status = "COMPLETED"
        doc.source_format = result["source_format"]
        doc.processing_time_ms = result["processing_time_ms"]
        doc.model_version = result["model_version"]
        doc.quality_json = json.dumps(result["quality"])

        cls_info = result["classification"]
        doc.predicted_class = cls_info["predicted_class"]
        doc.classification_confidence = cls_info["confidence"]
        doc.class_probabilities_json = json.dumps(cls_info["probabilities"])

        ext = result["extraction"]
        doc.ocr_engine = ext["engine_used"]
        doc.ocr_confidence = ext["avg_confidence"]
        doc.raw_text = ext["raw_text"]
        doc.validation_penalty_v = ext["validation_penalty_v"]
        doc.all_validations_passed = ext["all_validations_passed"]
        doc.consistency_notes_json = json.dumps(ext["consistency_notes"])

        # Store extracted fields
        db.query(ExtractedFieldRecord).filter(ExtractedFieldRecord.document_id == doc_id).delete()
        for f in ext["fields"]:
            db.add(
                ExtractedFieldRecord(
                    document_id=doc_id,
                    field_name=f["field_name"],
                    value=f["value"],
                    confidence=f["confidence"],
                    valid=f["valid"],
                    validation_message=f["validation_message"],
                )
            )

        forg = result["forgery"]
        doc.cnn_score_pc = forg["cnn_score_pc"]
        doc.ela_stat_e = forg["ela_stat_e"]
        doc.metadata_risk_m = forg["metadata_risk_m"]
        doc.field_penalty_v = forg["field_penalty_v"]
        doc.fused_score_s = forg["fused_score_s"]
        doc.forgery_verdict = forg["verdict"]
        doc.localization_boxes_json = json.dumps(forg["boxes"])
        doc.metadata_flags_json = json.dumps(forg["metadata_flags"])
        doc.metadata_summary_json = json.dumps(forg["metadata_summary"])

        routing = result["routing"]
        doc.routing_decision = routing["decision"]
        doc.routing_reason = routing["reason"]
        doc.review_status = "AUTO_CLEARED" if routing["decision"] == "CLEARED" else "PENDING"
        doc.updated_at = datetime.now(timezone.utc)

        # Write automated pipeline evaluation record to append-only audit trail
        db.add(
            AuditLogRecord(
                document_id=doc_id,
                reviewer=f"AI Pipeline ({actor_name})",
                decision=routing["decision"],
                remarks=routing["reason"],
                model_version=result["model_version"],
                previous_status="PROCESSING",
                new_status=doc.review_status,
            )
        )
        db.commit()
    except Exception as exc:
        logger.exception("Inference failed for document %s", doc_id)
        db.rollback()
        doc = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        if doc:
            doc.status = "FAILED"
            doc.error_message = str(exc)
            db.commit()
    finally:
        db.close()


def submit_inference_job(doc_id: str, file_bytes: bytes, filename: str, actor_name: str) -> Future:
    return _executor.submit(_run_inference_job, doc_id, file_bytes, filename, actor_name)

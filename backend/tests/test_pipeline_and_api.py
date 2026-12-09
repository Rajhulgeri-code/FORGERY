"""Unit and integration tests for VeriDoc Forensics pipeline, routing, OCR validation, and API."""
from __future__ import annotations

import io
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import settings
from backend.app.database import SessionLocal
from backend.app.main import app
from backend.app.models import AuditLogRecord
from backend.ml.classifier import ClassificationResult
from backend.ml.dataset_gen import apply_tampering, render_document
from backend.ml.forensics import extract_forensic_maps, inspect_metadata
from backend.ml.ocr_nlp import ExtractedFieldItem, OCRExtractionResult, OCRNLPService, verhoeff_valid
from backend.ml.pipeline import decide_routing
from backend.ml.preprocessing import preprocess_document


def test_preprocessing_preserves_original():
    bgr, _boxes, _ = render_document("Cheque", seed=101)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    bundle = preprocess_document(buf.tobytes(), "cheque.jpg")
    assert bundle.original_bgr.shape == bgr.shape
    assert bundle.vit_input_rgb_224.shape == (224, 224, 3)


def test_forensic_maps_and_metadata_detection():
    bgr, boxes, _ = render_document("PAN card", seed=202)
    tampered, mask, _mode = apply_tampering(bgr, boxes, __import__("random").Random(7), mode="text_replacement")
    assert mask.sum() > 0

    maps = extract_forensic_maps(tampered)
    assert maps.rgb_224.shape == (224, 224, 3)
    assert maps.ela_224.shape == (224, 224, 3)
    assert maps.edge_224.shape == (224, 224, 1)
    assert maps.freq_224.shape == (224, 224, 1)
    assert 0.0 <= maps.ela_stat <= 1.0

    # Metadata editing signature test
    pil = Image.fromarray(cv2.cvtColor(tampered, cv2.COLOR_BGR2RGB))
    exif = pil.getexif()
    exif[0x0131] = "Adobe Photoshop 25.0"
    exif[0x0132] = "2025:03:01 12:00:00"
    exif[0x9003] = "2025:01:10 08:00:00"
    bio = io.BytesIO()
    pil.save(bio, format="JPEG", quality=92, exif=exif)
    report = inspect_metadata(bio.getvalue(), "pan_edited.jpg")
    assert report.risk_score >= 0.45
    assert any(f["rule"] == "editing_software_exif" for f in report.flags)


def test_ocr_validation_rules():
    assert verhoeff_valid("499118193728") is False
    svc = OCRNLPService()
    fields, notes, penalty = svc._parse_and_validate_fields(
        "Cheque",
        "Pay: Rahul Sharma\nRupees Seventy Five Thousand Only\nRs. 7,500/-\nA/c No. 123456789012\nIFSC: SBIN0001428\nDate: 12/02/2025",
        avg_conf=0.92,
    )
    assert any(not f.valid and f.field_name == "Amount in Words" for f in fields)
    assert penalty > 0.0
    assert len(notes) >= 1


def test_confidence_based_routing():
    cls_hi = ClassificationResult("PAN card", 0.96, {"PAN card": 0.96})
    cls_lo = ClassificationResult("PAN card", 0.50, {"PAN card": 0.50})
    ocr_ok = OCRExtractionResult("EasyOCR", "ok", 0.91, [ExtractedFieldItem("PAN", "ABCDE1234F", 0.95, True, "ok")], [], 0.0, True)

    assert decide_routing(0.15, cls_hi, ocr_ok).decision == "CLEARED"
    assert decide_routing(0.55, cls_hi, ocr_ok).decision == "MANUAL_REVIEW"
    assert decide_routing(0.15, cls_lo, ocr_ok).decision == "MANUAL_REVIEW"
    assert decide_routing(0.85, cls_hi, ocr_ok).decision == "FLAGGED_FORGERY"


def test_api_end_to_end_and_append_only_audit():
    with TestClient(app) as client:
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # Token auth
        headers = {"Authorization": f"Bearer {settings.BANK_API_TOKEN}"}
        bgr, _boxes, _ = render_document("PAN card", seed=303)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        assert ok

        up = client.post(
            "/api/v1/documents/upload?wait=true",
            headers=headers,
            files={"file": ("test_pan.jpg", buf.tobytes(), "image/jpeg")},
        )
        assert up.status_code == 201
        doc = up.json()
        doc_id = doc["id"]
        assert doc["status"] == "COMPLETED"
        assert doc["predicted_class"] in settings.DOCUMENT_CLASSES
        assert "overlay" in doc["artifacts"]

        # Reviewer decision writes append-only audit entry
        dec = client.post(
            f"/api/v1/review/{doc_id}/decision",
            headers=headers,
            json={"decision": "APPROVED", "remarks": "Automated test approval"},
        )
        assert dec.status_code == 200
        assert dec.json()["review_status"] == "APPROVED"

        logs = client.get(f"/api/v1/review/audit-logs?document_id={doc_id}", headers=headers).json()
        assert len(logs) >= 2

        # Verify ORM forbids updating audit logs
        db = SessionLocal()
        try:
            row = db.query(AuditLogRecord).filter(AuditLogRecord.document_id == doc_id).first()
            assert row is not None
            row.remarks = "tampered"
            with pytest.raises(ValueError, match="append-only"):
                db.commit()
            db.rollback()
        finally:
            db.close()

"""Tests for preprocessing, OCR validation, model readiness, and API role access."""
from __future__ import annotations

import io
import json
import uuid
from concurrent.futures import Future
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.config import settings
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import AuditLogRecord, DocumentRecord
from backend.ml.build_dataset_manifests import build_classification_manifest
from backend.ml.classifier import ClassificationResult, DocumentClassifierService
from backend.ml.data_provenance import require_real_labeled_provenance
from backend.ml.forensics import extract_forensic_maps, inspect_metadata
from backend.ml.hybrid_detector import ForgeryAnalysisResult
from backend.ml import local_document_ai
from backend.ml.local_document_ai import LocalPaddleOCR, LocalQwenFieldExtractor
from backend.ml.ocr_nlp import (
    ExtractedFieldItem,
    OCRExtractionResult,
    OCRNLPService,
    infer_document_type_from_ocr_text,
    verhoeff_valid,
)
from backend.ml.pipeline import VerificationPipeline, decide_routing
from backend.ml.preprocessing import preprocess_document
from backend.ml.train_classifier import _load_splits


def _document_image() -> np.ndarray:
    image = np.full((640, 960, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (28, 28), (932, 612), (80, 80, 80), 3)
    cv2.putText(image, "BANK DOCUMENT", (70, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.putText(image, "Account Number: 123456789012", (70, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    return image


def _jpeg_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return encoded.tobytes()


def test_preprocessing_preserves_original():
    bgr = _document_image()
    bundle = preprocess_document(_jpeg_bytes(bgr), "document.jpg")
    assert bundle.original_bgr.shape == bgr.shape
    assert bundle.vit_input_rgb_224.shape == (224, 224, 3)


def test_forensic_maps_and_metadata_detection():
    tampered = _document_image()
    tampered[260:310, 420:760] = 245
    cv2.putText(tampered, "999999", (430, 298), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    maps = extract_forensic_maps(tampered)
    assert maps.rgb_224.shape == (224, 224, 3)
    assert maps.ela_224.shape == (224, 224, 3)
    assert maps.edge_224.shape == (224, 224, 1)
    assert maps.freq_224.shape == (224, 224, 1)
    assert 0.0 <= maps.ela_stat <= 1.0

    pil = Image.fromarray(cv2.cvtColor(tampered, cv2.COLOR_BGR2RGB))
    exif = pil.getexif()
    exif[0x0131] = "Adobe Photoshop 25.0"
    exif[0x0132] = "2025:03:01 12:00:00"
    exif[0x9003] = "2025:01:10 08:00:00"
    bio = io.BytesIO()
    pil.save(bio, format="JPEG", quality=92, exif=exif)
    report = inspect_metadata(bio.getvalue(), "edited_document.jpg")
    assert report.risk_score >= 0.45
    assert any(flag["rule"] == "editing_software_exif" for flag in report.flags)


def test_pipeline_saves_forensic_maps_without_trained_models(tmp_path, monkeypatch):
    pipeline = VerificationPipeline.__new__(VerificationPipeline)
    pipeline.classifier = SimpleNamespace(is_trained=False, training_data_provenance="unreported")
    def unavailable_zero_shot(_image):
        raise OSError("pretrained weights unavailable for this test")

    pipeline.zero_shot_classifier = SimpleNamespace(predict=unavailable_zero_shot)
    pipeline.forgery_detector = SimpleNamespace(is_trained=False, training_data_provenance="unreported")
    pipeline.ocr_nlp = SimpleNamespace(
        extract_and_validate=lambda _image, _doc_class: OCRExtractionResult(
            engine_used="test",
            raw_text="",
            avg_confidence=0.0,
        )
    )
    pipeline._update_prototype_mode()
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path)

    result = pipeline.process_document(
        doc_id="doc_forensics_only",
        file_bytes=_jpeg_bytes(_document_image()),
        filename="document.jpg",
    )

    assert result["classification"] == {
        "predicted_class": None,
        "confidence": None,
        "probabilities": {},
    }
    assert result["forgery"]["verdict"] == "UNAVAILABLE"
    assert result["forgery"]["fused_score_s"] is None
    assert result["routing"]["decision"] == "MANUAL_REVIEW"
    for artifact in ("original.png", "enhanced.png", "ela.png", "edge.png", "freq.png"):
        assert (tmp_path / "doc_forensics_only" / artifact).is_file()
    assert not (tmp_path / "doc_forensics_only" / "heatmap.png").exists()


def test_pipeline_shows_unvalidated_model_previews_but_requires_manual_review(tmp_path, monkeypatch):
    seen_ocr_classes = []
    pipeline = VerificationPipeline.__new__(VerificationPipeline)
    pipeline.classifier = SimpleNamespace(
        is_trained=True,
        training_data_provenance="synthetic-only prototype",
        predict=lambda _image: ClassificationResult(
            "Cheque",
            0.91,
            {"Cheque": 0.91, "PAN card": 0.09},
        ),
    )
    pipeline.zero_shot_classifier = SimpleNamespace(
        predict=lambda _image: ClassificationResult(
            "Aadhaar card",
            0.71,
            {"Aadhaar card": 0.71, "Cheque": 0.29},
        )
    )
    pipeline.forgery_detector = SimpleNamespace(
        is_trained=True,
        training_data_provenance="synthetic-only prototype",
        analyze=lambda **_kwargs: ForgeryAnalysisResult(
            cnn_score_pc=0.88,
            ela_stat_e=0.31,
            metadata_risk_m=0.0,
            field_penalty_v=0.0,
            fused_score_s=0.84,
            verdict="PROTOTYPE_SCORE",
            heatmap_rgb=np.zeros((640, 960, 3), dtype=np.uint8),
            overlay_bgr=np.zeros((640, 960, 3), dtype=np.uint8),
        ),
    )
    pipeline.ocr_nlp = SimpleNamespace(
        extract_and_validate=lambda _image, doc_class: (
            seen_ocr_classes.append(doc_class)
            or OCRExtractionResult(engine_used="test", raw_text="", avg_confidence=0.0)
        )
    )
    pipeline._update_prototype_mode()
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path)

    result = pipeline.process_document(
        doc_id="doc_prototype_preview",
        file_bytes=_jpeg_bytes(_document_image()),
        filename="document.jpg",
    )

    assert result["classification"]["predicted_class"] == "Aadhaar card"
    assert result["classification"]["confidence"] == 0.71
    assert result["forgery"]["fused_score_s"] == 0.84
    assert result["forgery"]["verdict"] == "PROTOTYPE_SCORE"
    assert result["routing"]["decision"] == "MANUAL_REVIEW"
    assert result["routing"]["requires_human_review"] is True
    assert result["model_version"] == "siglip2-zero-shot-preview"
    assert seen_ocr_classes == ["Unknown"]
    for artifact in ("heatmap.png", "overlay.png"):
        assert (tmp_path / "doc_prototype_preview" / artifact).is_file()


def test_pipeline_uses_siglip_suggestion_without_a_classifier_checkpoint(tmp_path, monkeypatch):
    pipeline = VerificationPipeline.__new__(VerificationPipeline)
    pipeline.classifier = SimpleNamespace(is_trained=False, training_data_provenance="unreported")
    pipeline.zero_shot_classifier = SimpleNamespace(
        predict=lambda _image: ClassificationResult("Cheque", 0.62, {"Cheque": 0.62})
    )
    pipeline.forgery_detector = SimpleNamespace(is_trained=False, training_data_provenance="unreported")
    pipeline.ocr_nlp = SimpleNamespace(
        extract_and_validate=lambda _image, _doc_class: OCRExtractionResult(
            engine_used="test",
            raw_text="",
            avg_confidence=0.0,
        )
    )
    pipeline._update_prototype_mode()
    monkeypatch.setattr(settings, "UPLOADS_DIR", tmp_path)

    result = pipeline.process_document(
        doc_id="doc_zero_shot_only",
        file_bytes=_jpeg_bytes(_document_image()),
        filename="document.jpg",
    )

    assert result["classification"]["predicted_class"] == "Cheque"
    assert result["model_version"] == "siglip2-zero-shot-preview"
    assert result["forgery"]["verdict"] == "UNAVAILABLE"
    assert result["routing"]["decision"] == "MANUAL_REVIEW"


def test_ocr_validation_rules():
    assert verhoeff_valid("499118193728") is False
    service = OCRNLPService()
    fields, notes, penalty = service._parse_and_validate_fields(
        "Cheque",
        "Pay: Rahul Sharma\nRupees Seventy Five Thousand Only\nRs. 7,500/-\nA/c No. 123456789012\nIFSC: SBIN0001428\nDate: 12/02/2025",
        avg_conf=0.92,
    )
    assert any(not item.valid and item.field_name == "Amount in Words" for item in fields)
    assert penalty > 0.0
    assert notes


def test_ocr_extracts_rupee_amounts_from_bank_statements():
    fields, _notes, _penalty = OCRNLPService()._parse_and_validate_fields(
        "Bank statement",
        "Account Number: 123456789012\nClosing Balance: ₹12,345.50",
        avg_conf=0.95,
    )
    closing_balance = next(field for field in fields if field.field_name == "Closing Balance")
    assert closing_balance.value == "INR 12,345.50"
    assert closing_balance.valid


def test_ocr_document_type_cues_are_specific_and_drive_field_extraction(monkeypatch):
    assert infer_document_type_from_ocr_text(
        "Unique Identification Authority of India Aadhaar"
    ) == "Aadhaar card"
    assert infer_document_type_from_ocr_text("Customer details and account information") is None

    service = OCRNLPService()
    monkeypatch.setattr(
        service,
        "recognize_text",
        lambda _image: (
            "EasyOCR",
            "Unique Identification Authority of India\nAadhaar 499118193728",
            0.95,
            [],
        ),
    )
    monkeypatch.setattr(service._field_extractor, "extract", lambda _doc_class, _text: [])
    result = service.extract_and_validate(np.zeros((320, 480, 3), dtype=np.uint8), "Cheque")

    assert result.document_type_hint == "Aadhaar card"
    assert any(field.field_name == "Aadhaar Number" for field in result.fields)
    assert not any(field.field_name == "Cheque Amount (Numeric)" for field in result.fields)
    assert result.consistency_notes[0].startswith("OCR document-type cue: Aadhaar card")


def test_easyocr_reconstructs_reading_order_and_extracts_fields(monkeypatch):
    class Reader:
        def readtext(self, _image, detail, paragraph):
            assert detail == 1
            assert paragraph is False
            return [
                ([[80, 20], [150, 20], [150, 40], [80, 40]], "Dinesh", 0.96),
                ([[10, 20], [65, 20], [65, 40], [10, 40]], "Name:", 0.97),
                ([[160, 20], [230, 20], [230, 40], [160, 40]], "Hulgen", 0.93),
                ([[90, 70], [220, 70], [220, 90], [90, 90]], "6440 1045 6218", 0.95),
                ([[10, 70], [75, 70], [75, 90], [10, 90]], "Aadhaar", 0.96),
            ]

    service = OCRNLPService()
    monkeypatch.setattr(
        service,
        "_get_paddleocr",
        lambda: SimpleNamespace(
            recognize=lambda _image, _scale: pytest.fail(
                "PaddleOCR should be skipped for confident, structured EasyOCR text"
            )
        ),
    )
    monkeypatch.setattr(service, "_get_easyocr", lambda: Reader())
    monkeypatch.setattr(
        service,
        "_run_tesseract",
        lambda _image: pytest.fail(
            "Tesseract should be skipped for confident, structured EasyOCR text"
        ),
    )
    engine, raw_text, _confidence, _boxes = service.recognize_text(
        np.zeros((320, 480, 3), dtype=np.uint8)
    )

    assert engine == "EasyOCR"
    assert raw_text == "Name: Dinesh Hulgen\nAadhaar 6440 1045 6218"
    fields, _notes, _penalty = service._parse_and_validate_fields(
        "Aadhaar card", raw_text, avg_conf=0.95
    )
    extracted = {item.field_name: item.value for item in fields}
    assert extracted["Holder / Applicant Name"] == "Dinesh Hulgen"
    assert extracted["Aadhaar Number"] == "6440 1045 6218"


def test_ocr_uses_paddle_fallback_when_easyocr_is_uncertain(monkeypatch):
    class Reader:
        def readtext(self, _image, detail, paragraph):
            assert detail == 1
            assert paragraph is False
            return [([[10, 10], [80, 10], [80, 30], [10, 30]], "PAN ABCDE1234F", 0.2)]

    paddle_calls = []
    paddle_boxes = [{
        "text": "PAN ABCDE1234F",
        "conf": 0.98,
        "bbox": [10, 10, 100, 20],
    }]
    service = OCRNLPService()
    monkeypatch.setattr(
        service,
        "_get_paddleocr",
        lambda: SimpleNamespace(
            recognize=lambda _image, _scale: (
                paddle_calls.append(True) or paddle_boxes,
                0.98,
            )
        ),
    )
    monkeypatch.setattr(service, "_get_easyocr", lambda: Reader())
    monkeypatch.setattr(
        service,
        "_run_tesseract",
        lambda _image: (_ for _ in ()).throw(FileNotFoundError("tesseract unavailable")),
    )

    engine, raw_text, _confidence, _boxes = service.recognize_text(
        np.zeros((320, 480, 3), dtype=np.uint8)
    )

    assert paddle_calls
    assert engine == "PaddleOCR PP-OCRv5"
    assert raw_text == "PAN ABCDE1234F"


def test_local_ai_field_candidates_must_match_ocr_source():
    fields = [
        ExtractedFieldItem("PAN Number", "Not detected", 0.2, False, "Missing PAN"),
    ]
    merged = OCRNLPService._merge_model_fields(
        fields,
        [
            ("PAN Number", "ABCDE1234F"),
            ("Aadhaar Number", "1111 2222 3333"),
        ],
        "PAN Number: ABCDE1234F\nAadhaar Number: 6440 1045 6218",
        0.9,
    )
    extracted = {item.field_name: item for item in merged}

    assert extracted["PAN Number"].value == "ABCDE1234F"
    assert extracted["PAN Number"].valid is True
    assert "Aadhaar Number" not in extracted
    assert LocalQwenFieldExtractor._field_pairs(
        {"fields": {"name": "Dinesh Hulgen", "unknown field": "invented"}}
    ) == [("Holder / Applicant Name", "Dinesh Hulgen")]
    assert LocalPaddleOCR._parse_result(
        SimpleNamespace(json={"res": {
            "rec_texts": ["Name"],
            "rec_scores": np.asarray([0.95]),
            "rec_boxes": np.asarray([[10, 20, 50, 40]]),
        }}),
        scale=2.0,
    ) == ([{"text": "Name", "conf": 0.95, "bbox": [5, 10, 20, 10]}], 0.95)


def test_paddle_preloads_sklearn_openmp_runtime_on_windows(monkeypatch, tmp_path):
    runtime_directory = tmp_path / "sklearn" / ".libs"
    runtime_directory.mkdir(parents=True)
    runtime_path = runtime_directory / "vcomp140.dll"
    runtime_path.write_bytes(b"runtime")
    loaded_runtime_paths = []
    dll_directory_handles = []

    monkeypatch.setattr(local_document_ai.sys, "platform", "win32")
    monkeypatch.setattr(
        local_document_ai,
        "find_spec",
        lambda _name: SimpleNamespace(origin=str(tmp_path / "sklearn" / "__init__.py")),
    )
    monkeypatch.setattr(
        local_document_ai.os,
        "add_dll_directory",
        lambda path: dll_directory_handles.append(path) or object(),
        raising=False,
    )
    monkeypatch.setattr(
        local_document_ai.ctypes,
        "WinDLL",
        lambda path: loaded_runtime_paths.append(path),
        raising=False,
    )

    ocr = LocalPaddleOCR()
    ocr._prepare_windows_runtime()

    assert loaded_runtime_paths == [str(runtime_path)]
    assert dll_directory_handles == [str(runtime_directory)]
    assert len(ocr._windows_dll_handles) == 1


def test_qwen_limits_fields_to_document_type_and_ocr_source(monkeypatch):
    import torch

    captured_payload = {}

    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, messages, **_kwargs):
            captured_payload.update(json.loads(messages[1]["content"]))
            return "prompt"

        def __call__(self, _prompt, **_kwargs):
            return {"input_ids": torch.tensor([[1]])}

        def decode(self, _tokens, **_kwargs):
            return json.dumps({
                "fields": {
                    "PAN Number": "ABCDE1234F",
                    "Employee ID": "EID1234567890",
                }
            })

    class Model:
        def generate(self, input_ids, **_kwargs):
            return torch.cat((input_ids, torch.tensor([[2]])), dim=1)

    extractor = LocalQwenFieldExtractor()
    extractor._model = Model()
    extractor._tokenizer = Tokenizer()
    extractor._device = torch.device("cpu")
    monkeypatch.setattr(extractor, "_load_model", lambda: None)

    fields = extractor.extract(
        "PAN card",
        "PAN Number: ABCDE1234F\nEmployee ID: EID1234567890",
    )

    assert captured_payload["allowed_field_names"] == [
        "Holder / Applicant Name", "Date of Birth", "PAN Number"
    ]
    assert fields == [("PAN Number", "ABCDE1234F")]


def test_easyocr_requests_english_and_hindi(monkeypatch):
    import easyocr

    requested_languages = []
    monkeypatch.setattr(
        easyocr,
        "Reader",
        lambda languages, gpu, verbose: requested_languages.extend(languages) or object(),
    )
    service = OCRNLPService()
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    assert service._get_easyocr() is not None
    assert requested_languages == ["en", "hi"]


def test_training_provenance_requires_real_verified_source_disjoint_data(tmp_path):
    provenance_path = tmp_path / "classification_data_provenance.json"
    provenance_path.write_text(
        json.dumps({
            "source": "Public document images v1",
            "license": "CC BY 4.0",
            "data_type": "real",
            "labels_verified": True,
            "intended_use_authorized": False,
            "split_strategy": "source_disjoint",
            "source_disjoint_verified": True,
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="permits the intended"):
        require_real_labeled_provenance(
            tmp_path,
            "classification_data_provenance.json",
            "Public document images v1, CC BY 4.0",
        )

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["intended_use_authorized"] = True
    provenance["split_strategy"] = "random_image_split"
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    with pytest.raises(ValueError, match="source_disjoint"):
        require_real_labeled_provenance(
            tmp_path,
            "classification_data_provenance.json",
            "Public document images v1, CC BY 4.0",
        )

    provenance_path.write_text(
        json.dumps({
            "source": "Generated examples",
            "license": "locally generated",
            "data_type": "synthetic",
            "labels_verified": False,
            "intended_use_authorized": False,
            "split_strategy": "source_disjoint",
            "source_disjoint_verified": False,
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="real documents"):
        require_real_labeled_provenance(
            tmp_path,
            "classification_data_provenance.json",
            "Generated examples, locally generated",
        )


def test_ocr_keeps_low_confidence_easyocr_text_when_tesseract_is_unavailable(monkeypatch):
    class Reader:
        def readtext(self, _image, detail, paragraph):
            assert detail == 1
            assert paragraph is False
            return [([[10, 10], [80, 10], [80, 30], [10, 30]], "PAN ABCDE1234F", 0.2)]

    service = OCRNLPService()
    monkeypatch.setattr(
        service,
        "_get_paddleocr",
        lambda: SimpleNamespace(recognize=lambda _image, _scale: ([], 0.0)),
    )
    monkeypatch.setattr(service, "_get_easyocr", lambda: Reader())
    monkeypatch.setattr(
        service,
        "_run_tesseract",
        lambda _image: (_ for _ in ()).throw(FileNotFoundError("tesseract unavailable")),
    )

    engine, raw_text, confidence, boxes = service.recognize_text(np.zeros((320, 480, 3), dtype=np.uint8))

    assert engine == "EasyOCR (low confidence)"
    assert raw_text == "PAN ABCDE1234F"
    assert confidence == 0.2
    assert len(boxes) == 1


def test_confidence_based_routing():
    classification = ClassificationResult("PAN card", 0.96, {"PAN card": 0.96})
    low_confidence = ClassificationResult("PAN card", 0.50, {"PAN card": 0.50})
    ocr = OCRExtractionResult(
        "EasyOCR",
        "ok",
        0.91,
        [ExtractedFieldItem("PAN", "ABCDE1234F", 0.95, True, "ok")],
        [],
        0.0,
        True,
    )
    assert decide_routing(0.15, classification, ocr).decision == "CLEARED"
    assert decide_routing(0.55, classification, ocr).decision == "MANUAL_REVIEW"
    assert decide_routing(0.15, low_confidence, ocr).decision == "MANUAL_REVIEW"
    assert decide_routing(0.85, classification, ocr).decision == "FLAGGED_FORGERY"
    assert decide_routing(0.15, classification, ocr, prototype_mode=True).decision == "MANUAL_REVIEW"
    prototype_result = decide_routing(0.85, classification, ocr, prototype_mode=True)
    assert prototype_result.decision == "MANUAL_REVIEW"
    assert "unvalidated" in prototype_result.reason.lower()
    assert "0.850" not in prototype_result.reason


def test_classifier_does_not_infer_without_a_trained_checkpoint(tmp_path):
    classifier = DocumentClassifierService(checkpoint_path=tmp_path / "missing.pt", device="cpu")
    assert classifier.is_trained is False
    with pytest.raises(RuntimeError, match="no trained checkpoint"):
        classifier.predict(np.zeros((224, 224, 3), dtype=np.uint8))


def test_manifest_builder_requires_every_real_class_and_split(tmp_path):
    root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        for class_name in settings.DOCUMENT_CLASSES:
            class_dir = root / "classification" / split / class_name
            class_dir.mkdir(parents=True)
            assert cv2.imwrite(str(class_dir / "sample.jpg"), _document_image())

    assert build_classification_manifest(root) == len(settings.DOCUMENT_CLASSES) * 3
    splits = _load_splits(root)
    assert {name: len(rows) for name, rows in splits.items()} == {"train": 7, "val": 7, "test": 7}

    (root / "classification" / "test" / settings.DOCUMENT_CLASSES[0] / "sample.jpg").unlink()
    with pytest.raises(ValueError, match="Missing"):
        build_classification_manifest(root)


def test_api_enforces_roles_and_keeps_audit_data_for_compliance_only(tmp_path):
    document_id = f"role-test-{uuid.uuid4().hex[:12]}"
    bank_document_id = f"bank-test-{uuid.uuid4().hex[:12]}"
    engine = create_engine(
        f"sqlite:///{tmp_path / 'role_test.db'}",
        connect_args={"check_same_thread": False},
    )
    test_session = sessionmaker(bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = test_session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            db = test_session()
            try:
                db.add(
                    DocumentRecord(
                        id=document_id,
                        filename="review-test.jpg",
                        status="COMPLETED",
                        review_status="PENDING",
                        model_version=settings.MODEL_VERSION,
                    )
                )
                db.add(
                    DocumentRecord(
                        id=bank_document_id,
                        filename="bank-owned.jpg",
                        status="COMPLETED",
                        review_status="PENDING",
                        model_version=settings.MODEL_VERSION,
                        submitted_by="Core Banking Platform Integration",
                    )
                )
                db.commit()
            finally:
                db.close()

            bank_headers = {"Authorization": f"Bearer {settings.BANK_API_TOKEN}"}
            bank_documents = client.get("/api/v1/documents", headers=bank_headers)
            assert bank_documents.status_code == 200
            assert [document["id"] for document in bank_documents.json()] == [bank_document_id]
            assert client.get(f"/api/v1/documents/{bank_document_id}", headers=bank_headers).status_code == 200
            assert client.get(f"/api/v1/documents/{document_id}", headers=bank_headers).status_code == 404
            assert client.get(
                f"/api/v1/documents/{document_id}/artifacts/original",
                headers=bank_headers,
            ).status_code == 404
            assert client.get("/api/v1/review/queue", headers=bank_headers).status_code == 403
            assert client.get("/api/v1/review/metrics", headers=bank_headers).status_code == 403
            assert client.get("/api/v1/review/audit-logs", headers=bank_headers).status_code == 403
            assert client.post(
                f"/api/v1/review/{document_id}/decision",
                headers=bank_headers,
                json={"decision": "APPROVED", "remarks": "should be denied"},
            ).status_code == 403

            senior_login = client.post(
                "/api/v1/auth/token",
                json={"username": "senior.reviewer@veridoc.bank", "password": "reviewer123"},
            )
            senior_headers = {"Authorization": f"Bearer {senior_login.json()['access_token']}"}
            decision = client.post(
                f"/api/v1/review/{document_id}/decision",
                headers=senior_headers,
                json={"decision": "APPROVED", "remarks": "Reviewed"},
            )
            assert decision.status_code == 200
            assert decision.json()["audit_logs"] == []
            assert client.get("/api/v1/review/audit-logs", headers=senior_headers).status_code == 403

            compliance_login = client.post(
                "/api/v1/auth/token",
                json={"username": "compliance.officer@veridoc.bank", "password": "officer123"},
            )
            compliance_headers = {"Authorization": f"Bearer {compliance_login.json()['access_token']}"}
            audit = client.get(f"/api/v1/review/audit-logs?document_id={document_id}", headers=compliance_headers)
            assert audit.status_code == 200
            assert len(audit.json()) == 1
            detail = client.get(f"/api/v1/documents/{document_id}", headers=compliance_headers)
            assert len(detail.json()["audit_logs"]) == 1

            db = test_session()
            try:
                row = db.query(AuditLogRecord).filter(AuditLogRecord.document_id == document_id).first()
                assert row is not None
                row.remarks = "tampered"
                with pytest.raises(ValueError, match="append-only"):
                    db.commit()
                db.rollback()
            finally:
                db.close()
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def test_health_reports_model_readiness_and_training_provenance():
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
    assert response.status_code == 200
    models = response.json()["models"]
    assert models["classification_ready"] == (settings.MODELS_DIR / "vit_classifier.pt").is_file()
    assert models["forgery_ready"] == (settings.MODELS_DIR / "hybrid_forgery.pt").is_file()
    assert isinstance(models["classification_training_provenance"], str)
    assert isinstance(models["forgery_training_provenance"], str)
    assert isinstance(models["prototype_mode"], bool)


def test_health_reports_classifier_training_provenance(tmp_path, monkeypatch):
    metadata_path = tmp_path / "vit_classifier.metadata.json"
    metadata_path.write_text(
        json.dumps({"training_data_provenance": "synthetic-only test"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path)

    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["models"]["classification_training_provenance"] == "synthetic-only test"
    assert response.json()["models"]["prototype_mode"] is True


def test_health_reports_forgery_training_provenance(tmp_path, monkeypatch):
    metadata_path = tmp_path / "hybrid_forgery.metadata.json"
    metadata_path.write_text(
        json.dumps({"training_data_provenance": "synthetic-only forgery test"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path)

    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["models"]["forgery_training_provenance"] == "synthetic-only forgery test"
    assert response.json()["models"]["prototype_mode"] is True


def test_upload_accepts_documents_without_model_checkpoints_for_forensic_preview(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(
        "backend.app.routers.documents.submit_inference_job",
        lambda **_kwargs: Future(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/documents/upload?wait=false",
            headers={"Authorization": f"Bearer {settings.BANK_API_TOKEN}"},
            files={"file": ("document.jpg", _jpeg_bytes(_document_image()), "image/jpeg")},
        )
    assert response.status_code == 201
    assert response.json()["status"] == "QUEUED"
    assert response.json()["predicted_class"] is None

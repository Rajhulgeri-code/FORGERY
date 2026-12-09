"""Unified End-to-End Document Verification & Forgery Detection Pipeline (Sections III-A to III-E)."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from backend.app.config import settings
from backend.ml.classifier import ClassificationResult, DocumentClassifierService
from backend.ml.forensics import (
    ForensicMaps,
    MetadataReport,
    extract_forensic_maps,
    inspect_metadata,
)
from backend.ml.hybrid_detector import ForgeryAnalysisResult, HybridForgeryDetectorService
from backend.ml.ocr_nlp import OCRExtractionResult, OCRNLPService
from backend.ml.preprocessing import PreprocessedBundle, preprocess_document


@dataclass
class RoutingDecision:
    decision: str          # CLEARED | MANUAL_REVIEW | FLAGGED_FORGERY
    reason: str
    requires_human_review: bool


def decide_routing(
    fused_score: float,
    cls_res: ClassificationResult,
    ocr_res: OCRExtractionResult,
) -> RoutingDecision:
    """Apply Section III-E confidence-based routing using (tau_l, tau_h) = (0.28, 0.78)."""
    tau_l = settings.TAU_LOW
    tau_h = settings.TAU_HIGH

    if fused_score >= tau_h:
        return RoutingDecision(
            decision="FLAGGED_FORGERY",
            reason=f"Fused forgery score s={fused_score:.3f} >= tau_h ({tau_h:.2f}).",
            requires_human_review=True,
        )

    high_cls = cls_res.confidence >= settings.CLASSIFICATION_CONF_THRESHOLD
    high_ocr = ocr_res.avg_confidence >= settings.OCR_CONF_THRESHOLD
    fields_ok = ocr_res.all_validations_passed

    if fused_score <= tau_l and high_cls and high_ocr and fields_ok:
        return RoutingDecision(
            decision="CLEARED",
            reason=(
                f"Low forgery risk (s={fused_score:.3f} <= {tau_l:.2f}), "
                f"high classification ({cls_res.confidence:.2f}) & OCR ({ocr_res.avg_confidence:.2f}) confidence, "
                "and all field validations passed."
            ),
            requires_human_review=False,
        )

    reasons = []
    if fused_score > tau_l:
        reasons.append(f"borderline forgery score s={fused_score:.3f} in ({tau_l:.2f}, {tau_h:.2f})")
    if not high_cls:
        reasons.append(f"low classification confidence ({cls_res.confidence:.2f})")
    if not high_ocr:
        reasons.append(f"low OCR confidence ({ocr_res.avg_confidence:.2f})")
    if not fields_ok:
        reasons.append("one or more field validation checks failed")

    return RoutingDecision(
        decision="MANUAL_REVIEW",
        reason="Routed to human review: " + "; ".join(reasons) + ".",
        requires_human_review=True,
    )


class VerificationPipeline:
    """Singleton pipeline coordinating Preprocessing -> ViT -> OCR/NLP -> Hybrid Forgery -> Routing."""

    def __init__(self) -> None:
        self.classifier = DocumentClassifierService()
        self.ocr_nlp = OCRNLPService()
        self.forgery_detector = HybridForgeryDetectorService()

    def reload_models(self) -> None:
        self.classifier.reload()
        self.forgery_detector.reload()

    def process_document(
        self,
        doc_id: str,
        file_bytes: bytes,
        filename: str,
        skip_ocr: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # 1. Preprocessing (Section III-A): keeps original upload intact for forensics
        bundle: PreprocessedBundle = preprocess_document(file_bytes, filename)

        # 2. Document Classification via ViT-B/16 (Section III-B)
        cls_res: ClassificationResult = self.classifier.predict(bundle.vit_input_rgb_224)

        # 3. OCR & NLP Information Extraction + Format Validation (Section III-C)
        if skip_ocr:
            ocr_res = OCRExtractionResult(
                engine_used="skipped",
                raw_text="",
                avg_confidence=0.9,
                fields=[],
                consistency_notes=[],
                validation_penalty_v=0.0,
                all_validations_passed=True,
            )
        else:
            ocr_res = self.ocr_nlp.extract_and_validate(bundle.enhanced_bgr, cls_res.predicted_class)

        # 4. Hybrid Forgery Detection on ORIGINAL upload (Section III-D)
        meta_report: MetadataReport = inspect_metadata(file_bytes, filename)
        forensic_maps: ForensicMaps = extract_forensic_maps(bundle.original_bgr)
        forgery_res: ForgeryAnalysisResult = self.forgery_detector.analyze(
            original_bgr=bundle.original_bgr,
            maps=forensic_maps,
            metadata_risk_m=meta_report.risk_score,
            field_penalty_v=ocr_res.validation_penalty_v,
        )

        # 5. Confidence-Based Routing (Section III-E)
        routing: RoutingDecision = decide_routing(forgery_res.fused_score_s, cls_res, ocr_res)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        # Persist visual outputs for dashboard inspection
        out_dir = settings.UPLOADS_DIR / doc_id
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "original.png"), bundle.original_bgr)
        cv2.imwrite(str(out_dir / "enhanced.png"), bundle.enhanced_bgr)
        cv2.imwrite(str(out_dir / "ela.png"), cv2.cvtColor(forensic_maps.ela_vis, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out_dir / "edge.png"), forensic_maps.edge_vis)
        cv2.imwrite(str(out_dir / "freq.png"), forensic_maps.freq_vis)
        if forgery_res.heatmap_rgb is not None:
            cv2.imwrite(str(out_dir / "heatmap.png"), cv2.cvtColor(forgery_res.heatmap_rgb, cv2.COLOR_RGB2BGR))
        if forgery_res.overlay_bgr is not None:
            cv2.imwrite(str(out_dir / "overlay.png"), forgery_res.overlay_bgr)

        return {
            "doc_id": doc_id,
            "filename": filename,
            "source_format": bundle.source_format,
            "processing_time_ms": elapsed_ms,
            "model_version": settings.MODEL_VERSION,
            "quality": asdict(bundle.quality),
            "classification": {
                "predicted_class": cls_res.predicted_class,
                "confidence": cls_res.confidence,
                "probabilities": cls_res.probabilities,
            },
            "extraction": {
                "engine_used": ocr_res.engine_used,
                "avg_confidence": ocr_res.avg_confidence,
                "raw_text": ocr_res.raw_text,
                "validation_penalty_v": ocr_res.validation_penalty_v,
                "all_validations_passed": ocr_res.all_validations_passed,
                "consistency_notes": ocr_res.consistency_notes,
                "fields": [asdict(f) for f in ocr_res.fields],
            },
            "forgery": {
                "cnn_score_pc": forgery_res.cnn_score_pc,
                "ela_stat_e": forgery_res.ela_stat_e,
                "metadata_risk_m": forgery_res.metadata_risk_m,
                "field_penalty_v": forgery_res.field_penalty_v,
                "fused_score_s": forgery_res.fused_score_s,
                "verdict": forgery_res.verdict,
                "boxes": [asdict(b) for b in forgery_res.boxes],
                "metadata_flags": meta_report.flags,
                "metadata_summary": meta_report.raw_summary,
            },
            "routing": asdict(routing),
        }


_pipeline_singleton: VerificationPipeline | None = None


def get_pipeline() -> VerificationPipeline:
    global _pipeline_singleton
    if _pipeline_singleton is None:
        _pipeline_singleton = VerificationPipeline()
    return _pipeline_singleton

"""Unified End-to-End Document Verification & Forgery Detection Pipeline (Sections III-A to III-E)."""
from __future__ import annotations

import time
import logging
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
from backend.ml.zero_shot_document_classifier import SiglipZeroShotDocumentClassifier

logger = logging.getLogger(__name__)

@dataclass
class RoutingDecision:
    decision: str          # CLEARED | MANUAL_REVIEW | FLAGGED_FORGERY
    reason: str
    requires_human_review: bool


def decide_routing(
    fused_score: float,
    cls_res: ClassificationResult,
    ocr_res: OCRExtractionResult,
    prototype_mode: bool = False,
) -> RoutingDecision:
    """Apply Section III-E confidence-based routing using (tau_l, tau_h) = (0.28, 0.78)."""
    if prototype_mode:
        return RoutingDecision(
            decision="MANUAL_REVIEW",
            reason=(
                "The classification and forgery models are unvalidated on real documents; "
                "no automated document or forgery verdict is available. Human review is required."
            ),
            requires_human_review=True,
        )

    tau_l = settings.TAU_LOW
    tau_h = settings.TAU_HIGH

    if fused_score >= tau_h and not prototype_mode:
        return RoutingDecision(
            decision="FLAGGED_FORGERY",
            reason=f"Fused forgery score s={fused_score:.3f} >= tau_h ({tau_h:.2f}).",
            requires_human_review=True,
        )
    high_cls = cls_res.confidence >= settings.CLASSIFICATION_CONF_THRESHOLD
    high_ocr = ocr_res.avg_confidence >= settings.OCR_CONF_THRESHOLD
    fields_ok = ocr_res.all_validations_passed

    if not prototype_mode and fused_score <= tau_l and high_cls and high_ocr and fields_ok:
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
    if prototype_mode:
        reasons.append("prototype models require human verification")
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
        self.zero_shot_classifier = SiglipZeroShotDocumentClassifier()
        self.ocr_nlp = OCRNLPService()
        self.forgery_detector = HybridForgeryDetectorService()
        self.prototype_mode = True
        self._update_prototype_mode()

    def _update_prototype_mode(self) -> None:
        provenances = (
            self.classifier.training_data_provenance,
            self.forgery_detector.training_data_provenance,
        )
        self.prototype_mode = any(
            not isinstance(provenance, str)
            or not provenance.strip()
            or provenance.casefold().startswith(("synthetic-only", "unreported"))
            for provenance in provenances
        )

    def reload_models(self) -> None:
        self.classifier.reload()
        self.forgery_detector.reload()
        self._update_prototype_mode()

    def process_document(
        self,
        doc_id: str,
        file_bytes: bytes,
        filename: str,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        classifier_available = self.classifier.is_trained
        forgery_detector_available = self.forgery_detector.is_trained
        models_validated = classifier_available and forgery_detector_available and not self.prototype_mode

        # 1. Preprocessing (Section III-A): keeps original upload intact for forensics
        bundle: PreprocessedBundle = preprocess_document(file_bytes, filename)

        # 2. Generate forensic maps even when validated model checkpoints are unavailable.
        meta_report: MetadataReport = inspect_metadata(file_bytes, filename)
        forensic_maps: ForensicMaps = extract_forensic_maps(bundle.original_bgr)

        out_dir = settings.UPLOADS_DIR / doc_id
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts = {
            "original.png": bundle.original_bgr,
            "enhanced.png": bundle.enhanced_bgr,
            "ela.png": cv2.cvtColor(forensic_maps.ela_vis, cv2.COLOR_RGB2BGR),
            "edge.png": forensic_maps.edge_vis,
            "freq.png": forensic_maps.freq_vis,
        }
        for artifact_name, image in artifacts.items():
            if not cv2.imwrite(str(out_dir / artifact_name), image):
                raise RuntimeError(f"Unable to write document artifact: {out_dir / artifact_name}")

        # 3. SigLIP 2 is a local, pretrained visual baseline for prototype class suggestions.
        zero_shot_error = None
        using_zero_shot = False
        if not models_validated:
            try:
                rgb_image = cv2.cvtColor(bundle.enhanced_bgr, cv2.COLOR_BGR2RGB)
                cls_res = self.zero_shot_classifier.predict(rgb_image)
                using_zero_shot = True
            except (ImportError, OSError) as exc:
                logger.warning("SigLIP 2 preview is unavailable: %s", exc)
                zero_shot_error = str(exc)
        if models_validated:
            cls_res = self.classifier.predict(bundle.vit_input_rgb_224)
        elif not using_zero_shot and classifier_available:
            cls_res = self.classifier.predict(bundle.vit_input_rgb_224)
        else:
            if not using_zero_shot:
                cls_res = ClassificationResult(predicted_class="", confidence=0.0, probabilities={})
        classification_available = classifier_available or using_zero_shot

        # 4. OCR remains available without a classifier; type cues stay unverified suggestions.
        ocr_class = cls_res.predicted_class if models_validated else "Unknown"
        ocr_res: OCRExtractionResult = self.ocr_nlp.extract_and_validate(bundle.enhanced_bgr, ocr_class)
        if zero_shot_error:
            fallback = (
                "The legacy classifier uses synthetic-only training data."
                if classifier_available
                else "No visual class suggestion is available."
            )
            ocr_res.consistency_notes.append(
                f"Pretrained SigLIP 2 preview unavailable: {zero_shot_error[:240]} {fallback}"
            )

        if forgery_detector_available:
            forgery_res: ForgeryAnalysisResult = self.forgery_detector.analyze(
                original_bgr=bundle.original_bgr,
                maps=forensic_maps,
                metadata_risk_m=meta_report.risk_score,
                field_penalty_v=ocr_res.validation_penalty_v,
            )
            for artifact_name, image in (
                ("heatmap.png", forgery_res.heatmap_rgb),
                ("overlay.png", forgery_res.overlay_bgr),
            ):
                if image is not None:
                    output_image = (
                        cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                        if artifact_name == "heatmap.png"
                        else image
                    )
                    if not cv2.imwrite(str(out_dir / artifact_name), output_image):
                        raise RuntimeError(f"Unable to write document artifact: {out_dir / artifact_name}")
            if not models_validated:
                forgery_res.verdict = "PROTOTYPE_SCORE"
        else:
            forgery_res = ForgeryAnalysisResult(
                cnn_score_pc=None,
                ela_stat_e=round(forensic_maps.ela_stat, 4),
                metadata_risk_m=meta_report.risk_score,
                field_penalty_v=ocr_res.validation_penalty_v,
                fused_score_s=None,
                verdict="UNAVAILABLE",
            )

        # 5. Confidence-Based Routing (Section III-E)
        routing: RoutingDecision = decide_routing(
            forgery_res.fused_score_s or 0.0,
            cls_res,
            ocr_res,
            prototype_mode=not models_validated,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "doc_id": doc_id,
            "filename": filename,
            "source_format": bundle.source_format,
            "processing_time_ms": elapsed_ms,
            "model_version": (
                settings.MODEL_VERSION
                if models_validated
                else "siglip2-zero-shot-preview"
                if using_zero_shot
                else "synthetic-classifier-preview"
                if classifier_available
                else "prototype-preview-unvalidated"
                if forgery_detector_available
                else "forensics-only-unvalidated"
            ),
            "quality": asdict(bundle.quality),
            "classification": {
                "predicted_class": cls_res.predicted_class if classification_available else None,
                "confidence": cls_res.confidence if classification_available else None,
                "probabilities": cls_res.probabilities if classification_available else {},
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

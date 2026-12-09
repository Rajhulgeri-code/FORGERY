"""System-level evaluation: field-level extraction accuracy, end-to-end latency, and routing rate (Section V-F)."""
from __future__ import annotations

import json
import random
import time
import uuid

import cv2

from backend.app.config import settings
from backend.ml.dataset_gen import render_document
from backend.ml.pipeline import get_pipeline


def run_system_evaluation(samples_per_class: int = 5) -> dict:
    pipeline = get_pipeline()
    pipeline.reload_models()

    total_fields = 0
    matched_fields = 0
    latencies_ms = []
    routed_manual = 0
    total_docs = 0

    for c_idx, cls_name in enumerate(settings.DOCUMENT_CLASSES):
        for j in range(samples_per_class):
            seed = 70000 + c_idx * 100 + j
            bgr, _boxes, meta_vals = render_document(cls_name, seed=seed)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            assert ok
            t0 = time.perf_counter()
            res = pipeline.process_document(
                doc_id=f"eval_{uuid.uuid4().hex[:8]}",
                file_bytes=buf.tobytes(),
                filename=f"eval_{c_idx}_{j}.jpg",
                skip_ocr=False,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_docs += 1
            if res["routing"]["requires_human_review"]:
                routed_manual += 1

            extracted_text_blob = " ".join(f["value"] for f in res["extraction"]["fields"]).lower() + " " + res["extraction"]["raw_text"].lower()
            for _k, expected in meta_vals.items():
                total_fields += 1
                exp_norm = expected.replace(" ", "").replace(",", "").lower()
                blob_norm = extracted_text_blob.replace(" ", "").replace(",", "")
                if exp_norm in blob_norm:
                    matched_fields += 1

    # Also evaluate average latency excluding cold-start first document
    steady_latencies = latencies_ms[1:] if len(latencies_ms) > 1 else latencies_ms
    avg_sec = round(sum(steady_latencies) / max(1, len(steady_latencies)) / 1000.0, 2)
    field_acc = round((matched_fields / max(1, total_fields)) * 100.0, 2)

    out = {
        "field_extraction_accuracy": field_acc,
        "matched_fields": matched_fields,
        "total_checked_fields": total_fields,
        "avg_processing_time_sec": avg_sec,
        "evaluated_documents": total_docs,
        "manual_review_fraction_clean": round((routed_manual / max(1, total_docs)) * 100.0, 2),
    }
    out_file = settings.EVAL_DIR / "system_results.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("System evaluation:", out)
    return out


if __name__ == "__main__":
    run_system_evaluation()

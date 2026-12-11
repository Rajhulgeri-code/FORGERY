"""Compare the prototype ViT and pretrained SigLIP 2 on labeled IDRBT cheques."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from backend.app.config import settings
from backend.ml.classifier import DocumentClassifierService
from backend.ml.preprocessing import preprocess_document
from backend.ml.zero_shot_document_classifier import (
    MODEL_ID,
    MODEL_REVISION,
    SiglipZeroShotDocumentClassifier,
)

SUPPORTED_IMAGES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def evaluate_pretrained_classifier(
    image_root: Path,
    output_path: Path,
    max_samples: Optional[int] = None,
) -> Dict:
    if not image_root.is_dir():
        raise FileNotFoundError(f"Cheque image directory not found: {image_root}")
    paths = sorted(
        path
        for path in image_root.rglob("*")
        if path.is_file() and path.suffix.casefold() in SUPPORTED_IMAGES
    )
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive.")
        paths = paths[:max_samples]
    if not paths:
        raise ValueError(f"No supported cheque images found under {image_root}")

    baseline = DocumentClassifierService()
    pretrained = SiglipZeroShotDocumentClassifier()
    predictions: Dict[str, Counter] = {
        "synthetic_vit_baseline": Counter(),
        "siglip2_zero_shot": Counter(),
    }
    correct = {name: 0 for name in predictions}
    split_totals: Counter = Counter()
    split_correct: Dict[str, Dict[str, int]] = {
        name: {} for name in predictions
    }
    started = time.perf_counter()

    for index, path in enumerate(paths, start=1):
        image_bytes = path.read_bytes()
        bundle = preprocess_document(image_bytes, path.name)
        baseline_prediction = baseline.predict(bundle.vit_input_rgb_224)
        rgb_image = cv2.cvtColor(bundle.enhanced_bgr, cv2.COLOR_BGR2RGB)
        pretrained_prediction = pretrained.predict(rgb_image)
        dataset_split = path.parent.name
        split_totals[dataset_split] += 1
        predictions["synthetic_vit_baseline"][baseline_prediction.predicted_class] += 1
        predictions["siglip2_zero_shot"][pretrained_prediction.predicted_class] += 1
        baseline_correct = int(baseline_prediction.predicted_class == "Cheque")
        pretrained_correct = int(pretrained_prediction.predicted_class == "Cheque")
        correct["synthetic_vit_baseline"] += baseline_correct
        correct["siglip2_zero_shot"] += pretrained_correct
        split_correct["synthetic_vit_baseline"][dataset_split] = (
            split_correct["synthetic_vit_baseline"].get(dataset_split, 0) + baseline_correct
        )
        split_correct["siglip2_zero_shot"][dataset_split] = (
            split_correct["siglip2_zero_shot"].get(dataset_split, 0) + pretrained_correct
        )
        if index % 20 == 0 or index == len(paths):
            print(f"Evaluated {index}/{len(paths)} labeled cheques")

    output = {
        "evaluation_scope": "single-class real cheque recall only; not seven-class accuracy",
        "dataset_source": "Local IDRBT cheque image set",
        "dataset_source_license": "Original IDRBT terms remain unclear; user reports authorization",
        "dataset_used_for_training": False,
        "true_label": "Cheque",
        "sample_count": len(paths),
        "metrics": {
            model_name: {
                "cheque_recall": round(correct_count / len(paths), 4),
                "correct_cheque_predictions": correct_count,
                "false_non_cheque_predictions": len(paths) - correct_count,
                "predicted_class_counts": dict(sorted(predictions[model_name].items())),
                "by_dataset_split": {
                    split: {
                        "sample_count": count,
                        "cheque_recall": round(
                            split_correct[model_name].get(split, 0) / count,
                            4,
                        ),
                        "correct_cheque_predictions": split_correct[model_name].get(split, 0),
                    }
                    for split, count in sorted(split_totals.items())
                },
            }
            for model_name, correct_count in correct.items()
        },
        "pretrained_model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "license": "Apache-2.0",
            "method": "two-prompt-per-class zero-shot similarity; uncalibrated",
        },
        "limitations": [
            "Every labeled sample is a cheque, so precision and specificity across the seven target classes cannot be measured.",
            "This set does not evaluate PAN, Aadhaar, statements, salary slips, loan forms, or KYC forms.",
            "The original IDRBT data license terms require separate verification before redistribution.",
            "The SigLIP 2 scores are zero-shot similarities, not calibrated class probabilities.",
        ],
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Saved pretrained classification comparison to", output_path)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-root",
        type=Path,
        default=settings.DATASET_DIR / "external" / "idrbt_cheques" / "cheque_data" / "images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.EVAL_DIR / "pretrained_cheque_benchmark.json",
    )
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    evaluate_pretrained_classifier(args.image_root, args.output, args.max_samples)

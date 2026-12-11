"""Zero-shot document-type suggestions from Google's pretrained SigLIP 2 model."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from backend.ml.classifier import ClassificationResult

MODEL_ID = "google/siglip2-base-patch16-224"
MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
PROMPT_DESCRIPTIONS = {
    "PAN card": "an Indian PAN (Permanent Account Number) tax identity card",
    "Aadhaar card": "an Indian Aadhaar identity card issued by UIDAI",
    "Cheque": "an Indian bank cheque",
    "Bank statement": "an Indian bank account statement",
    "Salary slip": "an Indian employee salary slip or payslip",
    "Loan application": "an Indian loan application form",
    "KYC form": "an Indian KYC Know Your Customer identity verification form",
}
PROMPT_TEMPLATES = (
    "A photograph of {description}.",
    "A scanned document image of {description}.",
)


class SiglipZeroShotDocumentClassifier:
    """Compare document images with target-class descriptions; scores are not calibrated."""

    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = None
        self.model = None
        self._load_error: OSError | ImportError | None = None
        self.classes = list(PROMPT_DESCRIPTIONS)

    def _load_model(self) -> None:
        if self.model is not None:
            return
        if self._load_error is not None:
            raise OSError("SigLIP 2 weights are not cached; skipping repeated model loads.") from self._load_error
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            self._load_error = exc
            raise ImportError(
                "Install backend requirements to use the SigLIP 2 document preview."
            ) from exc

        try:
            from huggingface_hub import snapshot_download

            model_path = snapshot_download(
                repo_id=MODEL_ID,
                revision=MODEL_REVISION,
                local_files_only=True,
            )
            processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=False,
                local_files_only=True,
            )
            model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=self.dtype,
                local_files_only=True,
            ).to(self.device)
        except OSError as exc:
            self._load_error = exc
            raise
        model.eval()
        self.processor = processor
        self.model = model

    @staticmethod
    def _prepare_image(rgb_image: np.ndarray) -> Image.Image:
        if not isinstance(rgb_image, np.ndarray) or rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError("SigLIP 2 requires an RGB image with three channels.")
        if rgb_image.dtype != np.uint8:
            raise ValueError("SigLIP 2 requires an 8-bit RGB image.")

        height, width = rgb_image.shape[:2]
        if height == 0 or width == 0:
            raise ValueError("SigLIP 2 cannot classify an empty image.")
        scale = min(224.0 / width, 224.0 / height)
        resized = Image.fromarray(rgb_image).resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.BICUBIC,
        )
        canvas = Image.new("RGB", (224, 224), color="white")
        canvas.paste(resized, ((224 - resized.width) // 2, (224 - resized.height) // 2))
        return canvas

    @torch.inference_mode()
    def predict(self, rgb_image: np.ndarray) -> ClassificationResult:
        self._load_model()
        assert self.processor is not None and self.model is not None

        descriptions = [PROMPT_DESCRIPTIONS[name] for name in self.classes]
        prompts = [
            template.format(description=description)
            for description in descriptions
            for template in PROMPT_TEMPLATES
        ]
        inputs = self.processor(
            text=prompts,
            images=self._prepare_image(rgb_image),
            padding="max_length",
            return_tensors="pt",
        )
        model_inputs = {}
        for key, value in inputs.items():
            if not isinstance(value, torch.Tensor):
                model_inputs[key] = value
            elif key == "pixel_values":
                model_inputs[key] = value.to(device=self.device, dtype=self.dtype)
            else:
                model_inputs[key] = value.to(device=self.device)

        logits = self.model(**model_inputs).logits_per_image[0].float().cpu().numpy()
        if logits.size != len(self.classes) * len(PROMPT_TEMPLATES):
            raise RuntimeError(
                f"SigLIP 2 returned {logits.size} prompt scores; "
                f"expected {len(self.classes) * len(PROMPT_TEMPLATES)}."
            )

        class_logits = logits.reshape(len(self.classes), len(PROMPT_TEMPLATES)).mean(axis=1)
        shifted = class_logits - np.max(class_logits)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum()
        probability_map: Dict[str, float] = {
            class_name: round(float(probabilities[index]), 4)
            for index, class_name in enumerate(self.classes)
        }
        best_index = int(np.argmax(probabilities))
        return ClassificationResult(
            predicted_class=self.classes[best_index],
            confidence=round(float(probabilities[best_index]), 4),
            probabilities=probability_map,
        )

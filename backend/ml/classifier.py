"""Document Classification Models: ViT-B/16 and ResNet-50 Baseline (Section III-B).

Categorizes banking documents into the 7 target classes:
PAN card, Aadhaar card, Cheque, Bank statement, Salary slip, Loan application, KYC form.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models

from backend.app.config import settings
from backend.ml.preprocessing import normalize_for_vit


@dataclass
class ClassificationResult:
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]


def build_vit_b16(num_classes: int = 7, pretrained: bool = True) -> nn.Module:
    """Build ImageNet-pretrained ViT-B/16 with 7-class banking document head."""
    weights = tv_models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    model = tv_models.vit_b_16(weights=weights)
    in_features = model.heads.head.in_features
    model.heads.head = nn.Sequential(
        nn.Dropout(p=0.15),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_resnet50_baseline(num_classes: int = 7, pretrained: bool = True) -> nn.Module:
    """Build ResNet-50 CNN baseline for comparison against ViT-B/16 (Section III-B)."""
    weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = tv_models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


class DocumentClassifierService:
    """Loads fine-tuned ViT-B/16 weights and performs document classification inference."""

    def __init__(self, checkpoint_path: Path | None = None, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.classes = list(settings.DOCUMENT_CLASSES)
        self.checkpoint_path = checkpoint_path or (settings.MODELS_DIR / "vit_classifier.pt")
        self.model: nn.Module | None = None
        self.is_trained = False
        self._load_model()

    def _load_model(self) -> None:
        if self.checkpoint_path.exists():
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            self.classes = ckpt.get("classes", self.classes)
            model = build_vit_b16(num_classes=len(self.classes), pretrained=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.device)
            model.eval()
            self.model = model
            self.is_trained = True
        else:
            # Fallback un-finetuned ImageNet backbone only if checkpoint hasn't been trained yet
            model = build_vit_b16(num_classes=len(self.classes), pretrained=False)
            model.to(self.device)
            model.eval()
            self.model = model
            self.is_trained = False

    def reload(self) -> None:
        self._load_model()

    @torch.inference_mode()
    def predict(self, vit_input_rgb_224: np.ndarray) -> ClassificationResult:
        if self.model is None:
            self._load_model()
        assert self.model is not None

        chw = normalize_for_vit(vit_input_rgb_224)
        tensor = torch.from_numpy(chw).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        best_idx = int(np.argmax(probs))
        prob_map = {cls: round(float(probs[i]), 4) for i, cls in enumerate(self.classes)}
        return ClassificationResult(
            predicted_class=self.classes[best_idx],
            confidence=round(float(probs[best_idx]), 4),
            probabilities=prob_map,
        )

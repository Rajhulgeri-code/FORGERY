"""Multi-Branch Hybrid Forgery Detector & Explainable Grad-CAM + ELA Localization (Section III-D 5-6).

Architecture:
- Four lightweight CNN branches: RGB, ELA, Sobel Edge-Attention, Block-DCT Frequency
- Spatial feature fusion conv block (supports Grad-CAM across all active branches)
- Classification head outputting CNN forgery probability p_c
- Logistic score fusion (Eq. 4): s = sigmoid(w1*p_c + w2*e + w3*m + w4*v + b)
- Explainable localization: Grad-CAM fused with thresholded ELA -> connected-component bounding boxes
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.app.config import settings
from backend.ml.forensics import ForensicMaps


class _SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


class _LightweightBranch(nn.Module):
    """Lightweight forensic CNN encoder outputting (B, out_ch, 14, 14) spatial features."""

    def __init__(self, in_channels: int, out_channels: int = 64, use_spatial_attention: bool = False):
        super().__init__()
        self.use_spatial_attention = use_spatial_attention
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1, bias=False),   # 112x112
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1, bias=False),            # 56x56
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            _SEBlock(32),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),            # 28x28
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, out_channels, kernel_size=3, stride=2, padding=1, bias=False),  # 14x14
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        if use_spatial_attention:
            self.spatial_gate = nn.Sequential(
                nn.Conv2d(out_channels, 1, kernel_size=3, padding=1),
                nn.Sigmoid(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        if self.use_spatial_attention:
            feat = feat * (0.5 + self.spatial_gate(feat))
        return feat


class MultiBranchForgeryCNN(nn.Module):
    """Four-branch CNN operating on RGB, ELA, Sobel Edge, and Block-DCT Frequency maps."""

    def __init__(self, active_branches: Tuple[str, ...] = ("rgb", "ela", "edge", "freq"), branch_dim: int = 64):
        super().__init__()
        self.active_branches = tuple(active_branches)
        self.branches = nn.ModuleDict()
        if "rgb" in self.active_branches:
            self.branches["rgb"] = _LightweightBranch(3, branch_dim)
        if "ela" in self.active_branches:
            self.branches["ela"] = _LightweightBranch(3, branch_dim)
        if "edge" in self.active_branches:
            self.branches["edge"] = _LightweightBranch(1, branch_dim, use_spatial_attention=True)
        if "freq" in self.active_branches:
            self.branches["freq"] = _LightweightBranch(1, branch_dim)

        fused_in = branch_dim * len(self.active_branches)
        # Spatial fusion conv layer (target layer for Grad-CAM localization)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(fused_in, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            _SEBlock(128),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(64, 1),
        )

    def forward_features(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        feats = [self.branches[name](inputs[name]) for name in self.active_branches]
        concat = torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]
        return self.fusion_conv(concat)

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        fused = self.forward_features(inputs)
        avg_pool = F.adaptive_avg_pool2d(fused, 1).flatten(1)
        max_pool = F.adaptive_max_pool2d(fused, 1).flatten(1)
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return self.classifier(pooled).squeeze(1)


@dataclass
class LocalizationBox:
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


@dataclass
class ForgeryAnalysisResult:
    cnn_score_pc: float | None
    ela_stat_e: float
    metadata_risk_m: float
    field_penalty_v: float
    fused_score_s: float | None
    verdict: str
    boxes: List[LocalizationBox] = field(default_factory=list)
    heatmap_rgb: np.ndarray | None = None
    overlay_bgr: np.ndarray | None = None


def prepare_cnn_tensors(maps: ForensicMaps, device: torch.device) -> Dict[str, torch.Tensor]:
    """Convert ForensicMaps (HWC) to batched BCHW PyTorch tensors."""
    rgb = torch.from_numpy(np.transpose(maps.rgb_224, (2, 0, 1))).unsqueeze(0).to(device)
    ela = torch.from_numpy(np.transpose(maps.ela_224, (2, 0, 1))).unsqueeze(0).to(device)
    edge = torch.from_numpy(np.transpose(maps.edge_224, (2, 0, 1))).unsqueeze(0).to(device)
    freq = torch.from_numpy(np.transpose(maps.freq_224, (2, 0, 1))).unsqueeze(0).to(device)
    return {"rgb": rgb, "ela": ela, "edge": edge, "freq": freq}


def compute_gradcam_and_boxes(
    model: MultiBranchForgeryCNN,
    tensors: Dict[str, torch.Tensor],
    original_bgr: np.ndarray,
    ela_full_map: np.ndarray,
    fused_score: float,
    box_threshold: float = 0.42,
) -> tuple[float, np.ndarray, np.ndarray, List[LocalizationBox]]:
    """Compute CNN score p_c, Grad-CAM + ELA fused heatmap, and localization boxes (Section III-D 6)."""
    model.eval()
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def fwd_hook(_mod, _inp, out):
        activations.append(out)

    def bwd_hook(_mod, _grad_in, grad_out):
        gradients.append(grad_out[0])

    # Hook the final convolution, not the trailing in-place SiLU activation.
    # Hooking the activation can create an autograd view/in-place conflict on recent PyTorch builds.
    target_layer = model.fusion_conv[4]
    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        logit = model(tensors)
        prob_pc = float(torch.sigmoid(logit).item())
        logit.backward()

        act = activations[0].detach()[0]       # (C, 14, 14)
        grad = gradients[0].detach()[0]        # (C, 14, 14)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        if cam.max() > 1e-6:
            cam = cam / (cam.max() + 1e-6)
    finally:
        h_fwd.remove()
        h_bwd.remove()

    H, W = original_bgr.shape[:2]
    cam_full = cv2.resize(cam.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    cam_full = np.clip(cam_full, 0.0, 1.0)

    # Combine Grad-CAM heatmap with ELA map (Section III-D 6)
    ela_resized = cv2.resize(ela_full_map.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    ela_thresh = np.clip((ela_resized - 0.18) / 0.82, 0.0, 1.0)
    combined_map = np.clip(0.58 * cam_full + 0.42 * ela_thresh, 0.0, 1.0)
    combined_map = cv2.GaussianBlur(combined_map, (0, 0), sigmaX=max(3.0, min(H, W) * 0.012))
    if combined_map.max() > 1e-6:
        combined_map = combined_map / (combined_map.max() + 1e-6)

    # Heatmap visualization (RGB)
    heatmap_bgr = cv2.applyColorMap((combined_map * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay_bgr = cv2.addWeighted(original_bgr, 0.68, heatmap_bgr, 0.32, 0)

    boxes: List[LocalizationBox] = []
    # Only emit suspicious region boxes when document shows meaningful anomaly signal
    effective_risk = max(prob_pc, fused_score)
    if effective_risk >= 0.25 or float(np.percentile(ela_thresh, 98)) > 0.48:
        binary = (combined_map >= box_threshold).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, W // 80), max(5, H // 80)))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

        min_area = max(140, int(0.0012 * H * W))
        max_area = int(0.65 * H * W)
        for idx in range(1, num_labels):
            x, y, bw, bh, area = stats[idx]
            if area < min_area or area > max_area:
                continue
            region_score = float(np.mean(combined_map[y : y + bh, x : x + bw]))
            ela_region = float(np.mean(ela_resized[y : y + bh, x : x + bw]))
            cam_region = float(np.mean(cam_full[y : y + bh, x : x + bw]))
            if ela_region > cam_region * 1.1:
                reason = "High ELA compression discontinuity"
            elif cam_region > 0.55:
                reason = "CNN multi-branch spatial/frequency anomaly"
            else:
                reason = "Combined Grad-CAM + ELA anomaly"

            boxes.append(
                LocalizationBox(
                    x=int(x),
                    y=int(y),
                    w=int(bw),
                    h=int(bh),
                    x_norm=round(x / float(W), 4),
                    y_norm=round(y / float(H), 4),
                    w_norm=round(bw / float(W), 4),
                    h_norm=round(bh / float(H), 4),
                    confidence=round(min(0.99, region_score), 3),
                    reason=reason,
                )
            )

        boxes.sort(key=lambda b: b.confidence, reverse=True)
        boxes = boxes[:8]

        for b in boxes:
            cv2.rectangle(overlay_bgr, (b.x, b.y), (b.x + b.w, b.y + b.h), (24, 34, 235), 2)
            label = f"Tamper {int(b.confidence * 100)}%"
            cv2.putText(
                overlay_bgr,
                label,
                (b.x, max(18, b.y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (24, 34, 235),
                2,
                cv2.LINE_AA,
            )

    return prob_pc, heatmap_rgb, overlay_bgr, boxes


class HybridForgeryDetectorService:
    """Loads the trained 4-branch CNN and logistic fusion weights for inference."""

    def __init__(self, checkpoint_path: Path | None = None, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = checkpoint_path or (settings.MODELS_DIR / "hybrid_forgery.pt")
        self.model: MultiBranchForgeryCNN | None = None
        # Default logistic fusion weights (overwritten by learned validation weights from checkpoint)
        self.fusion_weights: Dict[str, float] = {
            "w1": 4.2,
            "w2": 1.6,
            "w3": 1.4,
            "w4": 1.1,
            "b": -2.8,
        }
        self.training_data_provenance = "unreported"
        self.is_prototype = True
        self.is_trained = False
        self._load_model()

    def _load_model(self) -> None:
        if not self.checkpoint_path.is_file():
            self.model = None
            self.training_data_provenance = "unreported"
            self.is_prototype = True
            self.is_trained = False
            return

        model = MultiBranchForgeryCNN(active_branches=("rgb", "ela", "edge", "freq"))
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.training_data_provenance = ckpt.get("training_data_provenance", "unreported")
        self.is_prototype = (
            not isinstance(self.training_data_provenance, str)
            or not self.training_data_provenance.strip()
            or self.training_data_provenance.casefold().startswith(("synthetic-only", "unreported"))
        )
        model.load_state_dict(ckpt["model_state_dict"])
        if "fusion_weights" in ckpt:
            self.fusion_weights = ckpt["fusion_weights"]
        self.is_trained = True
        model.to(self.device)
        model.eval()
        self.model = model

    def reload(self) -> None:
        self._load_model()

    def fuse_score(self, p_c: float, e: float, m: float, v: float) -> float:
        """Logistic fusion Eq. (4): s = sigma(w1*p_c + w2*e + w3*m + w4*v + b)."""
        fw = self.fusion_weights
        z = fw["w1"] * p_c + fw["w2"] * e + fw["w3"] * m + fw["w4"] * v + fw["b"]
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))))

    def analyze(
        self,
        original_bgr: np.ndarray,
        maps: ForensicMaps,
        metadata_risk_m: float,
        field_penalty_v: float,
    ) -> ForgeryAnalysisResult:
        if self.model is None:
            raise RuntimeError("The hybrid forgery detector has no trained checkpoint.")

        tensors = prepare_cnn_tensors(maps, self.device)
        with torch.no_grad():
            p_c_est = float(torch.sigmoid(self.model(tensors)).item())

        prelim_s = self.fuse_score(p_c_est, maps.ela_stat, metadata_risk_m, field_penalty_v)
        p_c, heatmap_rgb, overlay_bgr, boxes = compute_gradcam_and_boxes(
            self.model,
            tensors,
            original_bgr,
            maps.ela_full_map,
            fused_score=prelim_s,
        )
        final_s = self.fuse_score(p_c, maps.ela_stat, metadata_risk_m, field_penalty_v)

        if self.is_prototype:
            verdict = "PROTOTYPE_SCORE"
        elif final_s >= settings.TAU_HIGH:
            verdict = "FORGED"
        elif final_s <= settings.TAU_LOW:
            verdict = "GENUINE"
        else:
            verdict = "SUSPICIOUS"

        return ForgeryAnalysisResult(
            cnn_score_pc=round(p_c, 4),
            ela_stat_e=round(maps.ela_stat, 4),
            metadata_risk_m=round(metadata_risk_m, 4),
            field_penalty_v=round(field_penalty_v, 4),
            fused_score_s=round(final_s, 4),
            verdict=verdict,
            boxes=boxes,
            heatmap_rgb=heatmap_rgb,
            overlay_bgr=overlay_bgr,
        )

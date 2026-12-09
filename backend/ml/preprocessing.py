"""OpenCV image preprocessing and quality assessment (Section III-A).

Crucial architectural guarantee from Section III-A:
- The forgery detection branch operates on the ORIGINAL upload (before denoising
  and resampling) so forensic compression/edge/frequency traces are preserved.
- The classification and OCR branches operate on the ENHANCED copy (deskewed,
  contrast-adjusted, denoised, cropped, and resized/normalized).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class QualityMetrics:
    width: int
    height: int
    blur_score: float
    brightness: float
    glare_ratio: float
    skew_angle_deg: float
    quality_ok: bool
    warnings: list[str]


@dataclass
class PreprocessedBundle:
    original_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    vit_input_rgb_224: np.ndarray
    quality: QualityMetrics
    source_format: str


def load_image_from_bytes(file_bytes: bytes, filename: str = "") -> Tuple[np.ndarray, str]:
    """Decode uploaded image or first page of a PDF into BGR uint8 array."""
    lower = filename.lower()
    if lower.endswith(".pdf") or file_bytes[:4] == b"%PDF":
        import fitz  # PyMuPDF

        doc = fitz.open(stream=file_bytes, filetype="pdf")
        if len(doc) == 0:
            raise ValueError("Uploaded PDF has no pages.")
        page = doc[0]
        pix = page.get_pixmap(dpi=200, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        doc.close()
        return bgr, "pdf"

    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        fmt = "jpeg" if (lower.endswith(".jpg") or lower.endswith(".jpeg") or file_bytes[:2] == b"\xff\xd8") else "image"
        return bgr, fmt

    # Fallback via Pillow for uncommon formats (webp/tiff/bmp)
    import io

    pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return bgr, "image"


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate document skew angle in degrees using minAreaRect on edges."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=100, minLineLength=80, maxLineGap=15)
    if lines is None or len(lines) == 0:
        return 0.0

    angles = []
    for line in np.asarray(lines).reshape(-1, 4)[:120]:
        x1, y1, x2, y2 = (int(v) for v in line)
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 10 and abs(dy) < 10:
            continue
        angle = np.degrees(np.arctan2(dy, dx))
        # Normalize near horizontal (-45..45)
        if angle < -45:
            angle += 90
        elif angle > 45:
            angle -= 90
        if abs(angle) <= 20.0:
            angles.append(angle)

    if not angles:
        return 0.0
    median_angle = float(np.median(angles))
    return median_angle if abs(median_angle) >= 0.4 else 0.0


def deskew_image(bgr: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image to correct detected skew angle."""
    if abs(angle) < 0.4:
        return bgr
    h, w = bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def crop_document_region(bgr: np.ndarray) -> np.ndarray:
    """Crop outer uniform dark/table border if a clear document contour exists."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return bgr

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    img_area = float(h * w)
    # Only crop when the contour looks like a framed document (between 35% and 95% of frame)
    if 0.35 * img_area <= area <= 0.95 * img_area:
        x, y, cw, ch = cv2.boundingRect(largest)
        pad = 6
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + cw + pad)
        y2 = min(h, y + ch + pad)
        if cw > 100 and ch > 80:
            return bgr[y1:y2, x1:x2]
    return bgr


def enhance_contrast_and_denoise(bgr: np.ndarray) -> np.ndarray:
    """Apply bilateral edge-preserving denoising + CLAHE contrast enhancement."""
    denoised = cv2.bilateralFilter(bgr, d=5, sigmaColor=40, sigmaSpace=40)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge([l_enhanced, a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def assess_quality(bgr: np.ndarray, skew_angle: float) -> QualityMetrics:
    """Compute blur, brightness, glare, and resolution checks."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    glare_ratio = float(np.mean(gray > 248))

    warnings: list[str] = []
    if min(h, w) < 200:
        warnings.append("Low resolution image; OCR accuracy may degrade.")
    if blur_score < 35.0:
        warnings.append(f"High blur detected (Laplacian variance={blur_score:.1f}).")
    if brightness < 55.0:
        warnings.append("Underexposed / dark capture.")
    elif brightness > 235.0:
        warnings.append("Overexposed capture.")
    if glare_ratio > 0.35:
        warnings.append("High specular glare detected.")

    quality_ok = len(warnings) == 0
    return QualityMetrics(
        width=w,
        height=h,
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        glare_ratio=round(glare_ratio, 4),
        skew_angle_deg=round(skew_angle, 2),
        quality_ok=quality_ok,
        warnings=warnings,
    )


def preprocess_document(file_bytes: bytes, filename: str = "") -> PreprocessedBundle:
    """Run Section III-A preprocessing while preserving raw upload for forensics."""
    original_bgr, source_format = load_image_from_bytes(file_bytes, filename)
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    skew_angle = estimate_skew_angle(gray)
    quality = assess_quality(original_bgr, skew_angle)

    # Enhanced branch for classification and OCR
    cropped = crop_document_region(original_bgr)
    deskewed = deskew_image(cropped, skew_angle)
    enhanced_bgr = enhance_contrast_and_denoise(deskewed)

    rgb_224 = cv2.cvtColor(cv2.resize(enhanced_bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return PreprocessedBundle(
        original_bgr=original_bgr,
        enhanced_bgr=enhanced_bgr,
        vit_input_rgb_224=rgb_224,
        quality=quality,
        source_format=source_format,
    )


def normalize_for_vit(rgb_224: np.ndarray) -> np.ndarray:
    """Convert HWC uint8 RGB [0,255] to CHW float32 normalized tensor array."""
    x = rgb_224.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(x, (2, 0, 1))

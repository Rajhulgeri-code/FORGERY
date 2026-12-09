"""Forensic signal extraction modules (Section III-D 1-4).

Implements:
1. Error Level Analysis (ELA) at Q=90: E(x, y) = |I(x, y) - I_Q(x, y)|
2. Metadata Inspection (EXIF, PNG chunks, XMP, PDF Producer/Creator & incremental saves)
3. Sobel Edge-Attention Map: G(x, y) = sqrt(Gx^2 + Gy^2)
4. Block-wise 8x8 DCT Log-Magnitude Map: F(u, v) = log(1 + |DCT(I_gray)(u, v)|)
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image


EDITING_SIGNATURES = (
    "photoshop",
    "adobe",
    "gimp",
    "canva",
    "illustrator",
    "lightroom",
    "snapseed",
    "picsart",
    "pixlr",
    "paint.net",
    "affinity",
    "corel",
    "figma",
    "ilovepdf",
    "smallpdf",
    "sejda",
    "pdfelement",
    "foxit",
    "nitro",
    "fotor",
    "midjourney",
    "dall-e",
    "stable diffusion",
    "ideogram",
    "gemini",
    "imagen",
    "pillow",
    "pil",
)

# Precompute 8x8 orthonormal DCT-II transform matrix for ultra-fast vectorized block DCT
def _build_dct_matrix(n: int = 8) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    c[0, :] *= np.sqrt(1.0 / n)
    c[1:, :] *= np.sqrt(2.0 / n)
    return c.astype(np.float32)


_DCT8 = _build_dct_matrix(8)


@dataclass
class MetadataReport:
    risk_score: float
    flags: list[dict[str, str]] = field(default_factory=list)
    raw_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForensicMaps:
    rgb_224: np.ndarray        # (224, 224, 3) float32 [0, 1]
    ela_224: np.ndarray        # (224, 224, 3) float32 [0, 1]
    edge_224: np.ndarray       # (224, 224, 1) float32 [0, 1]
    freq_224: np.ndarray       # (224, 224, 1) float32 [0, 1]
    ela_full_map: np.ndarray   # (H, W) float32 [0, 1] for localization
    ela_stat: float            # scalar e in [0, 1]
    edge_vis: np.ndarray       # (H, W) uint8 for UI preview
    freq_vis: np.ndarray       # (H, W) uint8 for UI preview
    ela_vis: np.ndarray        # (H, W, 3) uint8 heatmap/error map for UI preview


def compute_ela(original_bgr: np.ndarray, quality: int = 90) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Error Level Analysis E(x, y) = |I(x, y) - I_Q(x, y)| at Q=90 (Eq. 1)."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    ok, buf = cv2.imencode(".jpg", original_bgr, encode_param)
    if not ok:
        raise RuntimeError("Failed to JPEG-recompress image for ELA.")
    recompressed = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    diff = np.abs(original_bgr.astype(np.float32) - recompressed.astype(np.float32))
    # Spatial block-level anomaly statistic e in [0, 1]
    gray_diff = np.mean(diff, axis=2)  # (H, W) in [0, 255]

    # Divide into 16x16 blocks to detect localized inconsistent compression error
    h, w = gray_diff.shape
    bh, bw = max(8, h // 16), max(8, w // 16)
    blocks = []
    for y in range(0, h - bh + 1, bh):
        for x in range(0, w - bw + 1, bw):
            blocks.append(float(np.mean(gray_diff[y : y + bh, x : x + bw])))
    if blocks:
        arr = np.array(blocks, dtype=np.float32)
        med = float(np.median(arr)) + 0.25
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        # High contrast between localized edited patches (p95/p99) and background median
        ratio_score = np.clip((p95 / med - 1.35) / 2.8, 0.0, 1.0)
        peak_score = np.clip((p99 - med) / 14.0, 0.0, 1.0)
        ela_stat = float(np.clip(0.55 * ratio_score + 0.45 * peak_score, 0.0, 1.0))
    else:
        ela_stat = float(np.clip(np.mean(gray_diff) / 25.0, 0.0, 1.0))

    # Amplified normalized ELA map for CNN branch and localization
    scale = max(12.0, float(np.percentile(diff, 99.5)) + 1e-3)
    ela_norm_bgr = np.clip(diff / scale, 0.0, 1.0)
    ela_norm_rgb = cv2.cvtColor((ela_norm_bgr * 255.0).astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    ela_gray_norm = np.clip(gray_diff / max(10.0, float(np.percentile(gray_diff, 99.5)) + 1e-3), 0.0, 1.0)
    return ela_norm_rgb, ela_gray_norm, ela_stat


def compute_sobel_edge(original_bgr: np.ndarray) -> np.ndarray:
    """Compute Sobel edge-magnitude map G(x, y) = sqrt(Gx^2 + Gy^2) (Eq. 2)."""
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    max_val = float(np.percentile(mag, 99.5)) + 1e-6
    return np.clip(mag / max_val, 0.0, 1.0).astype(np.float32)


def compute_block_dct_map(original_bgr: np.ndarray) -> np.ndarray:
    """Compute log-magnitude of 8x8 block-wise DCT: F(u,v) = log(1 + |DCT(I_gray)(u,v)|) (Eq. 3)."""
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        gray_pad = np.pad(gray, ((0, pad_h), (0, pad_w)), mode="edge")
    else:
        gray_pad = gray

    H, W = gray_pad.shape
    blocks = gray_pad.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3)  # (bh, bw, 8, 8)
    # Separable 2D DCT: D @ block @ D.T
    dct_blocks = np.matmul(_DCT8, np.matmul(blocks, _DCT8.T))
    # Suppress DC component slightly so high-frequency double-compression/resampling rings stand out
    dct_blocks[:, :, 0, 0] *= 0.15
    log_mag = np.log1p(np.abs(dct_blocks))
    freq_full = log_mag.transpose(0, 2, 1, 3).reshape(H, W)[:h, :w]
    denom = float(np.percentile(freq_full, 99.5)) + 1e-6
    return np.clip(freq_full / denom, 0.0, 1.0).astype(np.float32)


def _parse_exif_datetime(val: str) -> datetime | None:
    if not isinstance(val, str):
        return None
    val = val.strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(val[:19], fmt)
        except ValueError:
            continue
    return None


def _parse_pdf_date(val: str) -> datetime | None:
    if not isinstance(val, str):
        return None
    m = re.search(r"D:(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", val)
    if not m:
        return None
    try:
        return datetime(*map(int, m.groups()))
    except ValueError:
        return None


def inspect_metadata(file_bytes: bytes, filename: str = "") -> MetadataReport:
    """Inspect EXIF, PNG chunks, XMP, and PDF metadata for tampering traces (Section III-D 2)."""
    flags: list[dict[str, str]] = []
    raw_summary: dict[str, Any] = {}
    score = 0.0
    lower = filename.lower()

    is_pdf = lower.endswith(".pdf") or file_bytes[:4] == b"%PDF"

    # 1. Check embedded XMP packet across all formats
    xmp_match = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", file_bytes, flags=re.DOTALL | re.IGNORECASE)
    if xmp_match:
        xmp_text = xmp_match.group(0).decode("utf-8", errors="ignore")
        raw_summary["has_xmp"] = True
        xmp_lower = xmp_text.lower()
        matched_tools = [sig for sig in EDITING_SIGNATURES if sig in xmp_lower]
        if matched_tools:
            score += 0.45
            flags.append({
                "rule": "editing_software_xmp",
                "severity": "high",
                "detail": f"Editing software trace in XMP metadata: {', '.join(matched_tools[:3])}",
            })

    if is_pdf:
        # PDF Producer / Creator / Timestamps / Incremental saves
        eof_count = len(re.findall(rb"%%EOF", file_bytes))
        raw_summary["pdf_eof_count"] = eof_count
        if eof_count > 1:
            score += 0.30
            flags.append({
                "rule": "incremental_pdf_saves",
                "severity": "medium",
                "detail": f"PDF contains {eof_count} %%EOF markers indicating incremental edits/saves.",
            })
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(file_bytes))
            meta = reader.metadata or {}
            producer = str(meta.get("/Producer", ""))
            creator = str(meta.get("/Creator", ""))
            cdate = str(meta.get("/CreationDate", ""))
            mdate = str(meta.get("/ModDate", ""))
            raw_summary.update({
                "pdf_producer": producer,
                "pdf_creator": creator,
                "pdf_creation_date": cdate,
                "pdf_mod_date": mdate,
            })
            combined = f"{producer} {creator}".lower()
            matched = [sig for sig in EDITING_SIGNATURES if sig in combined]
            if matched:
                score += 0.40
                flags.append({
                    "rule": "editing_software_pdf",
                    "severity": "high",
                    "detail": f"PDF Producer/Creator mentions editing tool: {producer or creator}",
                })
            dt_c = _parse_pdf_date(cdate)
            dt_m = _parse_pdf_date(mdate)
            if dt_c and dt_m and abs((dt_m - dt_c).total_seconds()) > 120:
                score += 0.25
                flags.append({
                    "rule": "timestamp_mismatch",
                    "severity": "medium",
                    "detail": f"PDF CreationDate ({cdate}) differs from ModDate ({mdate}).",
                })
        except Exception:
            pass
    else:
        # Image EXIF & PNG text chunks
        try:
            with Image.open(io.BytesIO(file_bytes)) as img:
                raw_summary["format"] = img.format
                raw_summary["mode"] = img.mode
                raw_summary["size"] = f"{img.width}x{img.height}"
                info = dict(img.info)
                exif_dict: dict[str, Any] = {}
                exif = img.getexif()
                if exif:
                    for tag_id, val in exif.items():
                        tag = ExifTags.TAGS.get(tag_id, str(tag_id))
                        exif_dict[tag] = str(val)

                # Software signature in EXIF or PNG info
                software_fields = " ".join(
                    str(v)
                    for k, v in {**info, **exif_dict}.items()
                    if any(w in k.lower() for w in ("software", "creator", "comment", "producer", "description", "history"))
                ).lower()
                if software_fields:
                    raw_summary["software_tag"] = software_fields[:180]
                    matched = [sig for sig in EDITING_SIGNATURES if sig in software_fields]
                    if matched:
                        score += 0.48
                        flags.append({
                            "rule": "editing_software_exif",
                            "severity": "high",
                            "detail": f"Editing software signature detected: {', '.join(matched[:3])}",
                        })

                # Timestamp mismatch check
                dt_orig = _parse_exif_datetime(exif_dict.get("DateTimeOriginal", ""))
                dt_mod = _parse_exif_datetime(exif_dict.get("DateTime", exif_dict.get("DateTimeDigitized", "")))
                if dt_orig and dt_mod and abs((dt_mod - dt_orig).total_seconds()) > 120:
                    score += 0.28
                    flags.append({
                        "rule": "timestamp_mismatch",
                        "severity": "medium",
                        "detail": f"EXIF DateTimeOriginal ({dt_orig}) mismatches ModifyDate ({dt_mod}).",
                    })

                # Missing capture-device info when JPEG looks like camera/photo scan or has partial EXIF
                has_make_model = bool(exif_dict.get("Make") or exif_dict.get("Model"))
                raw_summary["camera_make"] = exif_dict.get("Make", "")
                raw_summary["camera_model"] = exif_dict.get("Model", "")
                is_large_jpeg = (img.format == "JPEG" and max(img.width, img.height) >= 640)
                if is_large_jpeg and not has_make_model and (len(exif_dict) > 0 or "photoshop" in software_fields):
                    score += 0.22
                    flags.append({
                        "rule": "missing_capture_device",
                        "severity": "low",
                        "detail": "EXIF present on high-resolution JPEG without camera Make/Model tags.",
                    })
                elif img.format == "JPEG" and len(exif_dict) == 0 and max(img.width, img.height) >= 640:
                    score += 0.14
                    flags.append({
                        "rule": "stripped_exif",
                        "severity": "low",
                        "detail": "JPEG metadata appears stripped (no EXIF tags present).",
                    })
        except Exception:
            pass

    return MetadataReport(
        risk_score=float(np.clip(score, 0.0, 1.0)),
        flags=flags,
        raw_summary=raw_summary,
    )


def extract_forensic_maps(original_bgr: np.ndarray) -> ForensicMaps:
    """Compute all 4 CNN branch inputs (RGB, ELA, Edge, DCT) from the original upload."""
    ela_rgb, ela_gray, ela_stat = compute_ela(original_bgr, quality=90)
    edge_gray = compute_sobel_edge(original_bgr)
    freq_gray = compute_block_dct_map(original_bgr)

    rgb_orig = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    rgb_224 = cv2.resize(rgb_orig, (224, 224), interpolation=cv2.INTER_AREA)
    ela_224 = cv2.resize(ela_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    edge_224 = cv2.resize(edge_gray, (224, 224), interpolation=cv2.INTER_AREA)[..., None]
    freq_224 = cv2.resize(freq_gray, (224, 224), interpolation=cv2.INTER_AREA)[..., None]

    # Visual previews (uint8)
    ela_vis_bgr = cv2.applyColorMap((ela_gray * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    ela_vis_rgb = cv2.cvtColor(ela_vis_bgr, cv2.COLOR_BGR2RGB)
    edge_vis = (edge_gray * 255.0).astype(np.uint8)
    freq_vis = (freq_gray * 255.0).astype(np.uint8)

    return ForensicMaps(
        rgb_224=rgb_224.astype(np.float32),
        ela_224=ela_224.astype(np.float32),
        edge_224=edge_224.astype(np.float32),
        freq_224=freq_224.astype(np.float32),
        ela_full_map=ela_gray,
        ela_stat=ela_stat,
        edge_vis=edge_vis,
        freq_vis=freq_vis,
        ela_vis=ela_vis_rgb,
    )

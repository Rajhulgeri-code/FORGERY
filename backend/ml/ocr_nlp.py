"""OCR (EasyOCR primary + Tesseract fallback) & NLP Field Extraction/Validation (Section III-C).

Extracts document-specific fields using EasyOCR, Tesseract fallback, spaCy/NLTK NER/tokenization,
and banking format/consistency validators (PAN, Aadhaar + Verhoeff, IFSC, Account No, Dates, Amounts).
"""
from __future__ import annotations

import os
import re
import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.app.config import settings
from backend.ml.local_document_ai import (
    LocalPaddleOCR,
    LocalQwenFieldExtractor,
    _find_verbatim_source_span,
)

logger = logging.getLogger(__name__)
OCR_LANGUAGES = ["en", "hi"]


# Verhoeff tables for 12-digit Aadhaar checksum validation
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(num_str: str) -> bool:
    if not num_str.isdigit() or len(num_str) != 12:
        return False
    c = 0
    for i, ch in enumerate(reversed(num_str)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


_WORDS_MAP = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100000, "lac": 100000, "crore": 10000000, "million": 1000000}


def parse_indian_amount_words(text: str) -> Optional[float]:
    """Parse English/Indian currency words (e.g., 'Seventy Five Thousand Only') into numeric value."""
    tokens = re.findall(r"[a-z]+", text.lower())
    if not tokens:
        return None
    total = 0
    current = 0
    seen_num = False
    for tok in tokens:
        if tok in ("rupees", "rs", "inr", "only", "and"):
            continue
        if tok in _WORDS_MAP:
            current += _WORDS_MAP[tok]
            seen_num = True
        elif tok in _SCALES:
            scale = _SCALES[tok]
            if scale == 100:
                current = max(1, current) * 100
            else:
                total += max(1, current) * scale
                current = 0
            seen_num = True
    if not seen_num:
        return None
    return float(total + current)


@dataclass
class ExtractedFieldItem:
    field_name: str
    value: str
    confidence: float
    valid: bool
    validation_message: str


@dataclass
class OCRExtractionResult:
    engine_used: str
    raw_text: str
    avg_confidence: float
    fields: List[ExtractedFieldItem] = field(default_factory=list)
    consistency_notes: List[str] = field(default_factory=list)
    validation_penalty_v: float = 0.0
    all_validations_passed: bool = True
    text_boxes: List[Dict[str, Any]] = field(default_factory=list)
    document_type_hint: Optional[str] = None


def infer_document_type_from_ocr_text(raw_text: str) -> Optional[str]:
    """Return a type only when OCR contains a distinctive document-specific cue."""
    text = re.sub(r"\s+", " ", raw_text.casefold())
    cues = {
        "Aadhaar card": [
            r"\baadhaar\b",
            r"\baadhar\b",
            r"\buidai\b",
            r"\bunique identification authority\b",
            r"आधार",
            r"विशिष्ट पहचान प्राधिकरण",
        ],
        "PAN card": [
            r"\bpermanent account number\b",
            r"\bincome tax department\b",
            r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
        ],
        "Cheque": [
            r"\bcheque\b",
            r"\bpay to the order of\b",
            r"\bmicr\b",
            r"\bcts\b",
        ],
        "Bank statement": [
            r"\bbank statement\b",
            r"\baccount statement\b",
            r"\bstatement of account\b",
            r"\bopening balance\b.*\bclosing balance\b",
        ],
        "Salary slip": [
            r"\bsalary slip\b",
            r"\bpayslip\b",
            r"\bpay slip\b",
            r"\bgross pay\b.*\bnet pay\b",
        ],
        "Loan application": [
            r"\bloan application\b",
            r"\bapplication for loan\b",
            r"\bloan amount\b",
        ],
        "KYC form": [
            r"\bknow your customer\b",
            r"\bkyc form\b",
            r"\bcustomer due diligence\b",
        ],
    }
    scores = {
        document_type: sum(bool(re.search(pattern, text, flags=re.IGNORECASE)) for pattern in patterns)
        for document_type, patterns in cues.items()
    }
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if ordered[0][1] == 0:
        return None
    if ordered[1][1] and ordered[0][1] == ordered[1][1]:
        return None
    return ordered[0][0]


def _assemble_ocr_lines(boxes: List[Dict[str, Any]]) -> str:
    """Reconstruct reading lines from word-level OCR boxes in visual order."""
    groups: List[Dict[str, Any]] = []
    for box in sorted(boxes, key=lambda item: (item["bbox"][1] + item["bbox"][3] / 2, item["bbox"][0])):
        x, y, width, height = box["bbox"]
        center_y = y + height / 2
        matching_group = None
        matching_distance = float("inf")
        for group in groups:
            group_height = max(1.0, group["height"] / len(group["boxes"]))
            distance = abs(center_y - group["center_y"])
            if distance <= max(6.0, 0.65 * max(height, group_height)) and distance < matching_distance:
                matching_group = group
                matching_distance = distance
        if matching_group is None:
            groups.append({"center_y": center_y, "height": float(height), "boxes": [box]})
        else:
            matching_group["boxes"].append(box)
            matching_group["center_y"] = sum(
                item["bbox"][1] + item["bbox"][3] / 2 for item in matching_group["boxes"]
            ) / len(matching_group["boxes"])
            matching_group["height"] += height

    return "\n".join(
        " ".join(item["text"].strip() for item in sorted(group["boxes"], key=lambda item: item["bbox"][0]))
        for group in sorted(groups, key=lambda item: item["center_y"])
        if any(item["text"].strip() for item in group["boxes"])
    )


def _ocr_candidate_score(raw_text: str, confidence: float) -> float:
    """Balance OCR confidence with document-text coverage and structured tokens."""
    text = raw_text.upper()
    characters = sum(character.isalnum() for character in text)
    structured_matches = sum(
        bool(re.search(pattern, text))
        for pattern in (
            r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
            r"\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b",
            r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
            r"\b\d{2}[/-]\d{2}[/-]\d{4}\b",
        )
    )
    return (
        0.55 * confidence
        + 0.30 * min(characters / 160.0, 1.0)
        + 0.15 * min(structured_matches / 2.0, 1.0)
    )


class OCRNLPService:
    """Local ensemble OCR, document-aware extraction, and format validation."""

    def __init__(self) -> None:
        self._easyocr_reader = None
        self._easyocr_failed = False
        self._spacy_nlp = None
        self._spacy_checked = False
        self._paddle_ocr = LocalPaddleOCR()
        self._field_extractor = LocalQwenFieldExtractor()

    def _get_easyocr(self):
        if self._easyocr_failed:
            return None
        if self._easyocr_reader is None:
            try:
                import easyocr
                import torch

                use_gpu = torch.cuda.is_available()
                self._easyocr_reader = easyocr.Reader(OCR_LANGUAGES, gpu=use_gpu, verbose=False)
            except Exception:
                logger.exception("EasyOCR initialization failed; Tesseract fallback will be used.")
                self._easyocr_failed = True
                return None
        return self._easyocr_reader

    def _get_spacy(self):
        if self._spacy_checked:
            return self._spacy_nlp
        self._spacy_checked = True
        try:
            import spacy

            try:
                self._spacy_nlp = spacy.load("en_core_web_sm")
            except OSError:
                self._spacy_nlp = spacy.blank("en")
        except Exception:
            logger.exception("spaCy initialization failed; OCR extraction will continue without NLP entities.")
            self._spacy_nlp = None
        return self._spacy_nlp

    def _get_paddleocr(self) -> LocalPaddleOCR:
        return self._paddle_ocr

    def _run_tesseract(self, bgr: np.ndarray) -> Tuple[str, float, List[Dict[str, Any]]]:
        import pytesseract

        if os.path.exists(settings.TESSERACT_CMD):
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
        elif shutil.which("tesseract"):
            pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")
        else:
            raise FileNotFoundError("Tesseract OCR executable was not found.")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)
        confs, boxes = [], []
        lines: Dict[Tuple[int, int, int], List[Tuple[int, str]]] = {}
        for i, txt in enumerate(data.get("text", [])):
            t = txt.strip()
            if not t:
                continue
            c = float(data["conf"][i])
            conf_norm = max(0.0, min(1.0, c / 100.0)) if c >= 0 else 0.5
            confs.append(conf_norm)
            boxes.append({
                "text": t,
                "conf": round(conf_norm, 3),
                "bbox": [int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])],
            })
            line_id = (
                int(data.get("block_num", [0] * len(data["text"]))[i]),
                int(data.get("par_num", [0] * len(data["text"]))[i]),
                int(data.get("line_num", [0] * len(data["text"]))[i]),
            )
            lines.setdefault(line_id, []).append((int(data["left"][i]), t))
        raw_text = "\n".join(
            " ".join(text for _, text in sorted(words, key=lambda item: item[0]))
            for words in lines.values()
        )
        avg_conf = float(np.mean(confs)) if confs else 0.0
        return raw_text, avg_conf, boxes

    @staticmethod
    def _run_easyocr_pass(
        reader: Any,
        image_bgr: np.ndarray,
        scale: float,
    ) -> Tuple[str, float, List[Dict[str, Any]]]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = reader.readtext(rgb, detail=1, paragraph=False)
        boxes = []
        confidences = []
        for polygon, text, confidence in results:
            text = text.strip()
            if not text:
                continue
            xs = [int(point[0] / scale) for point in polygon]
            ys = [int(point[1] / scale) for point in polygon]
            boxes.append({
                "text": text,
                "conf": round(float(confidence), 3),
                "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
            })
            confidences.append(float(confidence))
        raw_text = _assemble_ocr_lines(boxes)
        avg_confidence = float(np.mean(confidences)) if confidences else 0.0
        boxes.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
        return raw_text, avg_confidence, boxes

    @staticmethod
    def _is_confident_easyocr_result(
        raw_text: str,
        confidence: float,
        boxes: List[Dict[str, Any]],
    ) -> bool:
        if confidence < 0.82 or len(boxes) < 2:
            return False

        text = raw_text.upper()
        characters = sum(character.isalnum() for character in text)
        has_structured_value = any(
            re.search(pattern, text)
            for pattern in (
                r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
                r"\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b",
                r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
                r"\b\d{2}[/-]\d{2}[/-]\d{4}\b",
            )
        )
        return (characters >= 24 and has_structured_value) or (
            confidence >= 0.90 and characters >= 160 and len(boxes) >= 5
        )

    def recognize_text(self, enhanced_bgr: np.ndarray) -> Tuple[str, str, float, List[Dict[str, Any]]]:
        """Compare local PP-OCRv5, EasyOCR, and optional Tesseract text candidates."""
        # Preserve small print while limiting large uploads to a manageable OCR size.
        h, w = enhanced_bgr.shape[:2]
        scale = 1.0
        if max(h, w) > 2200:
            scale = 2200.0 / float(max(h, w))
        elif max(h, w) < 1200:
            scale = min(3.5, 1200.0 / float(max(h, w)))
        if scale != 1.0:
            interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            ocr_img = cv2.resize(enhanced_bgr, (int(w * scale), int(h * scale)), interpolation=interpolation)
        else:
            ocr_img = enhanced_bgr

        candidates: List[Tuple[str, str, float, List[Dict[str, Any]]]] = []
        reader = self._get_easyocr()
        if reader is not None:
            try:
                raw_text, avg_conf, boxes = self._run_easyocr_pass(reader, ocr_img, scale)
                if raw_text:
                    candidates.append(("EasyOCR", raw_text, avg_conf, boxes))
                    result_score = _ocr_candidate_score(raw_text, avg_conf)
                    if avg_conf < 0.72 or len(re.findall(r"[A-Za-z0-9]", raw_text)) < 80:
                        gray = cv2.cvtColor(ocr_img, cv2.COLOR_BGR2GRAY)
                        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                        contrast_gray = clahe.apply(gray)
                        contrast_bgr = cv2.cvtColor(contrast_gray, cv2.COLOR_GRAY2BGR)
                        retry_text, retry_conf, retry_boxes = self._run_easyocr_pass(
                            reader, contrast_bgr, scale
                        )
                        retry_score = _ocr_candidate_score(retry_text, retry_conf)
                        if retry_text and retry_score > result_score:
                            candidates.append((
                                "EasyOCR (contrast-enhanced)",
                                retry_text,
                                retry_conf,
                                retry_boxes,
                            ))
                            result_score = retry_score

                        if result_score < 0.62:
                            thresholded = cv2.adaptiveThreshold(
                                contrast_gray,
                                255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY,
                                31,
                                11,
                            )
                            threshold_bgr = cv2.cvtColor(thresholded, cv2.COLOR_GRAY2BGR)
                            threshold_text, threshold_conf, threshold_boxes = self._run_easyocr_pass(
                                reader, threshold_bgr, scale
                            )
                            threshold_score = _ocr_candidate_score(threshold_text, threshold_conf)
                            if threshold_text and threshold_score > result_score:
                                candidates.append((
                                    "EasyOCR (threshold-enhanced)",
                                    threshold_text,
                                    threshold_conf,
                                    threshold_boxes,
                                ))
                                result_score = _ocr_candidate_score(threshold_text, threshold_conf)
            except Exception:
                logger.exception("EasyOCR recognition failed; attempting other local OCR engines.")

        if candidates:
            best_easyocr = max(
                candidates,
                key=lambda item: _ocr_candidate_score(item[1], item[2]),
            )
            if self._is_confident_easyocr_result(
                best_easyocr[1], best_easyocr[2], best_easyocr[3]
            ):
                return best_easyocr

        try:
            paddle_boxes, paddle_confidence = self._get_paddleocr().recognize(ocr_img, scale)
            paddle_text = _assemble_ocr_lines(paddle_boxes)
            if paddle_text:
                candidates.append((
                    "PaddleOCR PP-OCRv5",
                    paddle_text,
                    paddle_confidence,
                    paddle_boxes,
                ))
        except Exception:
            logger.exception("PP-OCRv5 recognition failed; using other local OCR engines.")

        try:
            raw_text, avg_conf, boxes = self._run_tesseract(ocr_img)
            if raw_text.strip():
                candidates.append(("Tesseract", raw_text, avg_conf, boxes))
        except Exception as exc:
            logger.info("Optional Tesseract OCR is unavailable: %s", exc)

        if candidates:
            engine, raw_text, confidence, boxes = max(
                candidates,
                key=lambda item: _ocr_candidate_score(item[1], item[2]),
            )
            if confidence < 0.45 or len(re.findall(r"[A-Za-z0-9]", raw_text)) < 8:
                engine = f"{engine} (low confidence)"
            return engine, raw_text, confidence, boxes
        logger.error("OCR engines produced no readable text.")
        return "EasyOCR (degraded)", "", 0.0, []

    def _extract_nlp_entities(self, raw_text: str) -> Dict[str, List[str]]:
        """Run spaCy/NLTK tokenization and entity hints for names, orgs, and dates."""
        entities: Dict[str, List[str]] = {"PERSON": [], "ORG": [], "DATE": []}
        nlp = self._get_spacy()
        if nlp is not None:
            doc = nlp(raw_text[:4000])
            for ent in getattr(doc, "ents", []):
                if ent.label_ in entities:
                    entities[ent.label_].append(ent.text.strip())
        return entities

    def _parse_and_validate_fields(
        self,
        doc_class: str,
        raw_text: str,
        avg_conf: float,
    ) -> Tuple[List[ExtractedFieldItem], List[str], float]:
        """Extract document-type-specific fields and validate format & consistency."""
        fields: List[ExtractedFieldItem] = []
        notes: List[str] = []
        nlp_ents = self._extract_nlp_entities(raw_text)

        text_flat = re.sub(r"\s+", " ", raw_text).strip()
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

        def add_field(name: str, value: str, valid: bool, msg: str, conf_boost: float = 0.0) -> None:
            conf = float(np.clip(avg_conf + conf_boost, 0.05, 0.99))
            fields.append(
                ExtractedFieldItem(
                    field_name=name,
                    value=value,
                    confidence=round(conf, 3),
                    valid=valid,
                    validation_message=msg,
                )
            )

        # Common field extraction helpers
        def find_label_value(patterns: List[str]) -> Optional[str]:
            flags = re.IGNORECASE | re.MULTILINE
            for line in lines:
                for pat in patterns:
                    match = re.search(pat, line, flags=flags)
                    if match and match.group(1).strip(" :-|\t\n"):
                        return match.group(1).strip(" :-|\t\n")

            label_only = re.compile(
                r"^(?:name|applicant name|employee name|account holder|pay|"
                r"aadhaar(?:\s*(?:no\.?|number))?|"
                r"account(?:\s*(?:no\.?|number))?|acct\.?(?:\s*(?:no\.?|number))?|"
                r"a/c(?:\s*(?:no\.?|number))?|ifsc(?:\s*code)?|"
                r"closing balance|gross(?:\s*(?:pay|salary|earnings))?|"
                r"net(?:\s*(?:pay|salary))?|deductions?)\s*[:\-]?$",
                flags=re.IGNORECASE,
            )
            for index, line in enumerate(lines[:-1]):
                if not line.endswith((":", "-")) and not label_only.fullmatch(line):
                    continue
                combined = f"{line} {lines[index + 1]}"
                for pat in patterns:
                    match = re.search(pat, combined, flags=flags)
                    if match and match.group(1).strip(" :-|\t\n"):
                        return match.group(1).strip(" :-|\t\n")
            return None

        # Dates
        date_matches = re.findall(r"\b(\d{2}[/-]\d{2}[/-]\d{4}|\d{4}[/-]\d{2}[/-]\d{2})\b", text_flat)
        valid_dates: List[datetime] = []
        for d_str in date_matches:
            for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%Y/%m/%d"):
                try:
                    valid_dates.append(datetime.strptime(d_str, fmt))
                    break
                except ValueError:
                    continue

        # Amounts (INR / Rs / ₹)
        amt_matches = re.findall(r"(?:₹|Rs\.?|INR)\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)", text_flat, flags=re.IGNORECASE)

        # PAN pattern: 5 letters, 4 digits, 1 letter
        pan_m = re.search(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", text_flat.upper())
        # Malformed PAN candidate near "PAN" keyword
        pan_cand = find_label_value([r"PAN(?:\s*No\.?|\s*Number)?\s*[:\-]?\s*([A-Z0-9]{8,12})"])

        # Aadhaar pattern: 12 digits grouped or ungrouped
        aadhaar_m = re.search(r"\b([2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4})\b", text_flat)
        aadhaar_cand = find_label_value([r"Aadhaar(?:\s*No\.?)?\s*[:\-]?\s*([0-9\s]{10,16})"])

        # IFSC pattern
        ifsc_m = re.search(r"\b([A-Z]{4}0[A-Z0-9]{6})\b", text_flat.upper())
        ifsc_cand = find_label_value([r"IFSC(?:\s*Code)?\s*[:\-]?\s*([A-Z0-9]{8,13})"])

        # Account number
        acct_m = find_label_value([
            r"(?:A/c|Account|Acct)\.?\s*(?:No\.?|Number)?\s*[:\-]?\s*([0-9]{8,20})",
            r"\b([0-9]{11,16})\b",
        ])

        # Name via label or spaCy PERSON entity
        name_val = find_label_value([
            r"(?:Name|Applicant Name|Employee Name|Account Holder|Pay)\s*[:\-]\s*"
            r"([A-Za-z][A-Za-z .'-]{1,40}?)\s*$",
        ])
        if not name_val and nlp_ents["PERSON"]:
            name_val = nlp_ents["PERSON"][0]
        if not name_val:
            # Heuristic fallback for card layouts without explicit "Name:" label
            for ln in lines:
                if re.fullmatch(r"(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,})){1,2}", ln) and not any(
                    kw in ln.lower()
                    for kw in (
                        "bank", "india", "income", "tax", "aadhaar", "slip", "form",
                        "government", "authority", "identification", "department", "permanent",
                    )
                ):
                    name_val = ln
                    break

        if name_val:
            name_clean = re.sub(r"\s+", " ", name_val).strip(" .:-")
            name_ok = bool(re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,40}", name_clean))
            add_field("Holder / Applicant Name", name_clean, name_ok, "Valid person name format" if name_ok else "Unexpected characters in name", 0.04)

        # Document-specific extraction & validation
        if doc_class == "PAN card":
            if pan_m:
                pan = pan_m.group(1)
                entity_ok = pan[3] in "PCHFATBLJG"
                add_field(
                    "PAN Number",
                    pan,
                    entity_ok,
                    "Valid 10-char PAN (5L-4D-1L)" if entity_ok else f"Unusual PAN entity code '{pan[3]}'",
                    0.06,
                )
            elif pan_cand:
                add_field("PAN Number", pan_cand, False, "Failed PAN regex [A-Z]{5}[0-9]{4}[A-Z]")
            else:
                add_field("PAN Number", "Not detected", False, "Missing mandatory PAN number")

            if date_matches:
                d_ok = len(valid_dates) > 0 and valid_dates[0].year <= datetime.now().year - 10
                add_field("Date of Birth", date_matches[0], d_ok, "Valid DOB" if d_ok else "Invalid/inconsistent DOB")

        elif doc_class == "Aadhaar card":
            if aadhaar_m:
                raw_num = aadhaar_m.group(1)
                digits = re.sub(r"\s+", "", raw_num)
                chk_ok = verhoeff_valid(digits)
                add_field(
                    "Aadhaar Number",
                    f"{digits[:4]} {digits[4:8]} {digits[8:12]}",
                    chk_ok,
                    "Valid 12-digit Aadhaar (Verhoeff checksum passed)" if chk_ok else "12-digit format matched; Verhoeff checksum failed",
                    0.05,
                )
            elif aadhaar_cand:
                add_field("Aadhaar Number", aadhaar_cand, False, "Failed 12-digit Aadhaar format")
            else:
                add_field("Aadhaar Number", "Not detected", False, "Missing mandatory 12-digit Aadhaar number")

            if date_matches:
                d_ok = len(valid_dates) > 0 and 1920 <= valid_dates[0].year <= datetime.now().year
                add_field("Date of Birth", date_matches[0], d_ok, "Valid DOB" if d_ok else "Invalid DOB")

        elif doc_class == "Cheque":
            if acct_m:
                a_ok = acct_m.isdigit() and 9 <= len(acct_m) <= 18
                add_field("Account Number", acct_m, a_ok, "Valid 9-18 digit account number" if a_ok else "Invalid account length")
            if ifsc_m:
                add_field("IFSC Code", ifsc_m.group(1), True, "Valid 11-char IFSC ([A-Z]{4}0[A-Z0-9]{6})")
            elif ifsc_cand:
                add_field("IFSC Code", ifsc_cand, False, "Invalid IFSC format")

            if date_matches:
                add_field("Cheque Date", date_matches[0], len(valid_dates) > 0, "Valid cheque date" if valid_dates else "Unparseable date")

            words_line = find_label_value([r"Rupees\s+([A-Za-z\s]+?Only)"])
            num_val: Optional[float] = None
            if amt_matches:
                num_str = amt_matches[0].replace(",", "")
                try:
                    num_val = float(num_str)
                    add_field("Cheque Amount (Numeric)", f"INR {amt_matches[0]}", num_val > 0, "Valid positive numeric amount")
                except ValueError:
                    add_field("Cheque Amount (Numeric)", amt_matches[0], False, "Unparseable numeric amount")
            if words_line:
                parsed_words = parse_indian_amount_words(words_line)
                if parsed_words is not None and num_val is not None:
                    match_ok = abs(parsed_words - num_val) < 1.0
                    add_field(
                        "Amount in Words",
                        words_line.strip(),
                        match_ok,
                        "Matches numeric cheque amount" if match_ok else f"Mismatch: words={parsed_words:,.0f} vs numeric={num_val:,.0f}",
                    )
                    if not match_ok:
                        notes.append("Cheque numeric amount and amount-in-words do not match.")
                else:
                    add_field("Amount in Words", words_line.strip(), True, "Extracted amount phrase")

        elif doc_class == "Bank statement":
            if acct_m:
                a_ok = acct_m.isdigit() and 9 <= len(acct_m) <= 18
                add_field("Account Number", acct_m, a_ok, "Valid account number" if a_ok else "Account number format mismatch")
            else:
                add_field("Account Number", "Not detected", False, "Missing account number")

            if ifsc_m:
                add_field("IFSC Code", ifsc_m.group(1), True, "Valid IFSC code")
            if len(valid_dates) >= 2:
                period_ok = valid_dates[-1] >= valid_dates[0]
                add_field(
                    "Statement Period",
                    f"{date_matches[0]} to {date_matches[-1]}",
                    period_ok,
                    "Chronological period consistent" if period_ok else "Statement end date precedes start date",
                )
            elif date_matches:
                add_field("Statement Date", date_matches[0], len(valid_dates) > 0, "Valid date")

            closing_m = find_label_value([r"Closing\s*Balance\s*[:\-]?\s*(?:₹|Rs\.?|INR)?\s*([0-9,]+\.?[0-9]*)"])
            if closing_m:
                add_field("Closing Balance", f"INR {closing_m}", True, "Valid closing balance amount")
            elif amt_matches:
                add_field("Closing / Latest Amount", f"INR {amt_matches[-1]}", True, "Extracted currency amount")

        elif doc_class == "Salary slip":
            emp_id = find_label_value([r"Employee\s*(?:ID|Code|No\.?)\s*[:\-]?\s*([A-Z0-9\-]{4,14})"])
            if emp_id:
                add_field("Employee ID", emp_id, True, "Valid employee identifier")
            gross_m = find_label_value([r"Gross\s*(?:Pay|Salary|Earnings)\s*[:\-]?\s*(?:₹|Rs\.?|INR)?\s*([0-9,]+\.?[0-9]*)"])
            ded_m = find_label_value([r"(?:Total\s*)?Deductions?\s*[:\-]?\s*(?:₹|Rs\.?|INR)?\s*([0-9,]+\.?[0-9]*)"])
            net_m = find_label_value([r"Net\s*(?:Pay|Salary)\s*[:\-]?\s*(?:₹|Rs\.?|INR)?\s*([0-9,]+\.?[0-9]*)"])

            if gross_m:
                add_field("Gross Pay", f"INR {gross_m}", True, "Extracted gross salary")
            if ded_m:
                add_field("Deductions", f"INR {ded_m}", True, "Extracted deductions")
            if net_m:
                net_ok = True
                msg = "Valid net salary"
                if gross_m and ded_m:
                    try:
                        g_v = float(gross_m.replace(",", ""))
                        d_v = float(ded_m.replace(",", ""))
                        n_v = float(net_m.replace(",", ""))
                        net_ok = abs((g_v - d_v) - n_v) <= 5.0
                        msg = "Gross - Deductions == Net Pay verified" if net_ok else f"Arithmetic mismatch: {g_v:.0f} - {d_v:.0f} != {n_v:.0f}"
                    except ValueError:
                        net_ok = False
                        msg = "Unparseable salary amounts"
                add_field("Net Pay", f"INR {net_m}", net_ok, msg)
            if pan_m:
                add_field("Employee PAN", pan_m.group(1), True, "Valid PAN format")

        elif doc_class == "Loan application":
            app_id = find_label_value([r"(?:Application|Ref)\s*(?:ID|No\.?)\s*[:\-]?\s*([A-Z0-9\-]{5,16})"])
            if app_id:
                add_field("Application ID", app_id, True, "Valid application ID")
            loan_amt = find_label_value([r"Loan\s*Amount\s*[:\-]?\s*(?:₹|Rs\.?|INR)?\s*([0-9,]+\.?[0-9]*)"])
            if loan_amt:
                val = float(loan_amt.replace(",", ""))
                add_field("Requested Loan Amount", f"INR {loan_amt}", val > 0, "Valid loan amount")
            elif amt_matches:
                add_field("Requested Loan Amount", f"INR {amt_matches[0]}", True, "Extracted amount")
            if pan_m:
                add_field("Applicant PAN", pan_m.group(1), True, "Valid PAN format")
            if date_matches:
                add_field("Application Date", date_matches[0], len(valid_dates) > 0, "Valid date")

        elif doc_class == "KYC form":
            kyc_id = find_label_value([r"(?:KYC|Customer|CIF)\s*(?:ID|No\.?)\s*[:\-]?\s*([A-Z0-9\-]{5,16})"])
            if kyc_id:
                add_field("KYC / Customer ID", kyc_id, True, "Valid KYC reference ID")
            if pan_m:
                add_field("PAN Number", pan_m.group(1), True, "Valid PAN format")
            if aadhaar_m:
                digits = re.sub(r"\s+", "", aadhaar_m.group(1))
                chk = verhoeff_valid(digits)
                add_field("Aadhaar Number", f"{digits[:4]} {digits[4:8]} {digits[8:12]}", chk, "Valid Aadhaar" if chk else "Checksum mismatch")
            if date_matches:
                add_field("Submission Date", date_matches[0], len(valid_dates) > 0, "Valid date")

        if not fields:
            add_field("OCR Text Coverage", f"{len(text_flat)} chars", len(text_flat) >= 20, "Minimal text extracted" if len(text_flat) < 20 else "Text captured")

        failed = sum(1 for f in fields if not f.valid)
        total = max(1, len(fields))
        penalty = float(np.clip(failed / float(total), 0.0, 1.0))
        if avg_conf < settings.OCR_CONF_THRESHOLD:
            notes.append(f"Average OCR confidence ({avg_conf:.2f}) is below threshold ({settings.OCR_CONF_THRESHOLD:.2f}).")
            penalty = float(np.clip(penalty + 0.15, 0.0, 1.0))

        return fields, notes, round(penalty, 4)

    def extract_and_validate(self, enhanced_bgr: np.ndarray, doc_class: str) -> OCRExtractionResult:
        engine, raw_text, avg_conf, boxes = self.recognize_text(enhanced_bgr)
        document_type_hint = infer_document_type_from_ocr_text(raw_text)
        extraction_class = document_type_hint or doc_class
        fields, notes, penalty = self._parse_and_validate_fields(extraction_class, raw_text, avg_conf)
        try:
            model_fields = self._field_extractor.extract(extraction_class, raw_text)
            fields = self._merge_model_fields(fields, model_fields, raw_text, avg_conf)
            if model_fields:
                notes.append(
                    "Local Qwen NLP assist added source-matched field candidates; verify them against the document."
                )
        except Exception as exc:
            logger.exception("Local Qwen field extraction failed; retaining deterministic extraction.")
            notes.append(
                f"Local AI field extraction unavailable: {str(exc)[:200]}. "
                "Deterministic OCR extraction was retained."
            )
        failed = sum(not item.valid for item in fields)
        penalty = round(float(np.clip(failed / max(1, len(fields)), 0.0, 1.0)), 4)
        if avg_conf < settings.OCR_CONF_THRESHOLD:
            penalty = round(float(np.clip(penalty + 0.15, 0.0, 1.0)), 4)
        if document_type_hint:
            notes.insert(
                0,
                f"OCR document-type cue: {document_type_hint} (text match only; not a verified classification).",
            )
        all_passed = all(f.valid for f in fields) and avg_conf >= settings.OCR_CONF_THRESHOLD
        return OCRExtractionResult(
            engine_used=engine,
            raw_text=raw_text,
            avg_confidence=round(avg_conf, 4),
            fields=fields,
            consistency_notes=notes,
            validation_penalty_v=penalty,
            all_validations_passed=all_passed,
            text_boxes=boxes,
            document_type_hint=document_type_hint,
        )

    @staticmethod
    def _validate_model_field(field_name: str, value: str) -> Tuple[bool, str]:
        compact = re.sub(r"\s+", "", value)
        if field_name in ("PAN Number", "Employee PAN"):
            valid = bool(re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", compact.upper()))
            return valid, "Valid PAN format" if valid else "Extracted text does not match PAN format"
        if field_name == "Aadhaar Number":
            digits = re.sub(r"\D", "", value)
            valid = verhoeff_valid(digits)
            message = (
                "Valid 12-digit Aadhaar (Verhoeff checksum passed)"
                if valid
                else "Aadhaar format or Verhoeff checksum failed"
            )
            return valid, message
        if field_name == "IFSC Code":
            valid = bool(re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", compact.upper()))
            return valid, "Valid IFSC format" if valid else "Extracted text does not match IFSC format"
        if field_name == "Account Number":
            valid = bool(re.fullmatch(r"\d{9,18}", compact))
            return valid, "Valid account number format" if valid else "Account number format mismatch"
        if field_name in ("Date of Birth", "Cheque Date", "Statement Date", "Application Date", "Submission Date"):
            try:
                datetime.strptime(value.strip(), "%d/%m/%Y")
                valid = True
            except ValueError:
                try:
                    datetime.strptime(value.strip(), "%Y-%m-%d")
                    valid = True
                except ValueError:
                    valid = False
            return valid, "Valid date format" if valid else "Extracted text does not match a supported date format"
        if field_name in (
            "Cheque Amount (Numeric)", "Closing Balance", "Closing / Latest Amount",
            "Gross Pay", "Deductions", "Net Pay", "Requested Loan Amount",
        ):
            amount = re.sub(r"[^\d.]", "", value)
            try:
                valid = float(amount) > 0
            except ValueError:
                valid = False
            return valid, "Valid positive amount format" if valid else "Extracted text is not a positive amount"
        if field_name == "Holder / Applicant Name":
            valid = bool(re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,60}", value.strip()))
            return valid, "Valid person-name format" if valid else "Name format needs manual review"
        return bool(value.strip()), "Exact OCR-source match; visual verification recommended"

    @classmethod
    def _merge_model_fields(
        cls,
        fields: List[ExtractedFieldItem],
        model_fields: List[Tuple[str, str]],
        raw_text: str,
        avg_confidence: float,
    ) -> List[ExtractedFieldItem]:
        merged = list(fields)
        by_name = {item.field_name: index for index, item in enumerate(merged)}
        for field_name, value in model_fields:
            source_value = _find_verbatim_source_span(raw_text, value)
            if not source_value:
                continue
            valid, message = cls._validate_model_field(field_name, source_value)
            candidate = ExtractedFieldItem(
                field_name=field_name,
                value=source_value,
                confidence=round(float(np.clip(avg_confidence, 0.05, 0.99)), 3),
                valid=valid,
                validation_message=f"{message}; copied from OCR text",
            )
            existing_index = by_name.get(field_name)
            if existing_index is None:
                merged.append(candidate)
                by_name[field_name] = len(merged) - 1
            elif not merged[existing_index].valid and candidate.valid:
                merged[existing_index] = candidate
        return [item for item in merged if item.field_name != "OCR Text Coverage"] if len(merged) > 1 else merged

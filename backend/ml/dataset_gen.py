"""Synthetic Banking Document Dataset Generator (Section V-A).

Generates:
1. 6,000 labeled document images across the 7 banking categories (split 70/15/15 = 4200/900/900)
   with realistic phone-camera capture augmentations (rotation, perspective warp, brightness, blur).
2. Genuine and tampered forgery detection dataset (including copy-move, text replacement,
   inpainting/AI-style edits, and metadata tampering) with pixel-level ground-truth masks for IoU.
3. Ready-to-upload sample documents in D:/FORGERY/samples/ for immediate UI testing.
"""
from __future__ import annotations

import csv
import io
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.app.config import BASE_DIR, settings


FIRST_NAMES = [
    "Rahul", "Priya", "Amit", "Sneha", "Vikram", "Ananya", "Rohan", "Neha",
    "Arjun", "Kavita", "Siddharth", "Pooja", "Karan", "Meera", "Aditya", "Riya",
]
LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Deshmukh", "Kulkarni", "Joshi", "Nair", "Mehta",
    "Gupta", "Rao", "Iyer", "Singh", "Chauhan", "Bansal", "Reddy", "Malhotra",
]
BANKS = [
    ("STATE BANK OF INDIA", "SBIN0001428"),
    ("HDFC BANK LTD", "HDFC0000240"),
    ("ICICI BANK LTD", "ICIC0000519"),
    ("AXIS BANK LTD", "UTIB0000112"),
    ("BANK OF BARODA", "BARB0PUNE01"),
]
COMPANIES = [
    "INFOTECH SYSTEMS PVT LTD",
    "BHARAT FINTECH SOLUTIONS",
    "SAHYADRI ENGINEERING WORKS",
    "DECCAN ANALYTICS PVT LTD",
]
CITIES = ["Pune", "Mumbai", "Bengaluru", "Hyderabad", "Chennai", "Delhi"]


def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\courbd.ttf" if bold else r"C:\Windows\Fonts\cour.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _rand_pan(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return (
        "".join(rng.choice(letters) for _ in range(3))
        + "P"
        + rng.choice(letters)
        + "".join(str(rng.randint(0, 9)) for _ in range(4))
        + rng.choice(letters)
    )


def _rand_aadhaar(rng: random.Random) -> str:
    # Generate valid 12-digit Aadhaar passing Verhoeff checksum
    vd = [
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
    vp = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
        [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
        [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
        [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
        [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
        [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
        [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
    ]
    inv = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]
    digits = [rng.randint(2, 9)] + [rng.randint(0, 9) for _ in range(10)]
    c = 0
    for i, d in enumerate(reversed(digits)):
        c = vd[c][vp[(i + 1) % 8][d]]
    digits.append(inv[c])
    s = "".join(str(d) for d in digits)
    return f"{s[:4]} {s[4:8]} {s[8:12]}"


def _draw_qr_and_photo(draw: ImageDraw.ImageDraw, rng: random.Random, px: int, py: int, pw: int, ph: int, qx: int, qy: int, qs: int) -> None:
    # Photo placeholder with stylized silhouette
    draw.rectangle([px, py, px + pw, py + ph], fill=(220, 228, 236), outline=(80, 95, 110), width=2)
    cx = px + pw // 2
    draw.ellipse([cx - pw // 5, py + ph // 6, cx + pw // 5, py + ph // 2], fill=(130, 145, 160))
    draw.pieslice([px + 8, py + ph // 2, px + pw - 8, py + ph + 15], 180, 360, fill=(105, 120, 138))

    # QR-like block
    draw.rectangle([qx, qy, qx + qs, qy + qs], fill=(255, 255, 255), outline=(40, 40, 40), width=1)
    cell = max(3, qs // 11)
    for r in range(11):
        for c in range(11):
            if (r < 3 and c < 3) or (r < 3 and c > 7) or (r > 7 and c < 3) or rng.random() > 0.48:
                draw.rectangle([qx + c * cell, qy + r * cell, qx + (c + 1) * cell - 1, qy + (r + 1) * cell - 1], fill=(25, 25, 25))


def _draw_signature(draw: ImageDraw.ImageDraw, rng: random.Random, x0: int, y0: int, w: int, h: int) -> None:
    pts = []
    for i in range(9):
        px = x0 + int((i / 8.0) * w)
        py = y0 + int(h * 0.5 + rng.uniform(-0.35, 0.35) * h)
        pts.append((px, py))
    draw.line(pts, fill=(25, 45, 110), width=2)


def render_document(doc_class: str, seed: int) -> Tuple[np.ndarray, Dict[str, Tuple[int, int, int, int]], Dict[str, str]]:
    """Render a clean synthetic banking document image and return (BGR, field_bboxes, metadata_fields)."""
    rng = random.Random(seed)
    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    father = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    dob = f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{rng.randint(1968,2003)}"
    date_str = f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/2025"
    pan = _rand_pan(rng)
    aadhaar = _rand_aadhaar(rng)
    bank_name, ifsc = rng.choice(BANKS)
    acct = "".join(str(rng.randint(0, 9)) for _ in range(12))
    city = rng.choice(CITIES)

    f_title = _get_font(18, bold=True)
    f_sub = _get_font(13, bold=True)
    f_body = _get_font(14, bold=False)
    f_bold = _get_font(15, bold=True)
    f_small = _get_font(11, bold=False)

    boxes: Dict[str, Tuple[int, int, int, int]] = {}
    meta_vals: Dict[str, str] = {"name": name}

    if doc_class == "PAN card":
        W, H = 640, 400
        img = Image.new("RGB", (W, H), (218, 237, 250))
        draw = ImageDraw.Draw(img)
        # Subtle diagonal stripe gradient
        for y in range(0, H, 4):
            c_shift = int(12 * np.sin(y / 35.0))
            draw.line([(0, y), (W, y)], fill=(214 + c_shift, 234 + c_shift // 2, 248), width=2)
        draw.rectangle([0, 0, W, 62], fill=(22, 68, 138))
        draw.text((22, 12), "INCOME TAX DEPARTMENT", fill=(255, 255, 255), font=f_title)
        draw.text((22, 36), "GOVT. OF INDIA  |  Permanent Account Number Card", fill=(215, 232, 255), font=f_small)
        draw.rectangle([8, 8, W - 8, H - 8], outline=(30, 80, 150), width=2)

        _draw_qr_and_photo(draw, rng, 26, 86, 108, 132, 495, 86, 110)
        draw.text((160, 88), "Permanent Account Number", fill=(40, 70, 120), font=f_small)
        draw.text((160, 106), pan, fill=(15, 25, 65), font=_get_font(22, bold=True))
        boxes["id_number"] = (155, 102, 200, 34)

        draw.text((160, 150), "Name", fill=(60, 75, 95), font=f_small)
        draw.text((160, 166), name.upper(), fill=(20, 20, 25), font=f_bold)
        boxes["name"] = (155, 162, 250, 26)

        draw.text((160, 202), "Father's Name", fill=(60, 75, 95), font=f_small)
        draw.text((160, 218), father.upper(), fill=(20, 20, 25), font=f_body)

        draw.text((160, 262), "Date of Birth", fill=(60, 75, 95), font=f_small)
        draw.text((160, 278), dob, fill=(20, 20, 25), font=f_bold)
        boxes["dob"] = (155, 274, 130, 24)

        _draw_signature(draw, rng, 460, 280, 135, 40)
        draw.text((470, 326), "Signature", fill=(60, 70, 85), font=f_small)
        meta_vals["pan"] = pan

    elif doc_class == "Aadhaar card":
        W, H = 640, 400
        img = Image.new("RGB", (W, H), (252, 252, 250))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, W, 24], fill=(242, 132, 34))
        draw.rectangle([0, 24, W, 48], fill=(255, 255, 255))
        draw.rectangle([0, 48, W, 68], fill=(24, 135, 64))
        draw.text((170, 24), "GOVERNMENT OF INDIA", fill=(20, 35, 85), font=f_title)
        draw.text((130, 74), "Unique Identification Authority of India", fill=(70, 70, 75), font=f_small)

        _draw_qr_and_photo(draw, rng, 28, 108, 112, 136, 490, 108, 116)
        draw.text((165, 112), f"Name: {name}", fill=(20, 20, 20), font=f_bold)
        boxes["name"] = (160, 108, 280, 26)
        draw.text((165, 146), f"DOB: {dob}", fill=(30, 30, 30), font=f_body)
        boxes["dob"] = (160, 142, 175, 24)
        draw.text((165, 178), f"Gender: {rng.choice(['MALE', 'FEMALE'])}", fill=(30, 30, 30), font=f_body)
        draw.text((165, 210), f"Address: {rng.randint(10,99)}, MG Road, {city}", fill=(45, 45, 45), font=f_small)

        draw.text((185, 290), aadhaar, fill=(15, 15, 25), font=_get_font(26, bold=True))
        boxes["id_number"] = (180, 285, 270, 38)
        draw.rectangle([0, H - 38, W, H], fill=(195, 35, 42))
        draw.text((180, H - 28), "Mera Aadhaar, Meri Pehchaan", fill=(255, 255, 255), font=f_sub)
        meta_vals["aadhaar"] = aadhaar

    elif doc_class == "Cheque":
        W, H = 760, 350
        img = Image.new("RGB", (W, H), (235, 244, 236))
        draw = ImageDraw.Draw(img)
        draw.rectangle([10, 10, W - 10, H - 56], outline=(55, 95, 75), width=2)
        draw.rectangle([10, H - 52, W - 10, H - 8], fill=(250, 250, 248))

        draw.text((28, 22), bank_name, fill=(18, 62, 48), font=f_title)
        draw.text((28, 44), f"IFSC: {ifsc}  |  {city} Main Branch", fill=(60, 80, 70), font=f_small)
        draw.text((535, 26), f"Date: {date_str}", fill=(20, 25, 25), font=f_bold)
        boxes["date"] = (530, 22, 195, 26)

        draw.line([(28, 108), (540, 108)], fill=(120, 140, 130), width=1)
        draw.text((28, 86), f"Pay: {name}", fill=(20, 20, 25), font=f_bold)
        boxes["name"] = (24, 82, 320, 26)

        amt_opts = [
            (7500, "Seven Thousand Five Hundred Only"),
            (25000, "Twenty Five Thousand Only"),
            (48500, "Forty Eight Thousand Five Hundred Only"),
            (12000, "Twelve Thousand Only"),
            (95000, "Ninety Five Thousand Only"),
        ]
        amt_num, amt_words = rng.choice(amt_opts)
        draw.line([(28, 152), (510, 152)], fill=(120, 140, 130), width=1)
        draw.text((28, 130), f"Rupees {amt_words}", fill=(20, 20, 25), font=f_body)
        boxes["amount_words"] = (24, 126, 440, 28)

        draw.rectangle([535, 118, 725, 162], fill=(248, 252, 248), outline=(45, 75, 60), width=2)
        draw.text((550, 129), f"Rs. {amt_num:,}/-", fill=(15, 25, 20), font=_get_font(18, bold=True))
        boxes["amount"] = (535, 118, 190, 44)

        draw.rectangle([28, 192, 320, 226], fill=(246, 249, 246), outline=(120, 140, 130), width=1)
        draw.text((38, 201), f"A/c No. {acct}", fill=(25, 30, 28), font=f_bold)
        boxes["account_number"] = (28, 192, 290, 34)

        _draw_signature(draw, rng, 535, 200, 175, 42)
        draw.text((545, 248), "Authorised Signatory", fill=(50, 65, 58), font=f_small)
        micr = f"000{rng.randint(100,999)}   {rng.randint(100000000,999999999)}   000{rng.randint(10,99)}   31"
        draw.text((130, H - 38), micr, fill=(30, 30, 30), font=_get_font(15, bold=True))
        meta_vals["amount"] = str(amt_num)

    elif doc_class == "Bank statement":
        W, H = 680, 520
        img = Image.new("RGB", (W, H), (250, 251, 253))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, W, 68], fill=(20, 52, 92))
        draw.text((24, 14), bank_name, fill=(255, 255, 255), font=f_title)
        draw.text((24, 40), "STATEMENT OF ACCOUNT", fill=(200, 220, 245), font=f_small)

        draw.text((24, 84), f"Account Holder: {name}", fill=(25, 25, 30), font=f_bold)
        boxes["name"] = (20, 80, 320, 24)
        draw.text((24, 110), f"Account No: {acct}   |   IFSC: {ifsc}", fill=(35, 40, 50), font=f_body)
        boxes["account_number"] = (20, 106, 260, 24)
        draw.text((24, 136), f"Statement Period: 01/01/2025 to {date_str}", fill=(50, 55, 65), font=f_small)

        # Table header
        draw.rectangle([24, 168, W - 24, 198], fill=(230, 238, 248), outline=(180, 195, 210))
        draw.text((34, 176), "Date", fill=(25, 45, 75), font=f_sub)
        draw.text((140, 176), "Description", fill=(25, 45, 75), font=f_sub)
        draw.text((385, 176), "Debit", fill=(25, 45, 75), font=f_sub)
        draw.text((480, 176), "Credit", fill=(25, 45, 75), font=f_sub)
        draw.text((575, 176), "Balance", fill=(25, 45, 75), font=f_sub)

        bal = rng.randint(45000, 160000)
        for r in range(7):
            y = 200 + r * 36
            bg = (255, 255, 255) if r % 2 == 0 else (244, 247, 252)
            draw.rectangle([24, y, W - 24, y + 36], fill=bg, outline=(220, 226, 234))
            t_date = f"{rng.randint(2,27):02d}/0{(r % 3) + 1}/2025"
            is_cr = (r % 2 == 0)
            amt = rng.randint(1500, 22000)
            bal = bal + amt if is_cr else max(2000, bal - amt)
            draw.text((34, y + 10), t_date, fill=(40, 40, 45), font=f_small)
            draw.text((140, y + 10), "NEFT SALARY CREDIT" if is_cr else "UPI MERCHANT PAY", fill=(40, 40, 45), font=f_small)
            draw.text((385, y + 10), "-" if is_cr else f"{amt:,}", fill=(40, 40, 45), font=f_small)
            draw.text((480, y + 10), f"{amt:,}" if is_cr else "-", fill=(40, 40, 45), font=f_small)
            draw.text((575, y + 10), f"{bal:,}", fill=(20, 25, 35), font=f_small)

        draw.rectangle([24, 464, W - 24, 502], fill=(232, 244, 238), outline=(140, 185, 160))
        draw.text((36, 474), f"Closing Balance: Rs. {bal:,}.00", fill=(15, 75, 45), font=f_bold)
        boxes["amount"] = (32, 468, 320, 30)

    elif doc_class == "Salary slip":
        W, H = 680, 480
        img = Image.new("RGB", (W, H), (252, 252, 252))
        draw = ImageDraw.Draw(img)
        comp = rng.choice(COMPANIES)
        draw.rectangle([0, 0, W, 64], fill=(38, 48, 68))
        draw.text((24, 14), comp, fill=(255, 255, 255), font=f_title)
        draw.text((24, 40), f"SALARY PAYSLIP  |  MONTH: {rng.choice(['JANUARY', 'FEBRUARY', 'MARCH'])} 2025", fill=(210, 220, 235), font=f_small)

        emp_id = f"EMP-{rng.randint(1040, 9890)}"
        draw.text((24, 82), f"Employee Name: {name}", fill=(20, 20, 25), font=f_bold)
        boxes["name"] = (20, 78, 300, 24)
        draw.text((380, 82), f"Employee ID: {emp_id}", fill=(20, 20, 25), font=f_body)
        draw.text((24, 110), f"PAN: {pan}", fill=(35, 35, 40), font=f_body)
        draw.text((380, 110), f"Bank A/c: {acct}", fill=(35, 35, 40), font=f_body)

        basic = rng.randint(32, 78) * 1000
        hra = int(basic * 0.4)
        allow = 8500
        gross = basic + hra + allow
        pf = int(basic * 0.12)
        tds = int(gross * 0.08)
        ded = pf + tds
        net = gross - ded

        # Earnings & Deductions boxes
        draw.rectangle([24, 152, 332, 340], outline=(160, 170, 185), width=1)
        draw.rectangle([24, 152, 332, 182], fill=(235, 240, 248))
        draw.text((34, 160), "EARNINGS", fill=(25, 40, 70), font=f_sub)
        draw.text((34, 198), f"Basic Salary:      Rs. {basic:,}", fill=(30, 30, 35), font=f_body)
        draw.text((34, 232), f"HRA Allowance:     Rs. {hra:,}", fill=(30, 30, 35), font=f_body)
        draw.text((34, 266), f"Special Allowance: Rs. {allow:,}", fill=(30, 30, 35), font=f_body)
        draw.text((34, 308), f"Gross Pay: Rs. {gross:,}", fill=(15, 40, 85), font=f_bold)

        draw.rectangle([348, 152, W - 24, 340], outline=(160, 170, 185), width=1)
        draw.rectangle([348, 152, W - 24, 182], fill=(248, 238, 238))
        draw.text((358, 160), "DEDUCTIONS", fill=(95, 30, 30), font=f_sub)
        draw.text((358, 198), f"Provident Fund:    Rs. {pf:,}", fill=(30, 30, 35), font=f_body)
        draw.text((358, 232), f"Income Tax (TDS):  Rs. {tds:,}", fill=(30, 30, 35), font=f_body)
        draw.text((358, 308), f"Total Deductions: Rs. {ded:,}", fill=(95, 30, 30), font=f_bold)

        draw.rectangle([24, 368, W - 24, 422], fill=(230, 245, 236), outline=(45, 120, 75), width=2)
        draw.text((38, 384), f"Net Pay: Rs. {net:,}.00", fill=(15, 80, 45), font=_get_font(20, bold=True))
        boxes["amount"] = (32, 376, 300, 36)

    elif doc_class == "Loan application":
        W, H = 680, 520
        img = Image.new("RGB", (W, H), (253, 252, 249))
        draw = ImageDraw.Draw(img)
        draw.rectangle([16, 16, W - 16, H - 16], outline=(40, 70, 110), width=2)
        draw.rectangle([16, 16, W - 16, 78], fill=(24, 72, 108))
        draw.text((32, 26), f"{bank_name} — LOAN APPLICATION FORM", fill=(255, 255, 255), font=f_title)
        draw.text((32, 52), "RETAIL & PERSONAL LENDING DIVISION", fill=(210, 230, 245), font=f_small)

        app_id = f"LN-2025-{rng.randint(10000, 99999)}"
        loan_amt = rng.choice([250000, 500000, 850000, 1200000, 1500000])
        rows = [
            ("Application ID:", app_id),
            ("Applicant Name:", name),
            ("Date of Birth:", dob),
            ("PAN Number:", pan),
            ("Loan Amount:", f"Rs. {loan_amt:,}"),
            ("Tenure (Months):", f"{rng.choice([24, 36, 48, 60])} Months"),
            ("Application Date:", date_str),
        ]
        for idx, (lbl, val) in enumerate(rows):
            y = 104 + idx * 42
            draw.text((34, y), lbl, fill=(65, 75, 90), font=f_bold)
            draw.rectangle([235, y - 4, W - 36, y + 26], fill=(246, 248, 252), outline=(195, 205, 218))
            draw.text((246, y), val, fill=(20, 22, 28), font=f_body)
            if "Name" in lbl:
                boxes["name"] = (240, y - 4, 260, 28)
            elif "Loan Amount" in lbl:
                boxes["amount"] = (240, y - 4, 240, 28)
            elif "PAN" in lbl:
                boxes["id_number"] = (240, y - 4, 210, 28)

        draw.text((34, 412), "Declaration: I confirm all details provided above are true and accurate.", fill=(60, 60, 65), font=f_small)
        _draw_signature(draw, rng, 460, 435, 165, 42)
        draw.text((470, 480), "Applicant Signature", fill=(55, 65, 75), font=f_small)

    else:  # KYC form
        W, H = 680, 520
        img = Image.new("RGB", (W, H), (249, 251, 249))
        draw = ImageDraw.Draw(img)
        draw.rectangle([16, 16, W - 16, H - 16], outline=(28, 92, 68), width=2)
        draw.rectangle([16, 16, W - 16, 76], fill=(22, 86, 62))
        draw.text((32, 26), "CENTRAL KYC / CUSTOMER VERIFICATION FORM", fill=(255, 255, 255), font=f_title)
        draw.text((32, 50), f"{bank_name}  |  COMPLIANCE & ONBOARDING", fill=(210, 238, 225), font=f_small)

        _draw_qr_and_photo(draw, rng, W - 148, 96, 112, 134, W - 148, 248, 108)
        kyc_id = f"KYC-{rng.randint(100000, 999999)}"
        rows = [
            ("KYC ID:", kyc_id),
            ("Name:", name),
            ("Date of Birth:", dob),
            ("PAN:", pan),
            ("Aadhaar:", aadhaar),
            ("City / Branch:", f"{city} Main"),
            ("Submission Date:", date_str),
        ]
        for idx, (lbl, val) in enumerate(rows):
            y = 100 + idx * 44
            draw.text((34, y), lbl, fill=(45, 70, 58), font=f_bold)
            draw.rectangle([195, y - 4, W - 175, y + 26], fill=(255, 255, 255), outline=(185, 202, 194))
            draw.text((205, y), val, fill=(20, 25, 22), font=f_body)
            if lbl == "Name:":
                boxes["name"] = (200, y - 4, 260, 28)
            elif lbl == "PAN:":
                boxes["id_number"] = (200, y - 4, 210, 28)

        draw.rectangle([34, 422, 220, 480], outline=(22, 110, 65), width=2)
        draw.text((52, 442), "IN-PERSON VERIFIED", fill=(22, 110, 65), font=f_sub)
        _draw_signature(draw, rng, 460, 424, 160, 42)
        draw.text((470, 472), "Customer Signature", fill=(55, 65, 60), font=f_small)

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return bgr, boxes, meta_vals


def apply_camera_capture_augmentation(bgr: np.ndarray, rng: random.Random, strong: bool = True) -> np.ndarray:
    """Apply rotation, perspective warp, brightness, and blur jitter mimicking phone-camera captures (Section III-B)."""
    h, w = bgr.shape[:2]
    out = bgr.copy()

    # Mild rotation + perspective warp
    if strong and rng.random() < 0.85:
        pts1 = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        jx = w * 0.045
        jy = h * 0.045
        pts2 = np.float32([
            [rng.uniform(0, jx), rng.uniform(0, jy)],
            [w - rng.uniform(0, jx), rng.uniform(0, jy)],
            [w - rng.uniform(0, jx), h - rng.uniform(0, jy)],
            [rng.uniform(0, jx), h - rng.uniform(0, jy)],
        ])
        M = cv2.getPerspectiveTransform(pts1, pts2)
        bg = (rng.randint(200, 240), rng.randint(200, 240), rng.randint(200, 240))
        out = cv2.warpPerspective(out, M, (w, h), borderValue=bg)

    if rng.random() < 0.65:
        angle = rng.uniform(-5.5, 5.5)
        M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(out, M_rot, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Brightness & contrast jitter
    alpha = rng.uniform(0.86, 1.14)
    beta = rng.uniform(-16, 16)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # Slight sensor blur
    if rng.random() < 0.35:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.4, 1.1))

    return out


def apply_tampering(
    clean_bgr: np.ndarray,
    boxes: Dict[str, Tuple[int, int, int, int]],
    rng: random.Random,
    mode: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Create a realistic forged sample + binary pixel-level ground truth mask.

    Modes:
    - text_replacement: overwrites a field box with forged text at different anti-aliasing/compression
    - copy_move: clones a non-overlapping region over a field box with slight resampling
    - inpainting: inpaints original text and blends synthetic replacement (diffusion/AI-edit trace)
    """
    h, w = clean_bgr.shape[:2]
    # Host undergoes realistic initial JPEG compression (Q=88..94)
    q_host = rng.randint(86, 94)
    _, enc = cv2.imencode(".jpg", clean_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q_host])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    mask = np.zeros((h, w), dtype=np.uint8)

    if mode is None:
        mode = rng.choice(["text_replacement", "copy_move", "inpainting"])

    cand_boxes = list(boxes.values())
    if not cand_boxes:
        cand_boxes = [(w // 4, h // 3, w // 3, max(28, h // 10))]
    bx, by, bw, bh = rng.choice(cand_boxes)
    bx = max(8, min(w - 60, bx))
    by = max(8, min(h - 32, by))
    bw = min(w - bx - 6, max(52, bw))
    bh = min(h - by - 6, max(24, bh))

    if mode == "text_replacement":
        patch = img[by : by + bh, bx : bx + bw].copy()
        # Sample background border color cleanly
        border_col = tuple(int(c) for c in np.median(patch[:3, :, :], axis=(0, 1)))
        patch[:] = border_col
        fake_txt = rng.choice(["Rs. 75,000/-", "ZXQPK9912M", "Rohan Khanna", "9842 1104 7721", "Rs. 9,50,000"])
        pil_p = Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil_p)
        dr.text((4, max(2, bh // 5)), fake_txt, fill=(18, 20, 26), font=_get_font(max(13, int(bh * 0.55)), bold=True))
        tampered_patch = cv2.cvtColor(np.array(pil_p), cv2.COLOR_RGB2BGR)
        # Recompress tampered patch at a different JPEG quality to mimic localized editing
        q_edit = rng.choice([68, 74, 98])
        _, p_enc = cv2.imencode(".jpg", tampered_patch, [int(cv2.IMWRITE_JPEG_QUALITY), q_edit])
        tampered_patch = cv2.imdecode(p_enc, cv2.IMREAD_COLOR)
        img[by : by + bh, bx : bx + bw] = tampered_patch
        mask[by : by + bh, bx : bx + bw] = 255

    elif mode == "copy_move":
        # Pick source patch from elsewhere on the document and splice with slight scale jitter
        sy = max(8, (by + h // 2) % max(12, h - bh - 8))
        sx = max(8, (bx + w // 3) % max(12, w - bw - 8))
        src = img[sy : sy + bh, sx : sx + bw].copy()
        # Slight affine/interpolation trace
        src = cv2.resize(cv2.resize(src, (max(8, bw - 3), max(8, bh - 2))), (bw, bh), interpolation=cv2.INTER_CUBIC)
        img[by : by + bh, bx : bx + bw] = src
        mask[by : by + bh, bx : bx + bw] = 255

    else:  # inpainting / AI-style diffusion edit
        inpaint_mask = np.zeros((h, w), dtype=np.uint8)
        inpaint_mask[by : by + bh, bx : bx + bw] = 255
        img = cv2.inpaint(img, inpaint_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        # Blend subtle synthetic noise + re-render text smoothly (simulates diffusion text edit)
        patch = img[by : by + bh, bx : bx + bw].copy()
        noise = np.random.default_rng(rng.randint(1, 99999)).normal(0, 2.8, patch.shape).astype(np.float32)
        patch = np.clip(patch.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        pil_p = Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil_p)
        dr.text((5, max(2, bh // 5)), rng.choice(["Rs. 88,500/-", "Vikram Desai", "ABCTY4419K"]), fill=(28, 30, 34), font=_get_font(max(13, int(bh * 0.52)), bold=True))
        blended = cv2.cvtColor(np.array(pil_p), cv2.COLOR_RGB2BGR)
        blended = cv2.GaussianBlur(blended, (3, 3), 0.45)
        img[by : by + bh, bx : bx + bw] = blended
        mask[by : by + bh, bx : bx + bw] = 255

    return img, mask, mode


def _save_jpeg_with_metadata(bgr: np.ndarray, path: Path, quality: int, forged: bool, rng: random.Random) -> None:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    exif = pil.getexif()
    if forged and rng.random() < 0.72:
        exif[0x0131] = rng.choice(["Adobe Photoshop 25.0 (Windows)", "GIMP 2.10.36", "Canva Pro Editor", "Pillow 10.3"])
        exif[0x0132] = "2025:03:18 14:22:10"
        exif[0x9003] = "2025:02:02 09:11:04"
    elif not forged:
        exif[0x010F] = rng.choice(["Canon", "Samsung", "HP", "Apple"])
        exif[0x0110] = rng.choice(["ScanJet Pro 2000", "Galaxy S24", "iPhone 15", "EOS M50"])
        exif[0x0132] = "2025:02:10 10:15:30"
        exif[0x9003] = "2025:02:10 10:15:30"
    pil.save(path, format="JPEG", quality=quality, exif=exif)


def _gen_cls_worker(args: Tuple[int, str, int, str, str]) -> Tuple[str, int, str]:
    idx, doc_class, class_idx, split, out_root = args
    rng = random.Random(100000 + idx)
    bgr, _boxes, _meta = render_document(doc_class, seed=50000 + idx)
    aug = apply_camera_capture_augmentation(bgr, rng, strong=True)
    aug_224 = cv2.resize(aug, (224, 224), interpolation=cv2.INTER_AREA)
    rel = f"classification/{split}/{class_idx}_{idx:05d}.jpg"
    out_path = Path(out_root) / rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), aug_224, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(82, 95)])
    return rel, class_idx, doc_class


def _gen_forgery_worker(args: Tuple[int, str, bool, str, str]) -> Tuple[str, str, int, str, float]:
    idx, doc_class, is_forged, split, out_root = args
    rng = random.Random(300000 + idx)
    bgr, boxes, _meta = render_document(doc_class, seed=200000 + idx)
    if rng.random() < 0.35:
        bgr = apply_camera_capture_augmentation(bgr, rng, strong=False)

    h, w = bgr.shape[:2]
    if is_forged:
        img, mask, mode = apply_tampering(bgr, boxes, rng)
        label = 1
        field_pen = rng.uniform(0.25, 0.75) if rng.random() < 0.55 else 0.0
    else:
        q = rng.randint(85, 95)
        _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        mask = np.zeros((h, w), dtype=np.uint8)
        mode = "genuine"
        label = 0
        field_pen = 0.0

    rel_img = f"forgery/{split}/images/{idx:05d}_{mode}.jpg"
    rel_mask = f"forgery/{split}/masks/{idx:05d}_{mode}.png"
    img_path = Path(out_root) / rel_img
    mask_path = Path(out_root) / rel_mask
    img_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)

    _save_jpeg_with_metadata(img, img_path, quality=rng.randint(86, 95), forged=is_forged, rng=rng)
    cv2.imwrite(str(mask_path), mask)
    return rel_img, rel_mask, label, mode, round(field_pen, 3)


def generate_full_dataset(
    total_cls_images: int = 6000,
    total_forgery_images: int = 4200,
    dataset_dir: Path | None = None,
) -> Dict[str, int]:
    """Generate the complete synthetic dataset matching Section V-A (6000 cls + 4200+ forgery)."""
    root = dataset_dir or settings.DATASET_DIR
    root.mkdir(parents=True, exist_ok=True)
    classes = settings.DOCUMENT_CLASSES

    # 1. Classification dataset: 6000 images split 70/15/15 (4200 / 900 / 900)
    cls_tasks = []
    rng = random.Random(42)
    for idx in range(total_cls_images):
        c_idx = idx % len(classes)
        r = rng.random()
        split = "train" if r < 0.70 else ("val" if r < 0.85 else "test")
        cls_tasks.append((idx, classes[c_idx], c_idx, split, str(root)))

    # 2. Forgery dataset: balanced genuine + forged (70/15/15)
    forg_tasks = []
    for idx in range(total_forgery_images):
        c_idx = idx % len(classes)
        is_forged = (idx % 2 == 1)
        r = rng.random()
        split = "train" if r < 0.70 else ("val" if r < 0.85 else "test")
        forg_tasks.append((idx, classes[c_idx], is_forged, split, str(root)))

    workers = max(2, min(8, os.cpu_count() or 4))
    print(f"Generating {len(cls_tasks)} classification + {len(forg_tasks)} forgery images with {workers} threads...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cls_rows = []
        for i, row in enumerate(pool.map(_gen_cls_worker, cls_tasks), 1):
            cls_rows.append(row)
            if i % 1500 == 0:
                print(f"  classification: {i}/{len(cls_tasks)}", flush=True)
        forg_rows = []
        for i, row in enumerate(pool.map(_gen_forgery_worker, forg_tasks), 1):
            forg_rows.append(row)
            if i % 1000 == 0:
                print(f"  forgery: {i}/{len(forg_tasks)}", flush=True)

    with open(root / "classification_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "split", "class_idx", "class_name"])
        for rel, c_idx, cname in cls_rows:
            split = rel.split("/")[1]
            w.writerow([rel, split, c_idx, cname])

    with open(root / "forgery_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rel_img", "rel_mask", "split", "label", "mode", "field_penalty"])
        for rel_img, rel_mask, label, mode, fpen in forg_rows:
            split = rel_img.split("/")[1]
            w.writerow([rel_img, rel_mask, split, label, mode, fpen])

    # 3. Also create ready-to-upload high-res demo samples in D:/FORGERY/samples/
    samples_dir = BASE_DIR / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    demo_rng = random.Random(777)

    # Genuine & Forged Cheque matching Fig. 3 (amount edited)
    cheque_bgr, cheque_boxes, _ = render_document("Cheque", seed=9901)
    _save_jpeg_with_metadata(cheque_bgr, samples_dir / "genuine_cheque.jpg", 92, forged=False, rng=demo_rng)
    forged_cheque, _, _ = apply_tampering(cheque_bgr, cheque_boxes, random.Random(9902), mode="text_replacement")
    _save_jpeg_with_metadata(forged_cheque, samples_dir / "forged_cheque_amount_edit.jpg", 91, forged=True, rng=demo_rng)

    # Genuine PAN, Aadhaar, Salary slip, Bank statement + forged PAN & Bank statement
    for cls_name, fname, f_forged in [
        ("PAN card", "genuine_pan_card.jpg", "forged_pan_card_inpaint.jpg"),
        ("Aadhaar card", "genuine_aadhaar_card.jpg", None),
        ("Bank statement", "genuine_bank_statement.jpg", "forged_bank_statement_copymove.jpg"),
        ("Salary slip", "genuine_salary_slip.jpg", None),
        ("Loan application", "genuine_loan_application.jpg", None),
        ("KYC form", "genuine_kyc_form.jpg", None),
    ]:
        bgr, bxs, _ = render_document(cls_name, seed=hash(cls_name) % 100000)
        _save_jpeg_with_metadata(bgr, samples_dir / fname, 92, forged=False, rng=demo_rng)
        if f_forged:
            m = "inpainting" if "inpaint" in f_forged else "copy_move"
            f_bgr, _, _ = apply_tampering(bgr, bxs, random.Random(8811), mode=m)
            _save_jpeg_with_metadata(f_bgr, samples_dir / f_forged, 90, forged=True, rng=demo_rng)

    summary = {"classification_images": len(cls_rows), "forgery_images": len(forg_rows)}
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    info = generate_full_dataset()
    print("Generated dataset:", info)

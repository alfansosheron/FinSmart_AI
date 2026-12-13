"""
ocr_processor.py - Real Receipt OCR Text Extraction for FinSmart AI
Uses EasyOCR (with bounding-box spatial line reconstruction) and adaptive
OpenCV/PIL preprocessing to extract text from mobile, scanned, low-light,
blurry, and tilted receipt images, followed by domain-aware heuristics to parse
merchant, date, currency, final total, and line items.
"""

import datetime
import os
import re
import threading
import time
import cv2
import easyocr
import numpy as np
from PIL import Image, ImageOps
from ml_classifier import predict_category

# Directory storing cached EasyOCR model weights within the project
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "easyocr")
os.makedirs(MODELS_DIR, exist_ok=True)

# Thread-safe singleton EasyOCR reader to prevent duplicate model loads
_READER = None
_READER_LOCK = threading.Lock()

# Known stock photo watermark keywords, photo agencies, metadata and URL patterns
WATERMARK_PATTERNS = [
    r"\balamy\b",
    r"\bshutterstock\b",
    r"\bgetty\b",
    r"\bistock\b",
    r"\bstock\s*photo\b",
    r"\bdepositphotos\b",
    r"\bdreamstime\b",
    r"\b123rf\b",
    r"\bvectorstock\b",
    r"\badobe\s*stock\b",
    r"\bimage\s*id\b",
    r"\bphoto\s*id\b",
    r"\bpic\s*id\b",
    r"\bwww\.[a-z0-9\-]+\.[a-z]{2,}\b",
    r"\b[a-z0-9\-]+\.com\b",
    r"https?://",
]

# Supported currencies configuration for automated detection
CURRENCY_CONFIG = {
    "INR": {
        "symbol": "₹",
        "patterns": [r"₹", r"\brs\.?\b", r"\binr\b", r"\brupees?\b", r"\d[\d,]*\s*/-"]
    },
    "USD": {
        "symbol": "$",
        "patterns": [r"\$", r"\busd\b", r"\bdollars?\b", r"\bcents?\b"]
    },
    "EUR": {
        "symbol": "€",
        "patterns": [r"€", r"\beur\b", r"\beuros?\b"]
    },
    "GBP": {
        "symbol": "£",
        "patterns": [r"£", r"\bgbp\b", r"\bpounds?\b"]
    }
}

CURRENCY_SYMBOLS = {
    "INR": "₹",
    "USD": "$",
    "EUR": "€",
    "GBP": "£"
}

CURRENCY_WORDS = {
    "rs", "inr", "usd", "eur", "gbp", "rupee", "rupees",
    "dollar", "dollars", "euro", "euros", "pound", "pounds"
}

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _has_keyword(text_lower: str, keywords) -> bool:
    """Return True if any keyword matches on word boundaries (prevents 'table' matching 'vegetables')."""
    for kw in keywords:
        escaped = re.escape(kw.strip())
        if re.search(rf"(?:^|[^a-z0-9]){escaped}(?:[^a-z0-9]|$)", text_lower):
            return True
    return False


def _load_exif_corrected_rgb(image_input) -> np.ndarray:
    """Load PIL/path/file input, apply EXIF orientation transpose, and return RGB uint8 array."""
    if isinstance(image_input, Image.Image):
        pil_img = image_input
    else:
        pil_img = Image.open(image_input)
    pil_img = ImageOps.exif_transpose(pil_img)
    return np.array(pil_img.convert("RGB"))


def _deskew_gray(gray: np.ndarray) -> np.ndarray:
    """
    Correct mild camera tilt (0.8° to 15°) using median orientation of horizontal
    text-row bars inside the central crop (ignores dark outer camera borders).
    """
    h, w = gray.shape[:2]
    if h < 80 or w < 80:
        return gray

    # Work inside central 85% crop so outer dark borders don't dominate line detection
    my, mx = max(4, h // 13), max(4, w // 13)
    crop = gray[my:h - my, mx:w - mx]
    ch, cw = crop.shape[:2]
    if ch < 50 or cw < 50:
        return gray

    thresh = cv2.adaptiveThreshold(
        crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11
    )
    # Merge adjacent characters along text lines horizontally only (height=1 avoids vertical merging)
    kernel_w = max(18, min(40, cw // 22))
    closed = cv2.morphologyEx(
        thresh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
    )
    edges = cv2.Canny(closed, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(35, cw // 14),
        minLineLength=max(40, cw // 8),
        maxLineGap=15,
    )
    if lines is None or len(lines) < 3:
        return gray

    angles = []
    for line in lines:
        coords = np.asarray(line).reshape(-1)
        if len(coords) < 4:
            continue
        x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        if dx < 1.0:
            continue
        angle_deg = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle_deg) <= 15.0:
            angles.append(angle_deg)

    if len(angles) < 3:
        return gray

    angles_arr = np.array(angles, dtype=np.float32)
    median_angle = float(np.median(angles_arr))
    iqr = float(np.percentile(angles_arr, 75) - np.percentile(angles_arr, 25))

    if iqr > 4.0 or abs(median_angle) < 0.8 or abs(median_angle) > 15.0:
        return gray

    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    bg_val = int(np.median(gray))
    return cv2.warpAffine(
        gray,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_val,
    )


def _normalize_uneven_lighting(gray: np.ndarray) -> np.ndarray:
    """
    Correct strong shadows or uneven illumination only when regional brightness varies
    sharply across the image; leaves uniformly lit receipts untouched.
    """
    h, w = gray.shape[:2]
    if h < 60 or w < 60:
        return gray
    rows = np.array_split(gray, 3, axis=0)
    patch_means = [float(np.mean(col)) for r in rows for col in np.array_split(r, 3, axis=1)]
    if max(patch_means) - min(patch_means) < 42.0:
        return gray

    sigma = max(25.0, min(h, w) / 14.0)
    bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=sigma)
    normalized = (gray.astype(np.float32) / np.maximum(bg, 15.0)) * 225.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def preprocess_receipt_image(image_input):
    """
    Prepare a receipt image for EasyOCR while avoiding aggressive transformations
    that harm already-clear receipts.

    Steps:
    1. Apply EXIF orientation correction (fixes rotated mobile photos).
    2. Normalize resolution (upscale small images cleanly, cap giant photos <= 2200px).
    3. Convert to grayscale, apply conditional illumination normalization (shadows),
       mild deskewing, conditional CLAHE (low-contrast/faded thermal paper),
       and mild unsharp masking only if blurry.

    Returns:
        (preprocessed_rgb: np.ndarray, base_rgb: np.ndarray)
    """
    base_rgb = _load_exif_corrected_rgb(image_input)
    h, w = base_rgb.shape[:2]

    work = base_rgb
    min_dim = min(h, w)
    max_dim = max(h, w)
    if min_dim < 700:
        scale = min(2.0, 900.0 / max(1, min_dim), 2400.0 / max(1, max_dim))
        if scale > 1.05:
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            work = cv2.resize(work, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    elif max_dim > 2200:
        scale = 2200.0 / max_dim
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        work = cv2.resize(work, (new_w, new_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)

    # Smooth strong shadows/glare gradients when detected
    gray = _normalize_uneven_lighting(gray)

    # Mild deskew for slightly tilted camera shots
    gray = _deskew_gray(gray)

    mean_luma = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Low-light or faded thermal paper: gentle bilateral denoise + CLAHE
    if contrast_std < 55.0 or mean_luma < 175.0:
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=30, sigmaSpace=30)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    # Soft/blurry image: mild unsharp mask without harsh binary thresholding
    if sharpness < 300.0:
        blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
        gray = cv2.addWeighted(gray, 1.45, blurred, -0.45, 0)

    preprocessed_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return preprocessed_rgb, base_rgb


def reconstruct_lines_from_ocr_results(ocr_results):
    """
    Convert EasyOCR detail=1 output ([bbox, text, conf], ...) into spatially
    ordered visual lines (top-to-bottom rows, left-to-right columns), plus
    mean OCR confidence.
    """
    if not ocr_results:
        return [], 0.0

    # If caller passed simple strings (detail=0 fallback), return cleanly
    if isinstance(ocr_results[0], str):
        lines = [s.strip() for s in ocr_results if s and s.strip()]
        return lines, (0.75 if lines else 0.0)

    tokens = []
    confs = []
    box_angles = []
    for entry in ocr_results:
        if not entry or len(entry) < 3:
            continue
        bbox, text, conf = entry[0], entry[1], entry[2]
        text_clean = str(text).strip()
        if not text_clean:
            continue
        try:
            xs = [float(pt[0]) for pt in bbox]
            ys = [float(pt[1]) for pt in bbox]
            left_mid = ((bbox[0][0] + bbox[3][0]) / 2.0, (bbox[0][1] + bbox[3][1]) / 2.0)
            right_mid = ((bbox[1][0] + bbox[2][0]) / 2.0, (bbox[1][1] + bbox[2][1]) / 2.0)
        except Exception:
            continue
        conf_val = float(conf) if conf is not None else 0.0
        if conf_val < 0.05 and len(text_clean) <= 1:
            continue
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        width = max(1.0, x_max - x_min)
        height = max(8.0, y_max - y_min)
        if width >= max(45.0, 2.5 * height):
            dx = right_mid[0] - left_mid[0]
            dy = right_mid[1] - left_mid[1]
            if dx > 10.0:
                ang = float(np.arctan2(dy, dx))
                if abs(np.degrees(ang)) <= 20.0:
                    box_angles.append(ang)
        tokens.append({
            "text": text_clean,
            "conf": conf_val,
            "x_min": x_min,
            "x_max": x_max,
            "x_center": (x_min + x_max) / 2.0,
            "y_min": y_min,
            "y_max": y_max,
            "y_center": (y_min + y_max) / 2.0,
            "height": height,
        })
        confs.append(conf_val)

    if not tokens:
        return [], 0.0

    # Tilt-compensate box coordinates so skewed multi-column rows align cleanly
    theta = 0.0
    if len(box_angles) >= 2:
        med_theta = float(np.median(box_angles))
        if abs(np.degrees(med_theta)) >= 0.8:
            theta = med_theta
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    for tok in tokens:
        tok["x_rot"] = tok["x_center"] * cos_t + tok["y_center"] * sin_t
        tok["y_rot"] = -tok["x_center"] * sin_t + tok["y_center"] * cos_t
        tok["x_min_rot"] = tok["x_rot"] - (tok["x_max"] - tok["x_min"]) / 2.0
        tok["x_max_rot"] = tok["x_rot"] + (tok["x_max"] - tok["x_min"]) / 2.0

    # Sort top-to-bottom, then left-to-right in deskewed frame
    tokens.sort(key=lambda t: (t["y_rot"], t["x_min_rot"]))

    rows = []
    for tok in tokens:
        placed = False
        best_row = None
        best_dist = float("inf")
        for row in rows:
            row_h = float(np.median([t["height"] for t in row]))
            row_y = float(np.median([t["y_rot"] for t in row]))
            tol = max(10.0, 0.55 * min(tok["height"], row_h))
            dist = abs(tok["y_rot"] - row_y)
            if dist <= tol and dist < best_dist:
                best_dist = dist
                best_row = row
        if best_row is not None:
            best_row.append(tok)
            placed = True
        if not placed:
            rows.append([tok])

    # Order rows top-to-bottom
    rows.sort(key=lambda r: float(np.median([t["y_rot"] for t in r])))

    reconstructed = []
    for row in rows:
        row.sort(key=lambda t: t["x_min_rot"])
        parts = [row[0]["text"]]
        for prev, curr in zip(row, row[1:]):
            gap = curr["x_min_rot"] - prev["x_max_rot"]
            # Large column gap gets double-space delimiter to preserve multi-column boundaries
            sep = "  " if gap > max(14.0, 0.85 * curr["height"]) else " "
            parts.append(sep + curr["text"])
        line_str = "".join(parts).strip()
        if line_str:
            reconstructed.append(line_str)

    mean_conf = float(np.mean(confs)) if confs else 0.0
    return reconstructed, mean_conf


def detect_currency(text_lines):
    """
    Detect the currency used in receipt text lines (INR, USD, EUR, GBP).
    Returns:
        (currency_code: str, currency_symbol: str, currency_detected: bool)
    If no currency is found or multiple conflicting currencies are detected,
    returns (best_or_INR, symbol, False) indicating ambiguity requiring confirmation.
    """
    scores = {"INR": 0, "USD": 0, "EUR": 0, "GBP": 0}

    for line in text_lines:
        if is_watermark_or_noise(line):
            continue
        line_clean = line.strip()
        for code, config in CURRENCY_CONFIG.items():
            for pat in config["patterns"]:
                matches = re.findall(pat, line_clean, re.IGNORECASE)
                scores[code] += len(matches)

    detected = {k: v for k, v in scores.items() if v > 0}
    if not detected:
        return ("INR", "₹", False)

    if len(detected) == 1:
        code = list(detected.keys())[0]
        return (code, CURRENCY_SYMBOLS[code], True)

    best_code = max(detected.items(), key=lambda x: x[1])[0]
    return (best_code, CURRENCY_SYMBOLS[best_code], False)


def get_ocr_reader():
    """Get or initialize the thread-safe cached EasyOCR reader."""
    global _READER
    if _READER is None:
        with _READER_LOCK:
            if _READER is None:
                craft_path = os.path.join(MODELS_DIR, "craft_mlt_25k.pth")
                eng_path = os.path.join(MODELS_DIR, "english_g2.pth")
                weights_cached = os.path.exists(craft_path) and os.path.exists(eng_path)
                _READER = easyocr.Reader(
                    ["en"],
                    gpu=False,
                    model_storage_directory=MODELS_DIR,
                    user_network_directory=MODELS_DIR,
                    download_enabled=not weights_cached
                )
    return _READER


def is_watermark_or_noise(text: str) -> bool:
    """
    Check if a detected line is an image watermark, stock photo label,
    URL, image ID, or visual noise.
    """
    text_clean = text.strip()
    if len(text_clean) <= 1:
        return True
    if re.match(r"^[=\-_*#|~:.\s/\\]+$", text_clean):
        return True
    text_lower = text_clean.lower()
    for pat in WATERMARK_PATTERNS:
        if re.search(pat, text_lower):
            return True
    return False


def is_metadata_or_contact_line(text: str) -> bool:
    """
    Detect address lines, phone/contact lines, GSTIN/PAN/FSSAI/DL numbers,
    customer/student/patient/account labels, or utility meter metadata so they
    are not misidentified as merchants or purchased items.
    """
    lower = text.strip().lower()
    if not lower:
        return True

    # GSTIN / tax ID / license / student / account / utility metadata numbers
    if re.search(r"\b[0-9]{2}[a-z]{5}[0-9]{4}[a-z][1-9a-z]z[0-9a-z]\b", lower):
        return True
    tax_id_kws = [
        "gstin", "gst no", "tin no", "cin no", "fssai", "dl no", "pan no",
        "vat no", "reg no", "vehicle", "account id", "account no", "acct no",
        "consumer id", "consumer no", "consumer name", "student name", "patient name",
        "customer name", "usn", "roll no", "receipt no", "invoice no", "bill no",
        "meter no", "meter reading", "units consumed", "sanctioned load", "rr no", "folio",
        "batch no", "hsn", "sac"
    ]
    if _has_keyword(lower, tax_id_kws):
        return True

    # Phone / email / contact
    contact_kws = ["tel", "phone", "ph", "mob", "mobile", "fax", "helpline", "toll free", "email"]
    if _has_keyword(lower, contact_kws) or "@" in lower:
        return True
    if re.search(r"(?:\+91[\s\-]?)?\b[6-9]\d{9}\b", lower) or re.search(r"\b0\d{2,4}[\-\s]\d{6,8}\b", lower):
        return True

    # Street addresses & Indian/city pincodes
    address_kws = [
        "road", "rd", "street", "st", "lane", "ln", "avenue", "ave",
        "sector", "phase", "floor", "flr", "highway", "cross", "main road",
        "nagar", "colony", "layout", "circle", "indiranagar", "church street",
        "residency road", "near", "opp", "pincode", "pin", "zip", "bengaluru",
        "bangalore", "mumbai", "delhi", "chennai", "hyderabad", "kolkata", "pune", "nh-48"
    ]
    if _has_keyword(lower, address_kws):
        return True
    if re.search(r"(?:^|[,\-\s])[1-9]\d{5}(?:$|\s)", lower) and ("," in lower or "-" in lower):
        return True

    return False


def parse_description_with_status(text_lines):
    """
    Heuristically extract the merchant or business name from top receipt lines,
    avoiding watermarks, pure document titles ('TAX INVOICE', 'COLLEGE FEE RECEIPT'),
    addresses, phone numbers, account/student IDs, GST numbers, dates, and price lines.
    Preserves organization names that include 'BILL' (e.g. 'BESCOM ELECTRICITY BILL').

    Returns:
        (merchant_name: str, merchant_detected: bool)
    """
    cleaned = [l.strip() for l in text_lines if l and not is_watermark_or_noise(l)]

    pure_doc_titles = {
        "tax invoice", "cash receipt", "sales slip", "retail invoice", "bill of supply",
        "cash memo", "college fee receipt", "fee receipt", "duplicate copy",
        "customer copy", "merchant copy", "store copy", "original copy", "original",
        "welcome", "thank you", "thank you visit again", "visit again", "bill",
        "invoice", "receipt", "duplicate"
    }
    meta_ignore_words = [
        "gstin", "tel", "phone", "date", "time", "order", "table", "cashier",
        "terminal", "reg", "trans", "subtotal", "total", "balance", "printed",
        "item", "qty", "rate", "amount", "payment"
    ]

    price_like_re = re.compile(r"(?:rs\.?|inr|₹|\$|€|£)?\s*-?\d+(?:,\d{2,3})*\.\d{1,2}\s*$", re.IGNORECASE)
    date_like_re = re.compile(r"\b\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}\b")

    candidates = []
    for line in cleaned[:10]:
        clean = line.strip()
        lower = re.sub(r"[^a-z0-9\s]", " ", clean.lower()).strip()
        lower = re.sub(r"\s+", " ", lower)
        alpha_count = sum(1 for ch in clean if ch.isalpha())
        if len(clean) <= 2 or alpha_count < 3:
            continue
        if clean.replace(".", "").replace(",", "").replace("-", "").isnumeric():
            continue
        if lower in pure_doc_titles:
            continue
        if _has_keyword(clean.lower(), meta_ignore_words):
            continue
        if is_metadata_or_contact_line(clean):
            continue
        if date_like_re.search(clean):
            continue
        if price_like_re.search(clean) and len(clean.split()) >= 2:
            continue
        candidates.append(clean)

    if not candidates:
        return "Receipt Expense", False

    primary = candidates[0]
    if len(candidates) > 1:
        second = candidates[1]
        if re.search(r"\bstore\b|#\s*[0-9]+|\bbranch\b|\bshop\b", second.lower()):
            return f"{primary} - {second}", True

    return primary, True


def parse_description(text_lines):
    """Return merchant or business heading string (preserves backward compatibility)."""
    merchant, _ = parse_description_with_status(text_lines)
    return merchant


def _normalize_amount_token(raw_num: str):
    """Normalize OCR-spaced numbers like '1, 250.00' or '52 . 79' into float."""
    if not raw_num:
        return None
    s = re.sub(r"\s+", "", raw_num)
    # Handle European/OCR decimal comma when trailing 2 digits follow single comma without dot (e.g. '597,50')
    if "," in s and "." not in s and re.match(r"^\d+,\d{2}$", s):
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        val = float(s)
        return val if val >= 0 else None
    except Exception:
        return None


def parse_amount_with_status(text_lines):
    """
    Extract the final payable receipt total amount.

    Returns:
        (amount: float, amount_detected: bool)

    Prioritizes explicit final-payable anchors (GRAND TOTAL, NET PAYABLE, NET AMOUNT,
    BILL AMOUNT, TOTAL FEE PAID, PAYABLE AMOUNT, AMOUNT PAID, TOTAL AMOUNT, TOTAL)
    over line items, subtotals, tax breakdowns (CGST Total, Total Tax), discounts,
    cash tendered, change, and 0.00 balance due. Never blindly picks the largest number.
    """
    lines = [l.strip() for l in text_lines if l and l.strip() and not is_watermark_or_noise(l)]

    final_total_keywords = [
        "grand total", "net payable", "net amount", "total payable", "payable amount",
        "amount payable", "final total", "final amount", "bill amount", "invoice total",
        "total amount", "total fee paid", "total fee", "you pay", "total (incl", "total incl"
    ]
    standard_total_keywords = [
        "total due", "total", "total sale", "sale amount", "net amt", "amount"
    ]
    paid_keywords = ["amount paid", "paid amount", "paid via"]
    subtotal_keywords = ["subtotal", "sub total", "sub-total"]
    balance_keywords = ["balance due", "balance"]
    non_payable_total_modifiers = [
        "total items", "total qty", "total quantity", "total units", "total kwh",
        "total weight", "total litres", "total liters", "total kms",
        "total discount", "total savings", "total tax", "tax total",
        "total gst", "gst total", "total mrp", "taxable total",
        "cgst", "sgst", "igst", "ugst", "tax amount", "gst amount",
        "discount amount", "saved amount", "tendered amount", "change amount"
    ]
    hard_exclude_keywords = [
        "cash tendered", "tendered", "cash received", "cash given", "cash paid",
        "change", "change due", "discount", "member discount",
        "savings", "you saved", "cashback", "rate/ltr", "rate", "volume", "units consumed",
        "meter reading", "meter no", "account id", "order", "table", "phone", "tel",
        "time", "date", "pin", "postal", "qty", "gstin", "usn"
    ]
    pure_tax_keywords = ["cgst", "sgst", "igst", "ugst", "vat", "gst", "tax", "service charge", "cess"]

    # Matches 1,250.00 | 1,25,000.00 | 52 . 79 | 52.79 (optional trailing /-)
    num_pattern = r"(?:[0-9]{1,3}(?:\s*,\s*[0-9]{2,3})+|[0-9]{1,6})\s*\.\s*[0-9]{1,2}"
    complete_decimal_re = re.compile(
        rf"(?:rs\.?|inr|₹|\$|S|€|£)?\s*({num_pattern})(?:/-)?(?:\s|$|[A-Za-z])",
        re.IGNORECASE,
    )
    space_decimal_re = re.compile(
        r"(?:rs\.?|inr|₹|\$|S|€|£)[._\s]*([0-9]{1,3}(?:,[0-9]{2,3})+|[0-9]{1,6})\s+([0-9]{2})(?:/-)?\s*$",
        re.IGNORECASE,
    )
    currency_or_end_int_re = re.compile(
        r"(?:rs\.?|inr|₹|\$|€|£)\s*([0-9]{1,3}(?:\s*,\s*[0-9]{2,3})+|[0-9]{1,6})(?:\s*/-|\b)",
        re.IGNORECASE,
    )
    trailing_int_re = re.compile(r"([0-9]{1,3}(?:,[0-9]{2,3})+|[0-9]{1,6})(?:\s*/-)?\s*$")
    cents_re = re.compile(r"^\.?\s*([0-9]{2})$")
    bare_int_re = re.compile(r"^([0-9]{1,6})$")

    candidates = []

    for i, line in enumerate(lines):
        line_lower = line.lower()

        is_tax_summary_only = _has_keyword(
            line_lower,
            ["total tax", "tax total", "total gst", "gst total", "taxable", "cgst", "sgst", "igst", "vat"],
        ) and not ("incl" in line_lower)

        is_final_total = (
            _has_keyword(line_lower, final_total_keywords)
            or ("total" in line_lower and ("incl" in line_lower or "including" in line_lower))
        ) and not is_tax_summary_only

        is_subtotal = _has_keyword(line_lower, subtotal_keywords)
        is_balance = _has_keyword(line_lower, balance_keywords)
        is_cash_or_change = _has_keyword(line_lower, ["cash", "cash paid", "tendered", "change"])

        is_std_total = (
            _has_keyword(line_lower, standard_total_keywords)
            and not is_subtotal
            and not is_balance
            and not is_tax_summary_only
            and not is_cash_or_change
            and not _has_keyword(line_lower, non_payable_total_modifiers)
        )
        is_paid_line = (
            _has_keyword(line_lower, paid_keywords)
            and not is_cash_or_change
            and not is_balance
        )
        is_any_total = is_final_total or is_std_total or is_paid_line

        if _has_keyword(line_lower, hard_exclude_keywords) and not is_final_total:
            continue
        if _has_keyword(line_lower, pure_tax_keywords) and not is_any_total:
            continue
        if is_cash_or_change:
            continue

        # Reject obvious negative numbers like -500.00
        if re.search(r"-\s*(?:rs\.?|inr|₹|\$|€|£)?\s*\d", line_lower) and not is_any_total:
            continue

        prio = (
            14 if is_final_total else
            (11 if is_std_total else
             (9 if is_paid_line else
              (7 if is_balance else (4 if is_subtotal else 2))))
        )

        # 1. Decimal matches on same line (or dropped decimal dot on total lines like 'Rs . 285 00')
        dec_matches = complete_decimal_re.findall(line)
        if dec_matches:
            val = _normalize_amount_token(dec_matches[-1])
            if val is not None and (val > 0 or not is_balance):
                if not (is_balance and val == 0.0):
                    candidates.append({"val": val, "prio": prio, "idx": i})
        elif is_any_total:
            sp_dec = space_decimal_re.search(line)
            if sp_dec:
                int_clean = re.sub(r"[,\s]", "", sp_dec.group(1))
                val = float(f"{int_clean}.{sp_dec.group(2)}")
                if val > 0:
                    candidates.append({"val": val, "prio": prio, "idx": i})
                    dec_matches = [str(val)]

        # 2. Integer matches on explicit total lines (e.g. 'BILL AMOUNT Rs 345', 'TOTAL FEE Rs. 25,000/-')
        if is_any_total and not dec_matches:
            int_matches = currency_or_end_int_re.findall(line) or trailing_int_re.findall(line)
            consumed_split = False
            if int_matches and i + 1 < len(lines):
                next1 = lines[i + 1].strip()
                cents_m = cents_re.findall(next1)
                if cents_m:
                    int_clean = re.sub(r"[,\s]", "", int_matches[-1])
                    val = float(f"{int_clean}.{cents_m[0]}")
                    if val > 0:
                        candidates.append({"val": val, "prio": prio, "idx": i + 1})
                        consumed_split = True

            if not consumed_split and int_matches:
                val = _normalize_amount_token(int_matches[-1])
                if val is not None and val > 0:
                    candidates.append({"val": val, "prio": prio, "idx": i})

            if not int_matches and i + 1 < len(lines):
                next1 = lines[i + 1].strip()
                next1_dec = complete_decimal_re.findall(next1)
                if next1_dec:
                    val = _normalize_amount_token(next1_dec[-1])
                    if val is not None and val > 0:
                        candidates.append({"val": val, "prio": prio, "idx": i + 1})
                elif i + 2 < len(lines):
                    next2 = lines[i + 2].strip()
                    n1_int = currency_or_end_int_re.findall(next1) or bare_int_re.findall(next1)
                    n2_cents = cents_re.findall(next2)
                    if n1_int and n2_cents:
                        int_clean = re.sub(r"[,\s]", "", n1_int[-1])
                        val = float(f"{int_clean}.{n2_cents[0]}")
                        if val > 0:
                            candidates.append({"val": val, "prio": prio, "idx": i + 2})
                    elif n1_int:
                        val = _normalize_amount_token(n1_int[-1])
                        if val is not None and val > 0:
                            candidates.append({"val": val, "prio": prio, "idx": i + 1})

    positive_candidates = [c for c in candidates if c["val"] > 0]
    if not positive_candidates:
        return 0.0, False

    positive_candidates.sort(key=lambda x: (x["prio"], x["idx"]), reverse=True)
    best = positive_candidates[0]
    # Do not blindly guess an item price or subtotal when zero total-anchored keywords matched
    if best["prio"] < 7:
        return 0.0, False
    return float(best["val"]), True


def parse_amount(text_lines):
    """Return extracted total amount float (0.0 if none found; preserves backward compatibility)."""
    amount, _ = parse_amount_with_status(text_lines)
    return amount


def parse_date_detailed(text_lines, currency_hint=None):
    """
    Extract receipt transaction date across common numeric and named-month formats,
    handling 1-digit days/months and 2-digit years. Distinguishes bill/transaction dates
    from print/expiry dates, and flags ambiguous DD/MM vs MM/DD dates.

    Returns:
        (date_iso: str or None, date_detected: bool, date_uncertain: bool)
    """
    current_max_year = datetime.date.today().year + 2
    prefer_mmdd = (currency_hint == "USD")

    month_pat = (
        r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    )

    candidates = []

    for idx, line in enumerate(text_lines):
        if not line or is_watermark_or_noise(line):
            continue
        lower = line.lower()

        # Strip inline timestamps like 'Time: 09:15:40' or 'Time: 09.15.40' so they aren't parsed as dates
        line_for_date = re.sub(
            r"\btime\s*[:.\-]?\s*\d{1,2}\s*[:.]\s*\d{2}(?:\s*[:.]\s*\d{2})?",
            " ",
            line,
            flags=re.IGNORECASE,
        )

        if _has_keyword(lower, ["due date", "last date", "pay before", "printed", "print date", "reprint", "generated", "exp", "expiry", "mfg", "valid upto"]):
            prio = 1
        elif _has_keyword(lower, ["bill date", "invoice date", "inv date", "fee date", "payment date", "receipt date", "txn date", "trans date", "transaction date", "order date", "date"]):
            prio = 3
        else:
            prio = 2

        # 1. Named month: DD Mon YYYY / DDth Mon YY
        m_dmy = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[\s\-/]+{month_pat}[,\s\-/]+(\d{{2,4}})\b", line_for_date, re.IGNORECASE)
        if m_dmy:
            day = int(m_dmy.group(1))
            mon = _MONTH_MAP.get(m_dmy.group(2).lower()[:3], 0)
            yr_raw = int(m_dmy.group(3))
            yr = (2000 + yr_raw) if (yr_raw < 100 and 15 <= yr_raw <= 35) else yr_raw
            if 2015 <= yr <= current_max_year and 1 <= mon <= 12 and 1 <= day <= 31:
                try:
                    dt = datetime.date(yr, mon, day)
                    candidates.append({"date": dt.strftime("%Y-%m-%d"), "prio": prio, "idx": idx, "uncertain": False})
                    continue
                except ValueError:
                    pass

        # 2. Named month: Mon DD, YYYY / Mon DD YY
        m_mdy = re.search(rf"\b{month_pat}[\s\-/]+(\d{{1,2}})(?:st|nd|rd|th)?[,\s\-/]+(\d{{2,4}})\b", line_for_date, re.IGNORECASE)
        if m_mdy:
            mon = _MONTH_MAP.get(m_mdy.group(1).lower()[:3], 0)
            day = int(m_mdy.group(2))
            yr_raw = int(m_mdy.group(3))
            yr = (2000 + yr_raw) if (yr_raw < 100 and 15 <= yr_raw <= 35) else yr_raw
            if 2015 <= yr <= current_max_year and 1 <= mon <= 12 and 1 <= day <= 31:
                try:
                    dt = datetime.date(yr, mon, day)
                    candidates.append({"date": dt.strftime("%Y-%m-%d"), "prio": prio, "idx": idx, "uncertain": False})
                    continue
                except ValueError:
                    pass

        # 3. ISO YYYY-MM-DD (supports 1-digit M/D and spaces around separators)
        m_iso = re.search(r"\b(20\d{2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})\b", line_for_date)
        if m_iso:
            yr, mon, day = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            if 2015 <= yr <= current_max_year and 1 <= mon <= 12 and 1 <= day <= 31:
                try:
                    dt = datetime.date(yr, mon, day)
                    candidates.append({"date": dt.strftime("%Y-%m-%d"), "prio": prio, "idx": idx, "uncertain": False})
                    continue
                except ValueError:
                    pass

        # 4. Numeric DD/MM/YY(YY) or MM/DD/YY(YY)
        m_num = re.search(r"\b(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{2,4})\b", line_for_date)
        if m_num:
            p1, p2, yr_raw = int(m_num.group(1)), int(m_num.group(2)), int(m_num.group(3))
            yr = (2000 + yr_raw) if (yr_raw < 100 and 15 <= yr_raw <= 35) else yr_raw
            if 2015 <= yr <= current_max_year:
                dmy_ok = (1 <= p2 <= 12 and 1 <= p1 <= 31)
                mdy_ok = (1 <= p1 <= 12 and 1 <= p2 <= 31)
                uncertain = (dmy_ok and mdy_ok and p1 != p2)

                chosen = None
                if prefer_mmdd and mdy_ok:
                    chosen = (yr, p1, p2)
                elif dmy_ok:
                    chosen = (yr, p2, p1)
                elif mdy_ok:
                    chosen = (yr, p1, p2)

                if chosen:
                    try:
                        dt = datetime.date(*chosen)
                        candidates.append({"date": dt.strftime("%Y-%m-%d"), "prio": prio, "idx": idx, "uncertain": uncertain})
                        continue
                    except ValueError:
                        pass

    if not candidates:
        return None, False, False

    candidates.sort(key=lambda c: (c["prio"], -c["idx"]), reverse=True)
    best = candidates[0]
    return best["date"], True, best["uncertain"]


def parse_date(text_lines, currency_hint=None):
    """Return (date_iso_string or None, date_detected: bool) (preserves backward compatibility)."""
    dt_str, detected, _ = parse_date_detailed(text_lines, currency_hint=currency_hint)
    return dt_str, detected


def is_line_item_description(text: str, exclude_keywords: list) -> bool:
    """
    Check if text represents a valid product/item description using word boundaries.
    """
    clean = re.sub(r"[^A-Za-z0-9]", "", text)
    if len(clean) < 2:
        return False
    if clean.isnumeric():
        return False
    if clean.lower() in CURRENCY_WORDS:
        return False
    if is_metadata_or_contact_line(text):
        return False
    lower = text.lower()
    if _has_keyword(lower, exclude_keywords):
        return False
    # Exclude lines dominated by a date stamp
    if re.search(r"\b\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}\b", lower):
        return False
    return True


def _clean_item_description(raw_desc: str) -> str:
    """Strip trailing punctuation, stray currency tokens, and qty/rate columns."""
    desc = raw_desc.strip().rstrip(" _-:.$₹€£@")
    # Strip trailing multi-column 'Qty Rate' numbers (e.g. 'Rava Idli  2  70.00' or '3 x 45.00')
    desc = re.sub(r"\s+\d+\s*[xX@]\s*\d+(?:\.\d{1,2})?$", "", desc).strip()
    desc = re.sub(r"\s{2,}\d+(?:\.\d{1,2})?(?:\s+\d+(?:\.\d{1,2})?)*$", "", desc).strip()
    # Strip stray trailing currency labels left when OCR turns 'Rs.' into 'Rs _'
    desc = re.sub(r"(?:^|\s+)(?:rs\.?|inr)\s*$", "", desc, flags=re.IGNORECASE).strip()
    return desc.rstrip(" _-:.$₹€£@")


def parse_line_items(text_lines):
    """
    Extract individual purchased line items and prices.
    Uses word-boundary keyword exclusions so legitimate items like 'Vegetables',
    'Cashew', and 'Regular Milk' are preserved while totals, tax summaries,
    discounts, fuel rate/volume metadata, and payment lines are excluded.
    Supports commas (1,299.00), integers (Rs 45), '/-' suffixes (Rs. 22,500/-),
    multi-column lines, and adjacent split lines.
    """
    exclude_item_keywords = [
        "total", "subtotal", "sub total", "sub-total", "grand total", "net amount",
        "net payable", "bill amount", "invoice total", "amount due", "amount paid",
        "payable amount", "amount payable", "total fee", "total fee paid", "amount",
        "paid via", "paid amount", "cash paid", "tax", "gst", "cgst", "sgst", "igst", "ugst",
        "vat", "cess", "taxable", "cash", "change", "tendered", "balance", "balance due",
        "service charge", "discount", "member discount", "savings", "you saved",
        "coupon", "round off", "rounding", "mrp total", "order", "invoice",
        "bill no", "bill date", "printed", "date", "time", "table", "tel", "phone",
        "mobile", "cashier", "terminal", "reg", "trans", "payment", "upi", "gpay",
        "paytm", "phonepe", "visa", "mastercard", "card", "debit", "credit", "auth",
        "merchant", "thank you", "visit again", "customer copy", "store copy",
        "gstin", "fssai", "dl no", "vehicle", "rate/ltr", "rate", "volume", "density",
        "meter reading", "units consumed", "due date", "account id", "usn"
    ]

    items = []
    amt_pat = r"((?:[0-9]{1,3}(?:,[0-9]{2,3})+|[0-9]{1,5})(?:\s*\.\s*[0-9]{1,2})?)"

    # Pattern 1: Single line with currency symbol/code (supports decimals, integers, or '/-')
    price_with_curr_re = re.compile(
        rf"^(.*?)(?:[@:]|\s*)?(?:rs\.?|inr|₹|\$|€|£)\s*{amt_pat}(?:/-|\s*[A-Za-z])?\s*$",
        re.IGNORECASE
    )
    # Pattern 2: Single line plain decimal or column-separated '/-' integer (also '$ -> S')
    dec_pat = r"((?:[0-9]{1,3}(?:,[0-9]{2,3})+|[0-9]{1,5})\s*\.\s*[0-9]{1,2})"
    price_plain_re = re.compile(
        rf"^(.*?)[\s@\-]+(?:S(?=[0-9]))?{dec_pat}(?:/-|\s*[A-Za-z])?\s*$",
        re.IGNORECASE
    )
    price_slash_int_re = re.compile(
        r"^(.*?)\s{2,}([0-9]{1,3}(?:,[0-9]{2,3})+|[0-9]{1,5})\s*/-\s*$"
    )
    # Pattern 3: Price only on adjacent line
    price_only_re = re.compile(
        rf"^(?:rs\.?|inr|₹|\$|€|£)?\s*{dec_pat}(?:/-|\s*[A-Za-z])?\s*$",
        re.IGNORECASE
    )
    price_curr_only_int_re = re.compile(
        r"^(?:rs\.?|inr|₹|\$|€|£)\s*([0-9]{1,3}(?:,[0-9]{2,3})+|[0-9]{1,5})\s*(?:/-)?\s*$",
        re.IGNORECASE
    )

    i = 0
    while i < len(text_lines):
        line = text_lines[i].strip()
        if not line or is_watermark_or_noise(line):
            i += 1
            continue

        lower = line.lower()
        if _has_keyword(lower, exclude_item_keywords) or is_metadata_or_contact_line(line):
            i += 1
            continue

        # Ignore negative discount lines (e.g. '-300.00')
        if re.search(r"-\s*(?:rs\.?|inr|₹|\$|€|£)?\s*\d+(?:\.\d+)?\s*$", line):
            i += 1
            continue

        # Option A: Single line with currency indicator
        m1 = price_with_curr_re.match(line)
        if m1 and is_line_item_description(m1.group(1), exclude_item_keywords):
            val = _normalize_amount_token(m1.group(2))
            desc = _clean_item_description(m1.group(1))
            if val is not None and val > 0 and desc:
                items.append({"item": desc, "price": val})
                i += 1
                continue

        # Option B: Single line plain decimal or column-separated '/-' integer
        m2 = price_plain_re.match(line) or price_slash_int_re.match(line)
        if m2 and is_line_item_description(m2.group(1), exclude_item_keywords):
            val = _normalize_amount_token(m2.group(2))
            desc = _clean_item_description(m2.group(1))
            if val is not None and val > 0 and desc:
                items.append({"item": desc, "price": val})
                i += 1
                continue

        # Option C: Multi-line split extraction (skip obvious header/store lines)
        if (
            is_line_item_description(line, exclude_item_keywords)
            and not re.search(r"\bstore\b|#\s*[0-9]+|\bbranch\b", lower)
        ):
            if i + 1 < len(text_lines):
                n1 = text_lines[i + 1].strip()
                m_p1 = price_only_re.match(n1) or price_curr_only_int_re.match(n1)
                if m_p1 and not _has_keyword(n1.lower(), exclude_item_keywords):
                    val = _normalize_amount_token(m_p1.group(1))
                    desc = _clean_item_description(line)
                    if val is not None and val > 0 and desc:
                        items.append({"item": desc, "price": val})
                        i += 2
                        continue

                if (
                    i + 2 < len(text_lines)
                    and is_line_item_description(n1, exclude_item_keywords)
                    and not re.search(r"\bstore\b|#\s*[0-9]+|\bbranch\b", n1.lower())
                ):
                    n2 = text_lines[i + 2].strip()
                    m_p2 = price_only_re.match(n2) or price_curr_only_int_re.match(n2)
                    if m_p2 and not _has_keyword(n2.lower(), exclude_item_keywords):
                        val = _normalize_amount_token(m_p2.group(1))
                        desc = _clean_item_description(f"{line} {n1}")
                        if val is not None and val > 0 and desc:
                            items.append({"item": desc, "price": val})
                            i += 3
                            continue

        i += 1

    return items


def process_receipt_image(image_input):
    """
    Execute real EasyOCR text extraction on a receipt image (with preprocessing and
    spatial line reconstruction) and parse structured expense fields.

    Returns dict with raw_text, lines, amount, amount_detected, currency,
    currency_symbol, currency_detected, date, date_detected, date_uncertain,
    description, merchant_detected, line_items, suggested_category,
    category_confidence, ocr_confidence, fields_needing_review, processing_time_sec.
    """
    t0 = time.perf_counter()
    reader = get_ocr_reader()
    preprocessed_rgb, base_rgb = preprocess_receipt_image(image_input)

    results = reader.readtext(preprocessed_rgb, detail=1)
    clean_lines, ocr_conf = reconstruct_lines_from_ocr_results(results)

    # Fallback check: only run second pass if preprocessing produced very sparse text
    if len(clean_lines) < 3 and preprocessed_rgb.shape != base_rgb.shape:
        raw_results = reader.readtext(base_rgb, detail=1)
        raw_lines, raw_conf = reconstruct_lines_from_ocr_results(raw_results)
        if len(raw_lines) > len(clean_lines):
            clean_lines, ocr_conf = raw_lines, raw_conf

    raw_text = "\n".join(clean_lines)

    currency_code, currency_symbol, currency_detected = detect_currency(clean_lines)
    parsed_amount, amount_detected = parse_amount_with_status(clean_lines)
    parsed_date, date_detected, date_uncertain = parse_date_detailed(
        clean_lines, currency_hint=currency_code if currency_detected else None
    )
    parsed_desc, merchant_detected = parse_description_with_status(clean_lines)
    line_items = parse_line_items(clean_lines)

    # Predict category using merchant name and detected line items
    items_snippet = " ".join(item["item"] for item in line_items[:6])
    cat_query = f"{parsed_desc} {items_snippet}".strip() or " ".join(clean_lines[:6])
    suggested_cat, confidence, _ = predict_category(cat_query)

    fields_needing_review = []
    if not amount_detected or parsed_amount <= 0:
        fields_needing_review.append("Total Amount")
    if not merchant_detected:
        fields_needing_review.append("Merchant / Description")
    if not date_detected:
        fields_needing_review.append("Expense Date")
    elif date_uncertain:
        fields_needing_review.append("Date Format (DD/MM vs MM/DD)")
    if not currency_detected:
        fields_needing_review.append("Currency")

    elapsed = round(time.perf_counter() - t0, 3)

    return {
        "raw_text": raw_text,
        "lines": clean_lines,
        "amount": parsed_amount,
        "amount_detected": amount_detected,
        "currency": currency_code,
        "currency_symbol": currency_symbol,
        "currency_detected": currency_detected,
        "date": parsed_date,
        "date_detected": date_detected,
        "date_uncertain": date_uncertain,
        "description": parsed_desc,
        "merchant_detected": merchant_detected,
        "line_items": line_items,
        "suggested_category": suggested_cat,
        "category_confidence": confidence,
        "ocr_confidence": ocr_conf,
        "fields_needing_review": fields_needing_review,
        "processing_time_sec": elapsed,
    }

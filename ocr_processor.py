"""
ocr_processor.py - Real Receipt OCR Text Extraction for FinSmart AI
Uses EasyOCR to extract real text from uploaded receipt images,
followed by regex heuristics to parse amount, date, merchant/description, and line items.
Includes watermark/noise rejection and adjacent amount fragment combination.
No fake results - authentic OCR extraction designed for VTU CSE Mini Project.
"""

import os
import re
import datetime
import numpy as np
from PIL import Image
import easyocr
from ml_classifier import predict_category

# Directory storing cached EasyOCR model weights within the project
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "easyocr")
os.makedirs(MODELS_DIR, exist_ok=True)

# Cache the EasyOCR reader instance globally to avoid re-initializing weights on every call
_READER = None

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
        "patterns": [r"₹", r"\brs\.?\b", r"\binr\b", r"\brupees?\b"]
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


def detect_currency(text_lines):
    """
    Detect the currency used in receipt text lines (INR, USD, EUR, GBP).
    Returns:
        (currency_code: str, currency_symbol: str, currency_detected: bool)
    If no currency is found or multiple conflicting currencies are detected,
    returns ('INR', '₹', False) indicating ambiguity that requires user confirmation.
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
        # No clear currency symbol detected - default to INR but flag as unconfirmed
        return ("INR", "₹", False)

    if len(detected) == 1:
        code = list(detected.keys())[0]
        return (code, CURRENCY_SYMBOLS[code], True)

    # Conflicting currencies found across lines - mark as ambiguous
    best_code = max(detected.items(), key=lambda x: x[1])[0]
    return (best_code, CURRENCY_SYMBOLS[best_code], False)


def get_ocr_reader():
    """Get or initialize the cached EasyOCR reader."""
    global _READER
    if _READER is None:
        _READER = easyocr.Reader(
            ["en"],
            gpu=False,
            model_storage_directory=MODELS_DIR,
            user_network_directory=MODELS_DIR,
            download_enabled=False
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
    if re.match(r"^[=\-_*#|~:.\s]+$", text_clean):
        return True
    text_lower = text_clean.lower()
    for pat in WATERMARK_PATTERNS:
        if re.search(pat, text_lower):
            return True
    return False


def parse_description(text_lines):
    """
    Heuristically determine merchant or business heading.
    Filters out watermarks, generic receipt meta-words, and URLs.
    Combines primary merchant name with secondary store info if present (e.g., 'SUPERMARKET - Store #123').
    """
    cleaned = [l.strip() for l in text_lines if not is_watermark_or_noise(l)]

    ignore_words = [
        "tax invoice", "cash receipt", "sales slip", "bill", "invoice", "receipt",
        "customer copy", "merchant copy", "duplicate", "welcome", "thank you",
        "visit again", "gstin", "tel", "phone", "date", "time", "order", "table",
        "cashier", "terminal", "reg", "trans", "subtotal", "total", "balance"
    ]

    candidates = []
    for line in cleaned[:8]:
        clean = line.strip()
        lower = clean.lower()
        if (
            len(clean) > 2
            and not any(ig in lower for ig in ignore_words)
            and not clean.replace(".", "").replace(",", "").isnumeric()
        ):
            candidates.append(clean)

    if not candidates:
        return "Receipt Expense"

    primary = candidates[0]
    # If the subsequent line contains store/branch info (e.g. "Store #123"), combine it
    if len(candidates) > 1:
        second = candidates[1]
        second_lower = second.lower()
        if re.search(r"\bstore\b|#\s*[0-9]+|\bbranch\b|\bshop\b", second_lower):
            return f"{primary} - {second}"

    return primary


def parse_amount(text_lines):
    """
    Extract the receipt total amount.
    Prioritizes amounts anchored to keywords (TOTAL, GRAND TOTAL, AMOUNT DUE).
    Combines adjacent amount fragments (e.g. '$52' followed by '79' -> 52.79).
    Prevents mistaking line item prices or subtotals for the total.
    """
    lines = [l.strip() for l in text_lines if l.strip() and not is_watermark_or_noise(l)]

    total_keywords = [
        "grand total", "total amount", "net amount", "balance due",
        "amount due", "total due", "total:", "total"
    ]
    subtotal_keywords = ["subtotal", "sub total", "sub-total"]
    ignore_keywords = [
        "tax", "gst", "order", "table", "phone", "tel", "time",
        "date", "pin", "postal", "change", "cash", "items", "qty", "savings"
    ]

    complete_decimal_re = re.compile(r"(?:rs\.?|inr|₹|\$|€|£)?\s*([0-9]{1,5}\.[0-9]{2})\b", re.IGNORECASE)
    currency_int_re = re.compile(r"(?:rs\.?|inr|₹|\$|€|£)\s*([0-9]{1,5})\b", re.IGNORECASE)
    cents_re = re.compile(r"^\.?([0-9]{2})$")
    bare_int_re = re.compile(r"^([0-9]{1,5})$")

    candidates = []

    for i, line in enumerate(lines):
        line_lower = line.lower()
        if any(ign in line_lower for ign in ignore_keywords):
            continue

        is_total_keyword = (
            any(kw in line_lower for kw in total_keywords)
            and not any(sk in line_lower for sk in subtotal_keywords)
        )
        is_subtotal = any(sk in line_lower for sk in subtotal_keywords)

        # 1. Check if complete decimal exists directly on this line
        dec_matches = complete_decimal_re.findall(line)
        if dec_matches:
            val = float(dec_matches[-1].replace(",", ""))
            prio = 10 if is_total_keyword else (4 if is_subtotal else 2)
            candidates.append({"val": val, "prio": prio, "idx": i})

        # 2. If line has total keyword, check adjacent lines for complete or split amounts
        if is_total_keyword:
            if i + 1 < len(lines):
                next1 = lines[i + 1].strip()
                next1_dec = complete_decimal_re.findall(next1)
                if next1_dec:
                    val = float(next1_dec[0].replace(",", ""))
                    candidates.append({"val": val, "prio": 10, "idx": i + 1})
                elif i + 2 < len(lines):
                    next2 = lines[i + 2].strip()
                    int_m = currency_int_re.findall(next1) or bare_int_re.findall(next1)
                    cents_m = cents_re.findall(next2)
                    if int_m and cents_m:
                        val = float(f"{int_m[0]}.{cents_m[0]}")
                        candidates.append({"val": val, "prio": 10, "idx": i + 2})

            # Check if current line had integer (e.g. 'TOTAL $52') and next line is cents ('79')
            curr_int = currency_int_re.findall(line)
            if curr_int and i + 1 < len(lines):
                next1 = lines[i + 1].strip()
                cents_m = cents_re.findall(next1)
                if cents_m:
                    val = float(f"{curr_int[0]}.{cents_m[0]}")
                    candidates.append({"val": val, "prio": 10, "idx": i + 1})

    if not candidates:
        return 0.0

    # Sort primarily by priority descending, then by line index descending
    candidates.sort(key=lambda x: (x["prio"], x["idx"]), reverse=True)
    return candidates[0]["val"]


def parse_date(text_lines):
    """
    Search text lines for date patterns:
    DD/MM/YYYY, YYYY-MM-DD, MM/DD/YYYY, DD Mon YYYY, Mon DD YYYY.
    Returns:
        (date_iso_string or None, date_detected: bool)
    Does NOT silently default to today's date when missing.
    """
    date_patterns = [
        # YYYY-MM-DD or YYYY/MM/DD
        (r"\b(20[2-3][0-9])[-/.](0[1-9]|1[0-2])[-/.](0[1-9]|[12][0-9]|3[01])\b", "%Y-%m-%d"),
        # DD-MM-YYYY or DD/MM/YYYY
        (r"\b(0[1-9]|[12][0-9]|3[01])[-/.](0[1-9]|1[0-2])[-/.](20[2-3][0-9])\b", "%d-%m-%Y"),
        # MM/DD/YYYY or MM-DD-YYYY
        (r"\b(0[1-9]|1[0-2])[-/.](0[1-9]|[12][0-9]|3[01])[-/.](20[2-3][0-9])\b", "%m-%d-%Y"),
        # DD-Mon-YYYY (e.g. 15 Nov 2026)
        (r"\b(0[1-9]|[12][0-9]|3[01])\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(20[2-3][0-9])\b", "%d %b %Y"),
        # Mon DD, YYYY (e.g. Nov 15, 2026)
        (r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(0[1-9]|[12][0-9]|3[01]),?\s+(20[2-3][0-9])\b", "%b %d %Y")
    ]

    for line in text_lines:
        if is_watermark_or_noise(line):
            continue
        for pattern, date_fmt in date_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                raw_match = match.group(0).replace("/", "-").replace(".", "-")
                try:
                    if date_fmt == "%d %b %Y":
                        parsed = datetime.datetime.strptime(match.group(0), "%d %b %Y")
                    elif date_fmt == "%b %d %Y":
                        clean_str = match.group(0).replace(",", "")
                        parsed = datetime.datetime.strptime(clean_str, "%b %d %Y")
                    elif date_fmt == "%d-%m-%Y":
                        parts = raw_match.split("-")
                        parsed = datetime.datetime(int(parts[2]), int(parts[1]), int(parts[0]))
                    elif date_fmt == "%m-%d-%Y":
                        parts = raw_match.split("-")
                        parsed = datetime.datetime(int(parts[2]), int(parts[0]), int(parts[1]))
                    else:
                        parts = raw_match.split("-")
                        parsed = datetime.datetime(int(parts[0]), int(parts[1]), int(parts[2]))
                    return parsed.strftime("%Y-%m-%d"), True
                except Exception:
                    continue

    return None, False


def is_line_item_description(text: str, exclude_keywords: list) -> bool:
    """
    Check if a line contains a valid product/item description.
    Ensures text is not numeric, not noise, not a bare currency word, and not an excluded receipt meta-word.
    """
    clean = re.sub(r"[^A-Za-z0-9]", "", text)
    if len(clean) < 2:
        return False
    if clean.isnumeric():
        return False
    if clean.lower() in CURRENCY_WORDS:
        return False
    lower = text.lower()
    return not any(ex in lower for ex in exclude_keywords)


def parse_line_items(text_lines):
    """
    Extract individual purchased line items and prices.
    Preserves item descriptions and prices while ignoring totals/taxes/watermarks.
    Handles imperfect spacing, attached currency symbols, and multi-line split descriptions.
    Does NOT invent missing products or prices.
    """
    exclude_item_keywords = [
        "total", "subtotal", "sub total", "sub-total", "tax", "gst", "cgst", "sgst",
        "vat", "cash", "change", "tendered", "balance", "amount due", "net amount",
        "service charge", "discount", "savings", "coupon", "round off", "order",
        "invoice", "date", "time", "table", "tel", "phone", "cashier", "terminal",
        "reg", "trans", "payment", "upi", "gpay", "paytm", "phonepe", "visa",
        "mastercard", "card", "debit", "credit", "auth", "merchant", "thank you",
        "visit again", "customer copy", "store copy"
    ]

    items = []

    # Pattern 1: Single line with currency symbol or @ (e.g. 'Milk $3.49', 'Milk$3.49', 'Bread @ $2.50')
    price_with_curr_re = re.compile(
        r"^(.*?)(?:[@:]|\s*)?(?:rs\.?|inr|₹|\$|€|£)\s*([0-9]{1,5}\.[0-9]{1,2})\s*(?:[A-Za-z])?$",
        re.IGNORECASE
    )
    # Pattern 2: Single line plain decimal with whitespace delimiter (e.g. 'Bread 2.50', 'Apples 4.80F')
    price_plain_re = re.compile(
        r"^(.*?)[\s@\-]+([0-9]{1,5}\.[0-9]{1,2})\s*(?:[A-Za-z])?$",
        re.IGNORECASE
    )
    # Pattern 3: Price only on adjacent line
    price_only_re = re.compile(
        r"^(?:rs\.?|inr|₹|\$|€|£)?\s*([0-9]{1,5}\.[0-9]{1,2})\s*(?:[A-Za-z])?$",
        re.IGNORECASE
    )

    i = 0
    while i < len(text_lines):
        line = text_lines[i].strip()
        if not line or is_watermark_or_noise(line):
            i += 1
            continue

        lower = line.lower()
        if any(ex in lower for ex in exclude_item_keywords):
            i += 1
            continue

        # Option A: Single line with currency indicator (e.g. 'Organic Milk $3.49' or 'Milk$3.49')
        m1 = price_with_curr_re.match(line)
        if m1 and is_line_item_description(m1.group(1), exclude_item_keywords):
            desc = m1.group(1).strip().rstrip(" -:.$₹€£")
            items.append({"item": desc, "price": float(m1.group(2))})
            i += 1
            continue

        # Option B: Single line plain decimal (e.g. 'Bread 2.50' or 'Apples 4.80F')
        m2 = price_plain_re.match(line)
        if m2 and is_line_item_description(m2.group(1), exclude_item_keywords):
            desc = m2.group(1).strip().rstrip(" -:.$₹€£")
            items.append({"item": desc, "price": float(m2.group(2))})
            i += 1
            continue

        # Option C: Multi-line split extraction (description on line i)
        if is_line_item_description(line, exclude_item_keywords):
            # Case C1: Price only on line i+1 (e.g. 'Ix Masala' followed by 'Rs 85.00')
            if i + 1 < len(text_lines):
                n1 = text_lines[i + 1].strip()
                m_p1 = price_only_re.match(n1)
                if m_p1 and not any(ex in n1.lower() for ex in exclude_item_keywords):
                    clean_desc = line.rstrip(" -:.$₹€£")
                    items.append({"item": clean_desc, "price": float(m_p1.group(1))})
                    i += 2
                    continue

                # Case C2: Two-part description across line i & line i+1, price on line i+2
                # (e.g. line i: '3x Butte', line i+1: 'Naan', line i+2: 'Rs 135.00')
                if i + 2 < len(text_lines) and is_line_item_description(n1, exclude_item_keywords):
                    n2 = text_lines[i + 2].strip()
                    m_p2 = price_only_re.match(n2)
                    if m_p2 and not any(ex in n2.lower() for ex in exclude_item_keywords):
                        combined = f"{line} {n1}".rstrip(" -:.$₹€£")
                        items.append({"item": combined, "price": float(m_p2.group(1))})
                        i += 3
                        continue

        i += 1

    return items


def process_receipt_image(image_input):
    """
    Execute real OCR text extraction on an image and parse structured expense fields.
    
    Args:
        image_input: PIL Image, file-like object, or file path.
        
    Returns:
        dict:
            raw_text: str
            lines: list of str
            amount: float
            currency: str ('INR', 'USD', 'EUR', 'GBP')
            currency_symbol: str ('₹', '$', '€', '£')
            currency_detected: bool
            date: str (YYYY-MM-DD) or None
            date_detected: bool
            description: str
            line_items: list of dict(item, price)
            suggested_category: str
            category_confidence: float
    """
    reader = get_ocr_reader()

    if isinstance(image_input, Image.Image):
        img_np = np.array(image_input.convert("RGB"))
    else:
        pil_img = Image.open(image_input).convert("RGB")
        img_np = np.array(pil_img)

    # Perform real OCR extraction
    results = reader.readtext(img_np, detail=0)

    clean_lines = [line.strip() for line in results if line.strip()]
    raw_text = "\n".join(clean_lines)

    parsed_amount = parse_amount(clean_lines)
    currency_code, currency_symbol, currency_detected = detect_currency(clean_lines)
    parsed_date, date_detected = parse_date(clean_lines)
    parsed_desc = parse_description(clean_lines)
    line_items = parse_line_items(clean_lines)

    # Predict category using merchant name and detected line items
    items_snippet = " ".join(item["item"] for item in line_items[:6])
    cat_query = f"{parsed_desc} {items_snippet} {' '.join(clean_lines[:6])}"
    suggested_cat, confidence, _ = predict_category(cat_query)

    return {
        "raw_text": raw_text,
        "lines": clean_lines,
        "amount": parsed_amount,
        "currency": currency_code,
        "currency_symbol": currency_symbol,
        "currency_detected": currency_detected,
        "date": parsed_date,
        "date_detected": date_detected,
        "description": parsed_desc,
        "line_items": line_items,
        "suggested_category": suggested_cat,
        "category_confidence": confidence
    }

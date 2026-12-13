"""
test_ocr_evaluation.py - Separated Real-Asset & Diverse Synthetic OCR Evaluation Suite.

Keeps evaluation of the bundled repository receipt (`sample_receipt.png`) strictly
separate from the 15 diverse synthetic/degraded layout test cases (grocery, restaurant,
college fee, bookstore/stationery, pharmacy, fuel, clothing, electricity/utility bill,
GST invoice, narrow thermal slip, low-light blurry, shadowed uneven lighting, tilted
camera, EXIF-rotated JPEG, and USD watermarked).

Measures separately:
- Merchant accuracy
- Date accuracy
- Total amount accuracy
- Currency accuracy
- Line-item precision and recall
- Complete receipt success rate & per-receipt latency
"""

import os
import tempfile
import unittest
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import ocr_processor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_RECEIPT = os.path.join(BASE_DIR, "sample_receipt.png")
FONT_MONO = os.path.join(r"C:\Windows\Fonts", "consola.ttf")
FONT_SANS = os.path.join(r"C:\Windows\Fonts", "arial.ttf")


def _get_font(size=20, path=FONT_MONO):
    if os.path.exists(path):
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _render_columns_receipt(
    rows,
    width=620,
    bg_color=(250, 250, 248),
    text_color=(20, 20, 20),
    font_size=20,
    line_gap=32,
):
    """Render standard POS two-column receipt rows."""
    height = max(240, 60 + len(rows) * line_gap + 40)
    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)
    font = _get_font(font_size, FONT_MONO)
    bold_font = _get_font(font_size + 2, FONT_MONO)

    y = 35
    for row in rows:
        if isinstance(row, tuple):
            left_text, right_text = row
            draw.text((36, y), left_text, fill=text_color, font=font)
            bbox = draw.textbbox((0, 0), right_text, font=font)
            tw = bbox[2] - bbox[0]
            draw.text((width - 36 - tw, y), right_text, fill=text_color, font=font)
        else:
            f = bold_font if row.isupper() and len(row) > 4 else font
            draw.text((36, y), row, fill=text_color, font=f)
        y += line_gap
    return img


def get_repo_asset_case():
    """Single real PNG asset bundled in the repository (`sample_receipt.png`)."""
    return {
        "name": "repo_sample_receipt_inr",
        "category": "Restaurant GST Invoice (Repo PNG)",
        "path": SAMPLE_RECEIPT,
        "expected_merchant": "UDUPI DELIGHT",
        "expected_date": "2026-11-21",
        "expected_total": 597.50,
        "expected_currency": "INR",
        "expected_items": [
            ("Masala Dosa", 85.00),
            ("Paneer Butter Masala", 240.00),
            ("Butter Naan", 135.00),
            ("Filter Coffee", 60.00),
            ("Mineral Water", 30.00),
        ],
    }


def build_diverse_synthetic_cases(tmpdir):
    """Build 15 diverse synthetic & degraded receipt layouts across 10 receipt archetypes."""
    cases = []

    # 1. Grocery (Multi-column + Commas + GST + Cash Tendered/Change + Cashew/Vegetables)
    groc_img = _render_columns_receipt([
        "NILGIRIS SUPERMARKET",
        "No. 14 Church Street, Bengaluru - 560001",
        "Ph: +91 9845012345  GSTIN: 29AABCN1234K1Z2",
        "Bill Date: 18/11/2026   11:20 AM",
        "----------------------------------------",
        ("Fresh Vegetables Pack", "Rs. 240.00"),
        ("Cashew Roasted 500g", "Rs. 650.00"),
        ("Regular Milk 2L", "Rs. 140.00"),
        ("Whole Wheat Bread", "Rs. 220.00"),
        "----------------------------------------",
        ("SUBTOTAL", "Rs. 1,190.48"),
        ("CGST 2.5%", "Rs. 29.76"),
        ("SGST 2.5%", "Rs. 29.76"),
        ("GRAND TOTAL", "Rs. 1,250.00"),
        ("CASH TENDERED", "Rs. 1,500.00"),
        ("CHANGE", "Rs. 250.00"),
    ])
    p = os.path.join(tmpdir, "01_grocery_gst_commas.png")
    groc_img.save(p)
    cases.append({
        "name": "01_grocery_gst_commas",
        "path": p,
        "expected_merchant": "NILGIRIS SUPERMARKET",
        "expected_date": "2026-11-18",
        "expected_total": 1250.00,
        "expected_currency": "INR",
        "expected_items": [
            ("Fresh Vegetables Pack", 240.00),
            ("Cashew Roasted 500g", 650.00),
            ("Regular Milk 2L", 140.00),
            ("Whole Wheat Bread", 220.00),
        ],
    })

    # 2. Restaurant (Hotel name + Print Date vs Bill Date + TOTAL Incl. GST)
    rest_img = _render_columns_receipt([
        "TAX INVOICE",
        "HOTEL SARAVANA BHAVAN",
        "GSTIN: 33AAACH1234E1Z1",
        "Printed on: 13/12/2026",
        "Bill Date: 24/11/2026",
        "----------------------------------------",
        ("Ghee Roast Dosa", "180.00"),
        ("Mini Idli Sambar", "140.00"),
        ("Masala Chai", "110.00"),
        "----------------------------------------",
        ("GST 5%", "21.50"),
        ("Discount", "-21.50"),
        ("TOTAL (Incl. GST)", "Rs. 430.00"),
    ])
    p = os.path.join(tmpdir, "02_restaurant_dates_gst.png")
    rest_img.save(p)
    cases.append({
        "name": "02_restaurant_dates_gst",
        "path": p,
        "expected_merchant": "HOTEL SARAVANA BHAVAN",
        "expected_date": "2026-11-24",
        "expected_total": 430.00,
        "expected_currency": "INR",
        "expected_items": [("Ghee Roast Dosa", 180.00), ("Mini Idli Sambar", 140.00), ("Masala Chai", 110.00)],
    })

    # 3. Clothing & Shopping (Discount + NET PAYABLE + BALANCE DUE 0.00)
    shop_img = _render_columns_receipt([
        "TRENDS FASHION OUTLET",
        "Orion Mall, 2nd Floor, Bengaluru",
        "Invoice Date: 19-11-2026",
        "----------------------------------------",
        ("Cotton Polo Shirt", "1,299.00"),
        ("Regular Denim Jeans", "1,400.00"),
        "----------------------------------------",
        ("SUBTOTAL", "2,699.00"),
        ("MEMBER DISCOUNT", "-500.00"),
        ("NET PAYABLE", "₹2,199.00"),
        ("PAID VIA CARD", "₹2,199.00"),
        ("BALANCE DUE", "₹0.00"),
    ])
    p = os.path.join(tmpdir, "03_clothing_discount_balance.png")
    shop_img.save(p)
    cases.append({
        "name": "03_clothing_discount_balance",
        "path": p,
        "expected_merchant": "TRENDS FASHION OUTLET",
        "expected_date": "2026-11-19",
        "expected_total": 2199.00,
        "expected_currency": "INR",
        "expected_items": [("Cotton Polo Shirt", 1299.00), ("Regular Denim Jeans", 1400.00)],
    })

    # 4. Pharmacy (1-digit day + integer Rs BILL AMOUNT)
    pharm_img = _render_columns_receipt([
        "APOLLO PHARMACY",
        "42 Indiranagar 100ft Rd, Bengaluru",
        "Tel: 080-25251234  DL No: KA-B2-1122",
        "Date: 5/11/2026",
        "----------------------------------------",
        ("Paracetamol 500mg Strip", "Rs 45"),
        ("Cough Syrup 100ml", "Rs 120"),
        ("Vitamin D3 Capsules", "Rs 180"),
        "----------------------------------------",
        ("BILL AMOUNT", "Rs 345"),
    ])
    p = os.path.join(tmpdir, "04_pharmacy_1digit_int.png")
    pharm_img.save(p)
    cases.append({
        "name": "04_pharmacy_1digit_int",
        "path": p,
        "expected_merchant": "APOLLO PHARMACY",
        "expected_date": "2026-11-05",
        "expected_total": 345.00,
        "expected_currency": "INR",
        "expected_items": [("Paracetamol", 45.00), ("Cough Syrup", 120.00), ("Vitamin D3", 180.00)],
    })

    # 5. Fuel Standard Receipt (2-digit year + Vehicle No + NET AMOUNT)
    fuel_img = _render_columns_receipt([
        "INDIAN OIL PETROL STATION",
        "NH-48 Electronic City Highway",
        "Date: 18-11-26   18:05",
        "Vehicle: KA01AB1234",
        "----------------------------------------",
        ("Petrol MS 14.70 Ltr", "1,500.00"),
        "----------------------------------------",
        ("NET AMOUNT", "Rs. 1,500.00"),
    ])
    p = os.path.join(tmpdir, "05_fuel_2digit_year.png")
    fuel_img.save(p)
    cases.append({
        "name": "05_fuel_2digit_year",
        "path": p,
        "expected_merchant": "INDIAN OIL PETROL STATION",
        "expected_date": "2026-11-18",
        "expected_total": 1500.00,
        "expected_currency": "INR",
        "expected_items": [("Petrol MS", 1500.00)],
    })

    # 6. Blurry Low-Light Faded Thermal Receipt
    faded_img = _render_columns_receipt(
        [
            "RELIANCE FRESH MART",
            "Date: 20 Nov 2026",
            "----------------------------------------",
            ("Green Tea Pack", "165.00"),
            ("Digestive Biscuits", "120.00"),
            "----------------------------------------",
            ("AMOUNT PAID", "Rs. 285.00"),
        ],
        bg_color=(165, 165, 160),
        text_color=(105, 105, 102),
    ).filter(ImageFilter.GaussianBlur(radius=0.8))
    p = os.path.join(tmpdir, "06_lowlight_blurry.png")
    faded_img.save(p)
    cases.append({
        "name": "06_lowlight_blurry",
        "path": p,
        "expected_merchant": "RELIANCE FRESH MART",
        "expected_date": "2026-11-20",
        "expected_total": 285.00,
        "expected_currency": "INR",
        "expected_items": [("Green Tea Pack", 165.00), ("Digestive Biscuits", 120.00)],
    })

    # 7. Slightly Tilted Camera Receipt on Dark Frame (4.5 deg)
    base_tilt = _render_columns_receipt([
        "MEDPLUS CHEMIST STORE",
        "Date: 12 Nov 26",
        "----------------------------------------",
        ("Multivitamin Tablets", "260.00"),
        ("Antiseptic Cream", "160.00"),
        "----------------------------------------",
        ("GRAND TOTAL", "Rs. 420.00"),
    ])
    tilted_img = Image.new("RGB", (700, 400), color=(45, 45, 50))
    tilted_img.paste(base_tilt.rotate(4.5, expand=True, fillcolor=(245, 245, 242)), (25, 20))
    p = os.path.join(tmpdir, "07_tilted_camera.png")
    tilted_img.save(p)
    cases.append({
        "name": "07_tilted_camera",
        "path": p,
        "expected_merchant": "MEDPLUS CHEMIST STORE",
        "expected_date": "2026-11-12",
        "expected_total": 420.00,
        "expected_currency": "INR",
        "expected_items": [("Multivitamin Tablets", 260.00), ("Antiseptic Cream", 160.00)],
    })

    # 8. EXIF-Rotated Portrait Mobile Photo (Orientation=6)
    exif_base = _render_columns_receipt([
        "SPENCERS DAILY GROCERS",
        "Date: 2026-11-16",
        "----------------------------------------",
        ("Basmati Rice 5kg", "580.00"),
        ("Cooking Oil 1L", "270.00"),
        "----------------------------------------",
        ("TOTAL", "Rs. 850.00"),
    ])
    stored_raw = exif_base.rotate(90, expand=True)
    exif_data = stored_raw.getexif()
    exif_data[274] = 6
    p = os.path.join(tmpdir, "08_exif_rotated_mobile.jpg")
    stored_raw.save(p, exif=exif_data, quality=92)
    cases.append({
        "name": "08_exif_rotated_mobile",
        "path": p,
        "expected_merchant": "SPENCERS DAILY GROCERS",
        "expected_date": "2026-11-16",
        "expected_total": 850.00,
        "expected_currency": "INR",
        "expected_items": [("Basmati Rice", 580.00), ("Cooking Oil", 270.00)],
    })

    # 9. USD Watermarked Receipt Without Date
    wm_img = _render_columns_receipt([
        "alamy",
        "SUPERMARKET",
        "Store #123",
        ("Organic Milk", "$3.49"),
        ("Whole Bread", "$2.50"),
        ("Fresh Apples", "$4.80"),
        ("SUBTOTAL", "$10.79"),
        ("TAX", "$1.20"),
        ("TOTAL", "$52.79"),
        ("CASH", "$60.00"),
        ("CHANGE", "$7.21"),
        "www.alamy.com",
    ])
    p = os.path.join(tmpdir, "09_usd_watermarked_nodate.png")
    wm_img.save(p)
    cases.append({
        "name": "09_usd_watermarked_nodate",
        "path": p,
        "expected_merchant": "SUPERMARKET",
        "expected_date": None,
        "expected_total": 52.79,
        "expected_currency": "USD",
        "expected_items": [("Organic Milk", 3.49), ("Whole Bread", 2.50), ("Fresh Apples", 4.80)],
    })

    # 10. College Fee Receipt (Boxed Table, Sans font, Student Name, Rs. 25,000/-)
    img = Image.new("RGB", (760, 520), (252, 252, 250))
    d = ImageDraw.Draw(img)
    f_h = _get_font(24, FONT_SANS)
    f_b = _get_font(18, FONT_SANS)
    d.rectangle([20, 20, 740, 500], outline=(40, 40, 40), width=2)
    d.text((140, 35), "RV COLLEGE OF ENGINEERING", fill=(10, 10, 10), font=f_h)
    d.text((210, 70), "COLLEGE FEE RECEIPT", fill=(60, 60, 60), font=f_b)
    d.line([20, 105, 740, 105], fill=(40, 40, 40), width=2)
    d.text((40, 120), "Receipt No: FEE-2026-884", fill=(20, 20, 20), font=f_b)
    d.text((460, 120), "Date: 08/11/2026", fill=(20, 20, 20), font=f_b)
    d.text((40, 155), "Student Name: Ananya Sharma", fill=(20, 20, 20), font=f_b)
    d.text((40, 190), "USN: 1RV23CS015", fill=(20, 20, 20), font=f_b)
    d.line([20, 230, 740, 230], fill=(80, 80, 80), width=1)
    d.text((40, 245), "Tuition Fee Semester V", fill=(20, 20, 20), font=f_b)
    d.text((570, 245), "Rs. 22,500/-", fill=(20, 20, 20), font=f_b)
    d.text((40, 285), "Library & Lab Charges", fill=(20, 20, 20), font=f_b)
    d.text((570, 285), "Rs. 2,500/-", fill=(20, 20, 20), font=f_b)
    d.line([20, 340, 740, 340], fill=(40, 40, 40), width=2)
    d.text((40, 360), "TOTAL FEE PAID", fill=(0, 0, 0), font=f_h)
    d.text((550, 360), "Rs. 25,000/-", fill=(0, 0, 0), font=f_h)
    p = os.path.join(tmpdir, "10_college_fee_boxed.png")
    img.save(p)
    cases.append({
        "name": "10_college_fee_boxed",
        "path": p,
        "expected_merchant": "RV COLLEGE OF ENGINEERING",
        "expected_date": "2026-11-08",
        "expected_total": 25000.00,
        "expected_currency": "INR",
        "expected_items": [("Tuition Fee", 22500.00), ("Library & Lab", 2500.00)],
    })

    # 11. Electricity / Utility Bill (Due Date vs Bill Date, Account ID, Meter Reading, Net Payable)
    img = Image.new("RGB", (680, 560), (246, 248, 250))
    d = ImageDraw.Draw(img)
    f_h = _get_font(22, FONT_SANS)
    f_b = _get_font(17, FONT_MONO)
    d.text((95, 25), "BESCOM ELECTRICITY BILL", fill=(10, 10, 40), font=f_h)
    d.text((35, 65), "Account ID: 4455667788", fill=(20, 20, 20), font=f_b)
    d.text((35, 95), "Consumer Name: Karthik Rao", fill=(20, 20, 20), font=f_b)
    d.text((35, 125), "Bill Date: 10/11/2026", fill=(20, 20, 20), font=f_b)
    d.text((360, 125), "Due Date: 25/11/2026", fill=(20, 20, 20), font=f_b)
    d.text((35, 165), "Meter Reading: 14520", fill=(20, 20, 20), font=f_b)
    d.text((360, 165), "Units Consumed: 215", fill=(20, 20, 20), font=f_b)
    d.text((35, 215), "Energy Charges", fill=(20, 20, 20), font=f_b)
    d.text((520, 215), "Rs. 1,180.00", fill=(20, 20, 20), font=f_b)
    d.text((35, 250), "Fixed Charges", fill=(20, 20, 20), font=f_b)
    d.text((520, 250), "Rs. 220.00", fill=(20, 20, 20), font=f_b)
    d.text((35, 285), "Electricity Tax", fill=(20, 20, 20), font=f_b)
    d.text((520, 285), "Rs. 95.00", fill=(20, 20, 20), font=f_b)
    d.text((35, 345), "NET PAYABLE", fill=(0, 0, 0), font=f_h)
    d.text((500, 345), "Rs. 1,495.00", fill=(0, 0, 0), font=f_h)
    p = os.path.join(tmpdir, "11_electricity_utility_bill.png")
    img.save(p)
    cases.append({
        "name": "11_electricity_utility_bill",
        "path": p,
        "expected_merchant": "BESCOM ELECTRICITY",
        "expected_date": "2026-11-10",
        "expected_total": 1495.00,
        "expected_currency": "INR",
        "expected_items": [("Energy Charges", 1180.00), ("Fixed Charges", 220.00)],
    })

    # 12. Stationery & Bookstore Bill (Integer items, Discount, Cash Paid > Grand Total)
    img = Image.new("RGB", (540, 560), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_h = _get_font(22, FONT_SANS)
    f_b = _get_font(17, FONT_MONO)
    d.text((130, 25), "SAPNA BOOK HOUSE", fill=(0, 0, 0), font=f_h)
    d.text((115, 58), "Residency Road, Bengaluru", fill=(40, 40, 40), font=f_b)
    d.text((35, 95), "Cash Bill Date: 14-11-2026", fill=(20, 20, 20), font=f_b)
    d.text((35, 145), "Data Structures Textbook", fill=(20, 20, 20), font=f_b)
    d.text((430, 145), "Rs 520", fill=(20, 20, 20), font=f_b)
    d.text((35, 180), "Classmate Notebooks (5)", fill=(20, 20, 20), font=f_b)
    d.text((430, 180), "Rs 250", fill=(20, 20, 20), font=f_b)
    d.text((35, 215), "Gel Pens Pack", fill=(20, 20, 20), font=f_b)
    d.text((430, 215), "Rs 80", fill=(20, 20, 20), font=f_b)
    d.text((35, 275), "SUBTOTAL", fill=(20, 20, 20), font=f_b)
    d.text((430, 275), "Rs 850", fill=(20, 20, 20), font=f_b)
    d.text((35, 310), "DISCOUNT", fill=(20, 20, 20), font=f_b)
    d.text((430, 310), "-50.00", fill=(20, 20, 20), font=f_b)
    d.text((35, 355), "GRAND TOTAL", fill=(0, 0, 0), font=f_h)
    d.text((405, 355), "Rs. 800.00", fill=(0, 0, 0), font=f_h)
    d.text((35, 405), "CASH PAID", fill=(20, 20, 20), font=f_b)
    d.text((405, 405), "Rs. 1,000.00", fill=(20, 20, 20), font=f_b)
    d.text((35, 440), "CHANGE", fill=(20, 20, 20), font=f_b)
    d.text((415, 440), "Rs. 200.00", fill=(20, 20, 20), font=f_b)
    p = os.path.join(tmpdir, "12_bookstore_stationery.png")
    img.save(p)
    cases.append({
        "name": "12_bookstore_stationery",
        "path": p,
        "expected_merchant": "SAPNA BOOK HOUSE",
        "expected_date": "2026-11-14",
        "expected_total": 800.00,
        "expected_currency": "INR",
        "expected_items": [("Textbook", 520.00), ("Notebooks", 250.00), ("Pens", 80.00)],
    })

    # 13. Small Narrow Thermal Fuel Receipt (Rate/Volume, 'Amount:', time with colons)
    img = Image.new("RGB", (340, 440), (235, 236, 232))
    d = ImageDraw.Draw(img)
    f_t = _get_font(15, FONT_MONO)
    y = 25
    for ln in [
        "HP PETROL PUMP",
        "Electronic City, BLR",
        "Date: 19/11/26  Time: 09:15:40",
        "Vehicle: KA05MN4321",
        "Product: PETROL",
        "Rate/Ltr : 102.86",
        "Volume   : 9.72 L",
        "Amount   : Rs. 1,000.00",
        "Payment  : UPI",
        "THANK YOU",
    ]:
        d.text((22, y), ln, fill=(45, 45, 45), font=f_t)
        y += 34
    p = os.path.join(tmpdir, "13_narrow_thermal_fuel.png")
    img.save(p)
    cases.append({
        "name": "13_narrow_thermal_fuel",
        "path": p,
        "expected_merchant": "HP PETROL PUMP",
        "expected_date": "2026-11-19",
        "expected_total": 1000.00,
        "expected_currency": "INR",
        "expected_items": [],
    })

    # 14. Uneven Shadowed Mobile Photo Grocery Receipt
    base = Image.new("RGB", (600, 460), (245, 245, 242))
    d = ImageDraw.Draw(base)
    f_h = _get_font(22, FONT_SANS)
    f_b = _get_font(18, FONT_MONO)
    d.text((40, 30), "MORE SUPERMARKET", fill=(20, 20, 20), font=f_h)
    d.text((40, 70), "Date: 2026-11-22", fill=(30, 30, 30), font=f_b)
    d.text((40, 125), "Fresh Tomatoes 1kg", fill=(20, 20, 20), font=f_b)
    d.text((430, 125), "Rs. 60.00", fill=(20, 20, 20), font=f_b)
    d.text((40, 165), "Sunflower Oil 1L", fill=(20, 20, 20), font=f_b)
    d.text((430, 165), "Rs. 165.00", fill=(20, 20, 20), font=f_b)
    d.text((40, 230), "CGST Total", fill=(20, 20, 20), font=f_b)
    d.text((430, 230), "Rs. 5.60", fill=(20, 20, 20), font=f_b)
    d.text((40, 290), "GRAND TOTAL", fill=(0, 0, 0), font=f_h)
    d.text((415, 290), "Rs. 230.60", fill=(0, 0, 0), font=f_h)
    arr = np.array(base, dtype=np.float32)
    xs = np.linspace(1.0, 0.32, arr.shape[1], dtype=np.float32)[None, :, None]
    shadowed = Image.fromarray(np.clip(arr * xs, 0, 255).astype(np.uint8))
    p = os.path.join(tmpdir, "14_uneven_shadow_grocery.png")
    shadowed.save(p)
    cases.append({
        "name": "14_uneven_shadow_grocery",
        "path": p,
        "expected_merchant": "MORE SUPERMARKET",
        "expected_date": "2026-11-22",
        "expected_total": 230.60,
        "expected_currency": "INR",
        "expected_items": [("Tomatoes", 60.00), ("Sunflower Oil", 165.00)],
    })

    # 15. Tilted Multi-Column GST Restaurant Invoice (Qty/Rate/Amount table)
    base = Image.new("RGB", (680, 440), (252, 252, 250))
    d = ImageDraw.Draw(base)
    f_h = _get_font(22, FONT_SANS)
    f_b = _get_font(17, FONT_MONO)
    d.text((190, 25), "MTR TIFFIN ROOM", fill=(10, 10, 10), font=f_h)
    d.text((35, 65), "Invoice Date: 17/11/2026", fill=(20, 20, 20), font=f_b)
    d.text((35, 105), "Item", fill=(40, 40, 40), font=f_b)
    d.text((330, 105), "Qty", fill=(40, 40, 40), font=f_b)
    d.text((420, 105), "Rate", fill=(40, 40, 40), font=f_b)
    d.text((540, 105), "Amount", fill=(40, 40, 40), font=f_b)
    d.text((35, 145), "Rava Idli", fill=(20, 20, 20), font=f_b)
    d.text((340, 145), "2", fill=(20, 20, 20), font=f_b)
    d.text((420, 145), "70.00", fill=(20, 20, 20), font=f_b)
    d.text((540, 145), "140.00", fill=(20, 20, 20), font=f_b)
    d.text((35, 185), "Bisibele Bath", fill=(20, 20, 20), font=f_b)
    d.text((340, 185), "1", fill=(20, 20, 20), font=f_b)
    d.text((420, 185), "110.00", fill=(20, 20, 20), font=f_b)
    d.text((540, 185), "110.00", fill=(20, 20, 20), font=f_b)
    d.text((35, 240), "SGST 2.5%", fill=(20, 20, 20), font=f_b)
    d.text((540, 240), "6.25", fill=(20, 20, 20), font=f_b)
    d.text((35, 270), "CGST 2.5%", fill=(20, 20, 20), font=f_b)
    d.text((540, 270), "6.25", fill=(20, 20, 20), font=f_b)
    d.text((35, 320), "PAYABLE AMOUNT", fill=(0, 0, 0), font=f_h)
    d.text((525, 320), "Rs. 262.50", fill=(0, 0, 0), font=f_h)
    p = os.path.join(tmpdir, "15_tilted_tabular_gst.png")
    base.rotate(3.5, expand=True, fillcolor=(55, 55, 60)).save(p)
    cases.append({
        "name": "15_tilted_tabular_gst",
        "path": p,
        "expected_merchant": "MTR TIFFIN",
        "expected_date": "2026-11-17",
        "expected_total": 262.50,
        "expected_currency": "INR",
        "expected_items": [("Rava Idli", 140.00), ("Bisibele Bath", 110.00)],
    })

    return cases


def _match_item(expected_name, expected_price, extracted_items):
    exp_words = [w for w in expected_name.lower().split() if len(w) >= 3]
    for it in extracted_items:
        it_name = it.get("item", "").lower()
        it_price = float(it.get("price", 0.0))
        if abs(it_price - expected_price) <= 0.05 and any(w in it_name for w in exp_words):
            return True
    return False


def _evaluate_group(cases, group_title, verbose=True):
    rows = []
    tp_items = 0
    total_exp_items = 0
    total_pred_items = 0

    for c in cases:
        out = ocr_processor.process_receipt_image(c["path"])
        merch_ok = c["expected_merchant"].lower() in out.get("description", "").lower()
        date_ok = out.get("date") == c["expected_date"]
        total_ok = abs(float(out.get("amount", 0.0)) - c["expected_total"]) < 0.02
        curr_ok = out.get("currency") == c["expected_currency"]

        pred_items = out.get("line_items", [])
        exp_items = c["expected_items"]
        matched = sum(1 for nm, pr in exp_items if _match_item(nm, pr, pred_items))
        false_items = max(0, len(pred_items) - matched)

        tp_items += matched
        total_exp_items += len(exp_items)
        total_pred_items += len(pred_items)

        complete_ok = merch_ok and date_ok and total_ok and curr_ok and (matched == len(exp_items)) and (false_items == 0)
        lat = float(out.get("processing_time_sec", 0.0))

        rows.append({
            "name": c["name"],
            "merch_ok": merch_ok,
            "date_ok": date_ok,
            "total_ok": total_ok,
            "curr_ok": curr_ok,
            "matched": matched,
            "exp_cnt": len(exp_items),
            "pred_cnt": len(pred_items),
            "complete_ok": complete_ok,
            "latency": lat,
            "out": out,
        })
        if verbose:
            print(
                f"[{c['name']}] ({lat:.2f}s) M={'OK' if merch_ok else 'FAIL'} | "
                f"D={'OK' if date_ok else 'FAIL'} | T={'OK' if total_ok else 'FAIL'} | "
                f"C={'OK' if curr_ok else 'FAIL'} | Items={matched}/{len(exp_items)} (pred={len(pred_items)}) | "
                f"Full={'PASS' if complete_ok else 'PARTIAL'}"
            )

    n = len(rows)
    item_prec = (tp_items / total_pred_items) if total_pred_items > 0 else 1.0
    item_rec = (tp_items / total_exp_items) if total_exp_items > 0 else 1.0
    summary = {
        "n": n,
        "merchant_accuracy": sum(r["merch_ok"] for r in rows) / n,
        "date_accuracy": sum(r["date_ok"] for r in rows) / n,
        "total_accuracy": sum(r["total_ok"] for r in rows) / n,
        "currency_accuracy": sum(r["curr_ok"] for r in rows) / n,
        "line_item_precision": item_prec,
        "line_item_recall": item_rec,
        "complete_receipt_rate": sum(r["complete_ok"] for r in rows) / n,
        "avg_latency_sec": sum(r["latency"] for r in rows) / n,
    }
    if verbose:
        print(f"\n=== {group_title} (N={n}) ===")
        print(f"Merchant Accuracy        : {summary['merchant_accuracy']:.1%} ({sum(r['merch_ok'] for r in rows)}/{n})")
        print(f"Date Accuracy            : {summary['date_accuracy']:.1%} ({sum(r['date_ok'] for r in rows)}/{n})")
        print(f"Total Amount Accuracy    : {summary['total_accuracy']:.1%} ({sum(r['total_ok'] for r in rows)}/{n})")
        print(f"Currency Accuracy        : {summary['currency_accuracy']:.1%} ({sum(r['curr_ok'] for r in rows)}/{n})")
        print(f"Line-Item Precision      : {item_prec:.1%} ({tp_items}/{total_pred_items})")
        print(f"Line-Item Recall         : {item_rec:.1%} ({tp_items}/{total_exp_items})")
        print(f"Complete Receipt Success : {summary['complete_receipt_rate']:.1%} ({sum(r['complete_ok'] for r in rows)}/{n})")
        print(f"Average Latency (CPU)    : {summary['avg_latency_sec']:.2f}s/receipt")
    return summary


def run_benchmark(verbose=True):
    repo_summary = _evaluate_group([get_repo_asset_case()], "REPO RECEIPT ASSET (sample_receipt.png)", verbose=verbose)
    with tempfile.TemporaryDirectory() as tmpdir:
        synth_cases = build_diverse_synthetic_cases(tmpdir)
        synth_summary = _evaluate_group(synth_cases, "DIVERSE SYNTHETIC RECEIPT SUITE", verbose=verbose)
    return {"repo": repo_summary, "synthetic": synth_summary}


class TestOCREvaluation(unittest.TestCase):
    def test_word_boundary_prevents_false_keyword_drops(self):
        merch, ok = ocr_processor.parse_description_with_status([
            "TAX INVOICE",
            "HOTEL ROYAL ORCHID",
            "45 MG Road, Bengaluru - 560001",
            "GSTIN: 29ABCDE1234F1Z5",
        ])
        self.assertTrue(ok)
        self.assertEqual(merch, "HOTEL ROYAL ORCHID")

        # Utility & College Fee titles with real institution names must preserve merchant
        util_m, util_ok = ocr_processor.parse_description_with_status([
            "BESCOM ELECTRICITY BILL",
            "Account ID: 4455667788",
            "Consumer Name: Karthik Rao",
        ])
        self.assertTrue(util_ok)
        self.assertEqual(util_m, "BESCOM ELECTRICITY BILL")

        items = ocr_processor.parse_line_items([
            "Fresh Vegetables  120.00",
            "Cashew Nuts Roasted  450.00",
            "Regular Milk 1L  60.00",
            "CGST 2.5%  15.75",
            "PAYABLE AMOUNT  645.75",
        ])
        names = [it["item"] for it in items]
        self.assertEqual(len(items), 3, f"Unexpected items: {items}")
        self.assertTrue(any("Vegetables" in n for n in names))
        self.assertTrue(any("Cashew" in n for n in names))
        self.assertTrue(any("Regular" in n for n in names))

    def test_amount_edge_cases_and_no_blind_largest_fallback(self):
        self.assertEqual(ocr_processor.parse_amount(["GRAND TOTAL  1,250.00"]), 1250.00)
        self.assertEqual(ocr_processor.parse_amount(["BILL AMOUNT  Rs 500"]), 500.0)
        self.assertEqual(ocr_processor.parse_amount(["TOTAL FEE PAID  Rs. 25,000/-"]), 25000.0)
        self.assertEqual(ocr_processor.parse_amount(["TOTAL  52 . 79"]), 52.79)
        self.assertEqual(ocr_processor.parse_amount(["AMOUNT PAID  Rs . 285 00"]), 285.00)
        # Cash Paid + Change must NOT override Grand Total
        self.assertEqual(
            ocr_processor.parse_amount([
                "GRAND TOTAL  Rs. 800.00",
                "CASH PAID  Rs. 1,000.00",
                "CHANGE  Rs. 200.00",
            ]),
            800.00,
        )
        # CGST Total / Total Tax must NOT override Grand Total
        self.assertEqual(
            ocr_processor.parse_amount([
                "CGST Total  Rs. 45.00",
                "GRAND TOTAL  Rs. 945.00",
            ]),
            945.00,
        )
        # Balance Due 0.00 must NOT replace Net Payable
        self.assertEqual(
            ocr_processor.parse_amount([
                "NET PAYABLE  ₹2,199.00",
                "PAID VIA CARD  ₹2,199.00",
                "BALANCE DUE  ₹0.00",
            ]),
            2199.00,
        )
        # Unanchored arbitrary prices must NOT blindly become the receipt total
        amt_none, det_none = ocr_processor.parse_amount_with_status([
            "Item A  45.00",
            "Item B  199.00",
        ])
        self.assertEqual(amt_none, 0.0)
        self.assertFalse(det_none)

    def test_date_priority_time_rejection_and_locale_uncertainty(self):
        # Bill Date must beat Due Date & Printed Date
        dt, ok, unc = ocr_processor.parse_date_detailed([
            "Due Date: 28/11/2026",
            "Printed on: 13/12/2026",
            "Bill Date: 24/11/2026",
        ])
        self.assertTrue(ok)
        self.assertFalse(unc)
        self.assertEqual(dt, "2026-11-24")

        # Timestamp like Time: 09.15.20 must NOT spoof date 2020-09-15 or 2020-15-09
        dt_t, ok_t, _ = ocr_processor.parse_date_detailed([
            "Time: 09.15.20",
            "Date: 19/11/26",
        ])
        self.assertTrue(ok_t)
        self.assertEqual(dt_t, "2026-11-19")

        dt_inr, _, unc_inr = ocr_processor.parse_date_detailed(["Date: 03/05/2026"], currency_hint="INR")
        dt_usd, _, unc_usd = ocr_processor.parse_date_detailed(["Date: 03/05/2026"], currency_hint="USD")
        self.assertEqual(dt_inr, "2026-05-03")
        self.assertEqual(dt_usd, "2026-03-05")
        self.assertTrue(unc_inr)
        self.assertTrue(unc_usd)

    def test_spatial_line_reconstruction_multi_column_and_tilt(self):
        results = [
            ([[20, 100], [180, 88], [180, 112], [20, 124]], "Masala Dosa", 0.95),
            ([[400, 74], [490, 67], [490, 91], [400, 98]], "Rs. 85.00", 0.92),
            ([[20, 145], [160, 135], [160, 159], [20, 169]], "Filter Coffee", 0.94),
            ([[400, 119], [490, 112], [490, 136], [400, 143]], "Rs. 60.00", 0.93),
        ]
        lines, mean_conf = ocr_processor.reconstruct_lines_from_ocr_results(results)
        self.assertEqual(len(lines), 2, f"Expected 2 reconstructed rows, got: {lines}")
        self.assertIn("Masala Dosa", lines[0])
        self.assertIn("85.00", lines[0])
        self.assertIn("Filter Coffee", lines[1])
        self.assertIn("60.00", lines[1])
        self.assertGreater(mean_conf, 0.9)

    def test_separated_repo_and_diverse_synthetic_evaluation(self):
        res = run_benchmark(verbose=True)
        syn = res["synthetic"]
        repo = res["repo"]
        self.assertGreaterEqual(repo["merchant_accuracy"], 1.0)
        self.assertGreaterEqual(repo["date_accuracy"], 1.0)
        self.assertGreaterEqual(repo["total_accuracy"], 1.0)
        self.assertGreaterEqual(syn["merchant_accuracy"], 0.90)
        self.assertGreaterEqual(syn["date_accuracy"], 0.90)
        self.assertGreaterEqual(syn["total_accuracy"], 0.90)
        self.assertGreaterEqual(syn["currency_accuracy"], 0.90)
        self.assertGreaterEqual(syn["line_item_precision"], 0.90)
        self.assertGreaterEqual(syn["line_item_recall"], 0.85)


if __name__ == "__main__":
    run_benchmark(verbose=True)

"""
create_sample_receipt.py - Generate a sample receipt image for live demo and testing.
"""

from PIL import Image, ImageDraw, ImageFont
import os

def generate_receipt():
    # Create white canvas for receipt
    width, height = 450, 600
    image = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(image)

    # Basic border
    draw.rectangle([(10, 10), (width - 10, height - 10)], outline="#333333", width=2)
    
    # Receipt text lines
    lines = [
        ("UDUPI DELIGHT RESTAURANT", True, 20),
        ("MG Road, Bengaluru - 560001", False, 12),
        ("GSTIN: 29AAAAA0000A1Z5", False, 11),
        ("--------------------------------------------", False, 12),
        ("Date: 2026-11-21     Time: 13:45", False, 12),
        ("Order No: 4892      Table: 04", False, 12),
        ("--------------------------------------------", False, 12),
        ("1x Masala Dosa            Rs. 85.00", False, 13),
        ("1x Paneer Butter Masala   Rs. 240.00", False, 13),
        ("3x Butter Naan            Rs. 135.00", False, 13),
        ("2x Filter Coffee          Rs. 60.00", False, 13),
        ("1x Mineral Water          Rs. 30.00", False, 13),
        ("--------------------------------------------", False, 12),
        ("Subtotal:                 Rs. 550.00", False, 13),
        ("CGST (2.5%):              Rs. 13.75", False, 12),
        ("SGST (2.5%):              Rs. 13.75", False, 12),
        ("Service Charge:           Rs. 20.00", False, 12),
        ("--------------------------------------------", False, 12),
        ("TOTAL AMOUNT:             Rs. 597.50", True, 16),
        ("--------------------------------------------", False, 12),
        ("Payment Mode: UPI / GPay", False, 12),
        ("THANK YOU! VISIT AGAIN", True, 14)
    ]

    y = 30
    for text, is_bold, size in lines:
        draw.text((40, y), text, fill="black")
        y += size + 10

    output_path = os.path.join(os.path.dirname(__file__), "sample_receipt.png")
    image.save(output_path)
    print(f"Sample receipt saved to {output_path}")

if __name__ == "__main__":
    generate_receipt()

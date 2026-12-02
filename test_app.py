"""
test_app.py - Exhaustive Automated Verification Suite for FinSmart AI
Checks all core modules:
1. SQLite Database Persistence, Schema Migration, & Currency Isolation
2. Naive Bayes Classification & Probabilities
3. Real EasyOCR Receipt Text Extraction, Currency Detection & Line-Item Parsing
4. Dashboard & Analytics Real-Data Verification & Multi-Currency Separation
5. Transaction History Filtering, Multi-Currency Management & CSV Export
"""

import os
import sys
import unittest
import sqlite3
import pandas as pd
import numpy as np

import database
import sample_data
import ml_classifier
import ocr_processor

DB_PATH = database.DB_FILE
RECEIPT_PATH = os.path.join(os.path.dirname(__file__), "sample_receipt.png")


class Test01_SQLitePersistence(unittest.TestCase):
    """Test Suite 1: SQLite Database Persistence, Schema Migration & Currency Isolation"""

    @classmethod
    def setUpClass(cls):
        database.init_db()

    def test_01_db_file_and_schema(self):
        """Verify SQLite file exists and table schema has required columns including currency."""
        self.assertTrue(os.path.exists(DB_PATH), f"Database file does not exist at {DB_PATH}")
        conn = database.get_connection()
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(expenses)")
        columns = {row["name"]: row["type"].upper() for row in cursor.fetchall()}
        conn.close()

        required = ["id", "expense_date", "amount", "category", "description", "source", "currency", "created_at"]
        for col in required:
            self.assertIn(col, columns, f"Column '{col}' missing from SQLite schema")

    def test_02_insert_and_retrieve_manual_expense(self):
        """Test inserting a manual expense and reading it back with default INR currency."""
        new_id = database.add_expense(
            expense_date="2026-11-21",
            amount=420.50,
            category="Food & Dining",
            description="Automated Test Lunch Biryani",
            source="manual"
        )
        self.assertIsInstance(new_id, int)
        self.assertGreater(new_id, 0)

        df = database.get_all_expenses()
        row = df[df["id"] == new_id]
        self.assertEqual(len(row), 1)
        self.assertEqual(float(row.iloc[0]["amount"]), 420.50)
        self.assertEqual(row.iloc[0]["category"], "Food & Dining")
        self.assertEqual(row.iloc[0]["description"], "Automated Test Lunch Biryani")
        self.assertEqual(row.iloc[0]["source"], "manual")
        self.assertEqual(row.iloc[0]["currency"], "INR")

        # Cleanup
        database.delete_expense(new_id)

    def test_03_insert_and_retrieve_ocr_expense(self):
        """Test inserting an OCR-sourced expense with source='ocr' and currency='INR'."""
        new_id = database.add_expense(
            expense_date="2026-11-21",
            amount=597.50,
            category="Food & Dining",
            description="UDUPI DELIGHT RESTAURANT",
            source="ocr",
            currency="INR"
        )
        df = database.get_all_expenses()
        row = df[df["id"] == new_id]
        self.assertEqual(len(row), 1)
        self.assertEqual(row.iloc[0]["source"], "ocr")
        self.assertEqual(row.iloc[0]["currency"], "INR")

        # Cleanup
        database.delete_expense(new_id)

    def test_04_delete_existing_and_nonexistent(self):
        """Test deletion of existing row returns True; non-existent returns False."""
        temp_id = database.add_expense(
            expense_date="2026-11-21",
            amount=99.0,
            category="Shopping",
            description="Temporary Item for Deletion",
            source="manual"
        )
        self.assertTrue(database.delete_expense(temp_id))
        self.assertFalse(database.delete_expense(temp_id))
        self.assertFalse(database.delete_expense(9999999))

    def test_05_input_validation_errors(self):
        """Verify invalid amounts or empty descriptions raise ValueError."""
        with self.assertRaises(ValueError):
            database.add_expense("2026-11-21", 0.0, "Food & Dining", "Free Meal")

        with self.assertRaises(ValueError):
            database.add_expense("2026-11-21", -50.0, "Food & Dining", "Negative Meal")

        with self.assertRaises(ValueError):
            database.add_expense("2026-11-21", 100.0, "Food & Dining", "   ")

    def test_06_currency_isolation_in_database(self):
        """Verify transactions in different currencies are never incorrectly added together."""
        id_inr = database.add_expense("2026-11-22", 1000.0, "Shopping", "INR Test Item", "manual", "INR")
        id_usd = database.add_expense("2026-11-22", 50.0, "Shopping", "USD Test Item", "manual", "USD")

        stats_inr = database.get_expense_stats("INR")
        stats_usd = database.get_expense_stats("USD")

        # Total spending in USD must be exactly 50.0 (or include any other USD rows, but NOT INR rows)
        df_usd = database.get_all_expenses(currency="USD")
        self.assertAlmostEqual(stats_usd["total_spending"], float(df_usd["amount"].sum()), places=2)
        self.assertEqual(stats_usd["currency"], "USD")

        # INR stats must not include the USD 50.0 transaction
        df_inr = database.get_all_expenses(currency="INR")
        self.assertAlmostEqual(stats_inr["total_spending"], float(df_inr["amount"].sum()), places=2)
        self.assertEqual(stats_inr["currency"], "INR")

        # Currencies list should contain both INR and USD
        currencies = database.get_available_currencies()
        self.assertIn("INR", currencies)
        self.assertIn("USD", currencies)

        # Cleanup
        database.delete_expense(id_inr)
        database.delete_expense(id_usd)


class Test02_NaiveBayesClassifier(unittest.TestCase):
    """Test Suite 2: Machine Learning Categorization Module"""

    def test_01_model_training_and_accuracy(self):
        """Verify classifier accuracy is genuine and above baseline (>0.4 on 8-class test split)."""
        metrics = ml_classifier.classifier.get_metrics()
        self.assertIn("accuracy", metrics)
        self.assertGreater(metrics["accuracy"], 0.4)
        self.assertEqual(metrics["classes_count"], 8)
        self.assertGreater(metrics["total_samples"], 50)

    def test_02_predictions_across_all_categories(self):
        """Verify accurate classification on standard category test samples."""
        eval_cases = [
            ("Swiggy chicken biryani order dinner", "Food & Dining"),
            ("BMTC bus pass renewal and metro token", "Transportation"),
            ("Apollo Pharmacy cough syrup paracetamol", "Healthcare & Medical"),
            ("BESCOM monthly electricity power bill", "Utilities & Bills"),
            ("Netflix 4K subscription streaming", "Entertainment"),
            ("Supermarket milk bread eggs grocery", "Groceries"),
            ("Decathlon sports gym shoes bag", "Shopping"),
            ("VTU college exam registration fees", "Education & Stationery")
        ]

        for text, expected in eval_cases:
            pred, conf, probs = ml_classifier.predict_category(text)
            self.assertIsInstance(pred, str)
            self.assertEqual(pred, expected, f"Expected '{expected}' for '{text}', got '{pred}'")
            self.assertGreater(conf, 0.0)
            self.assertLessEqual(conf, 1.0)
            # Probabilities must sum to ~1.0
            total_prob = sum(probs.values())
            self.assertAlmostEqual(total_prob, 1.0, places=4)

    def test_03_edge_cases(self):
        """Verify classifier handles empty text, gibberish, and symbols gracefully."""
        # Empty text
        pred, conf, probs = ml_classifier.predict_category("")
        self.assertEqual(pred, "Food & Dining")
        self.assertEqual(conf, 0.0)

        # Whitespace
        pred, conf, probs = ml_classifier.predict_category("    ")
        self.assertEqual(pred, "Food & Dining")

        # Unknown vocabulary
        pred, conf, probs = ml_classifier.predict_category("xyzqwk jfkldsjafkl qwertyuiop")
        self.assertIn(pred, sample_data.EXPENSE_CATEGORIES)
        self.assertGreater(conf, 0.0)

        # Special symbols
        pred, conf, probs = ml_classifier.predict_category("### $$$ 100% !!!")
        self.assertIn(pred, sample_data.EXPENSE_CATEGORIES)


class Test03_ReceiptOCRProcessor(unittest.TestCase):
    """Test Suite 3: Real Optical Character Recognition Module"""

    def test_01_local_model_weights_exist(self):
        """Confirm EasyOCR offline model weights are cached in project directory."""
        craft_model = os.path.join(ocr_processor.MODELS_DIR, "craft_mlt_25k.pth")
        eng_model = os.path.join(ocr_processor.MODELS_DIR, "english_g2.pth")
        self.assertTrue(os.path.exists(craft_model), "CRAFT model weight file missing")
        self.assertTrue(os.path.exists(eng_model), "English recognition model weight file missing")

    def test_02_sample_receipt_image_exists(self):
        """Confirm demo receipt image exists."""
        self.assertTrue(os.path.exists(RECEIPT_PATH), f"Receipt not found at {RECEIPT_PATH}")

    def test_03_real_ocr_text_extraction(self):
        """Test EasyOCR text extraction and field parser on sample INR receipt."""
        result = ocr_processor.process_receipt_image(RECEIPT_PATH)

        # 1. Genuine text extraction
        self.assertIn("lines", result)
        self.assertGreater(len(result["lines"]), 10, "OCR should detect at least 10 lines")
        self.assertIn("raw_text", result)
        self.assertIn("UDUPI", result["raw_text"].upper())

        # 2. Parsed Amount
        self.assertEqual(result["amount"], 597.50, f"Expected 597.50, got {result['amount']}")

        # 3. Currency Detection for INR receipt
        self.assertEqual(result["currency"], "INR")
        self.assertEqual(result["currency_symbol"], "₹")
        self.assertTrue(result["currency_detected"], "Currency should be detected as INR for sample receipt")

        # 4. Parsed Date
        self.assertEqual(result["date"], "2026-11-21", f"Expected 2026-11-21, got {result['date']}")
        self.assertTrue(result["date_detected"], "Date should be flagged as detected for sample receipt")

        # 5. Parsed Description
        self.assertIn("UDUPI", result["description"].upper())

        # 6. Suggested Category
        self.assertEqual(result["suggested_category"], "Food & Dining")
        self.assertGreater(result["category_confidence"], 0.0)

        # 7. Extracted Line Items
        self.assertIn("line_items", result)
        self.assertIsInstance(result["line_items"], list)
        self.assertGreaterEqual(len(result["line_items"]), 4, "Line items should be extracted from sample receipt")
        
        # Verify split multi-line item '3x Butte' + 'Naan' was combined
        item_names = [it["item"] for it in result["line_items"]]
        self.assertTrue(any("Naan" in name for name in item_names), "Expected Naan in extracted items")
        for it in result["line_items"]:
            self.assertIn("item", it)
            self.assertIn("price", it)
            self.assertIsInstance(it["price"], float)
            self.assertGreater(it["price"], 0.0)

    def test_04_supermarket_receipt_format_and_watermark_rejection(self):
        """Test supermarket receipt with Alamy watermarks, store #, split total, and missing date."""
        supermarket_lines = [
            "alamy",
            "a alamy stock photo",
            "SUPERMARKET",
            "Store #123",
            "123 Main Street",
            "Organic Milk  $3.49",
            "Bread  $2.50",
            "Apples  $4.80",
            "SUBTOTAL  $10.79",
            "TAX  $1.20",
            "TOTAL",
            "$52",
            "79",
            "CASH $60.00",
            "CHANGE $7.21",
            "Image ID: D456XY",
            "www.alamy.com"
        ]

        # 1. Merchant Extraction: Must prioritize SUPERMARKET and reject 'alamy'
        merchant = ocr_processor.parse_description(supermarket_lines)
        self.assertNotIn("alamy", merchant.lower(), "Watermark 'alamy' must not be extracted as merchant")
        self.assertIn("SUPERMARKET", merchant.upper())

        # 2. Currency Detection: Must detect USD and '$' symbol
        curr_code, curr_sym, curr_det = ocr_processor.detect_currency(supermarket_lines)
        self.assertEqual(curr_code, "USD")
        self.assertEqual(curr_sym, "$")
        self.assertTrue(curr_det)

        # 3. Split Total Extraction: Must combine '$52' + '79' into 52.79
        total_amt = ocr_processor.parse_amount(supermarket_lines)
        self.assertEqual(total_amt, 52.79, f"Expected 52.79 for split total, got {total_amt}")

        # 4. Missing Date Handling: Must NOT silently assign today's date
        parsed_dt, is_detected = ocr_processor.parse_date(supermarket_lines)
        self.assertIsNone(parsed_dt, "Date should be None when no date is present on receipt")
        self.assertFalse(is_detected, "date_detected flag should be False when no date is present")

        # 5. Line Items: Must preserve individual item descriptions and prices
        items = ocr_processor.parse_line_items(supermarket_lines)
        self.assertEqual(len(items), 3, f"Expected exactly 3 items, got {len(items)}: {items}")
        item_dict = {it["item"]: it["price"] for it in items}
        self.assertIn("Organic Milk", item_dict)
        self.assertEqual(item_dict["Organic Milk"], 3.49)
        self.assertIn("Bread", item_dict)
        self.assertEqual(item_dict["Bread"], 2.50)
        self.assertIn("Apples", item_dict)
        self.assertEqual(item_dict["Apples"], 4.80)

    def test_05_watermark_and_noise_filtering(self):
        """Verify is_watermark_or_noise accurately catches stock photo artifacts and noise."""
        watermarks = [
            "alamy", "a alamy stock photo", "Alamy.com", "www.alamy.com",
            "Image ID: 2ABC123", "Shutterstock", "photo id: 98721",
            "a", "---", "===", "***"
        ]
        for wm in watermarks:
            self.assertTrue(ocr_processor.is_watermark_or_noise(wm), f"Failed to filter watermark: '{wm}'")

        valid_headers = ["SUPERMARKET", "Store #123", "UDUPI DELIGHT RESTAURANT", "Organic Milk $3.49"]
        for valid in valid_headers:
            self.assertFalse(ocr_processor.is_watermark_or_noise(valid), f"Incorrectly filtered valid text: '{valid}'")

    def test_06_split_amount_variations(self):
        """Verify amount parser handles various split and adjacent formats near TOTAL."""
        # Variation A: TOTAL on line 0, $52 on line 1, 79 on line 2
        var_a = ["TOTAL", "$52", "79"]
        self.assertEqual(ocr_processor.parse_amount(var_a), 52.79)

        # Variation B: TOTAL $52 on line 0, 79 on line 1
        var_b = ["TOTAL $52", "79"]
        self.assertEqual(ocr_processor.parse_amount(var_b), 52.79)

        # Variation C: TOTAL on line 0, 52 on line 1, .79 on line 2
        var_c = ["TOTAL", "52", ".79"]
        self.assertEqual(ocr_processor.parse_amount(var_c), 52.79)

        # Variation D: Items preceding TOTAL - must prioritize TOTAL amount over item amounts
        var_d = ["Item A  $15.00", "Item B  $25.00", "SUBTOTAL  $40.00", "TOTAL", "$42", "50"]
        self.assertEqual(ocr_processor.parse_amount(var_d), 42.50)

    def test_07_date_parser_missing_vs_present(self):
        """Verify parse_date correctly distinguishes present dates from missing dates."""
        # Missing date
        dt_none, det_none = ocr_processor.parse_date(["SUPERMARKET", "Store #123", "TOTAL $52.79"])
        self.assertIsNone(dt_none)
        self.assertFalse(det_none)

        # Present date formats
        dt_iso, det_iso = ocr_processor.parse_date(["Date: 2026-11-22", "TOTAL $10.00"])
        self.assertEqual(dt_iso, "2026-11-22")
        self.assertTrue(det_iso)

        dt_us, det_us = ocr_processor.parse_date(["11/22/2026 14:30", "TOTAL $10.00"])
        self.assertEqual(dt_us, "2026-11-22")
        self.assertTrue(det_us)

    def test_08_currency_detection_variations(self):
        """Verify detect_currency detects INR, USD, EUR, GBP and flags ambiguous receipts."""
        # INR receipt lines
        inr_lines = ["CAFE COFFEE DAY", "Espresso  Rs. 120.00", "TOTAL  ₹120.00"]
        code, sym, det = ocr_processor.detect_currency(inr_lines)
        self.assertEqual(code, "INR")
        self.assertEqual(sym, "₹")
        self.assertTrue(det)

        # USD receipt lines
        usd_lines = ["Walmart Supercenter", "Item $12.99", "TOTAL $12.99"]
        code, sym, det = ocr_processor.detect_currency(usd_lines)
        self.assertEqual(code, "USD")
        self.assertEqual(sym, "$")
        self.assertTrue(det)

        # EUR receipt lines
        eur_lines = ["Boulangerie Paris", "Baguette  €1.80", "TOTAL  €1.80"]
        code, sym, det = ocr_processor.detect_currency(eur_lines)
        self.assertEqual(code, "EUR")
        self.assertEqual(sym, "€")
        self.assertTrue(det)

        # GBP receipt lines
        gbp_lines = ["London Grocery", "Fish & Chips  £8.50", "TOTAL  £8.50"]
        code, sym, det = ocr_processor.detect_currency(gbp_lines)
        self.assertEqual(code, "GBP")
        self.assertEqual(sym, "£")
        self.assertTrue(det)

        # Ambiguous receipt (no currency symbol) -> returns detected=False
        ambig_lines = ["Generic Store", "Item 10.00", "TOTAL 10.00"]
        code, sym, det = ocr_processor.detect_currency(ambig_lines)
        self.assertFalse(det, "Should flag currency as unconfirmed when no symbol is present")

        # Conflicting currency receipt -> returns detected=False
        conflict_lines = ["Currency Exchange", "1 USD = 83.50 INR", "TOTAL $50.00"]
        code, sym, det = ocr_processor.detect_currency(conflict_lines)
        self.assertFalse(det, "Should flag currency as ambiguous when multiple currencies appear")

    def test_09_imperfect_spacing_and_split_descriptions(self):
        """Verify parse_line_items handles attached currency symbols, trailing flags, and multi-line descriptions."""
        test_lines = [
            "Organic Milk$3.49",          # attached currency symbol
            "White Bread 2.50F",          # trailing tax flag
            "Gala Apples  $4.80",         # normal spacing
            "FRESH ORGANIC",              # split description line 1
            "BABY SPINACH",               # split description line 2
            "$2.99",                      # price on line 3
            "SUBTOTAL $13.78",            # excluded subtotal
            "TAX $1.10",                  # excluded tax
            "TOTAL $14.88"                # excluded total
        ]
        items = ocr_processor.parse_line_items(test_lines)
        self.assertEqual(len(items), 4, f"Expected 4 items, got: {items}")
        item_dict = {it["item"]: it["price"] for it in items}
        self.assertIn("Organic Milk", item_dict)
        self.assertEqual(item_dict["Organic Milk"], 3.49)
        self.assertIn("White Bread", item_dict)
        self.assertEqual(item_dict["White Bread"], 2.50)
        self.assertIn("Gala Apples", item_dict)
        self.assertEqual(item_dict["Gala Apples"], 4.80)
        self.assertIn("FRESH ORGANIC BABY SPINACH", item_dict)
        self.assertEqual(item_dict["FRESH ORGANIC BABY SPINACH"], 2.99)


class Test04_DashboardDataIntegrity(unittest.TestCase):
    """Test Suite 4: Dashboard Real-Data & Multi-Currency Analytics Verification"""

    def test_01_dashboard_stats_match_sql_aggregates(self):
        """Verify dashboard KPIs match live SQL aggregate queries for INR currency."""
        stats = database.get_expense_stats(currency="INR")
        conn = database.get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*), SUM(amount), AVG(amount) FROM expenses WHERE currency = 'INR'")
        row = cursor.fetchone()
        expected_count = row[0]
        expected_total = float(row[1]) if row[1] is not None else 0.0
        expected_avg = float(row[2]) if row[2] is not None else 0.0
        conn.close()

        self.assertEqual(stats["transaction_count"], expected_count)
        self.assertAlmostEqual(stats["total_spending"], expected_total, places=2)
        self.assertAlmostEqual(stats["average_expense"], expected_avg, places=2)

    def test_02_category_aggregates_match_database(self):
        """Verify category breakdown aggregates match SQL GROUP BY query for INR."""
        df = database.get_all_expenses(currency="INR")
        if not df.empty:
            cat_df = df.groupby("category")["amount"].sum()

            conn = database.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT category, SUM(amount) FROM expenses WHERE currency = 'INR' GROUP BY category")
            for cat, sql_sum in cursor.fetchall():
                self.assertAlmostEqual(cat_df[cat], float(sql_sum), places=2)
            conn.close()


class Test05_TransactionHistoryAndExport(unittest.TestCase):
    """Test Suite 5: History Filtering, Multi-Currency Management and CSV Export"""

    def test_01_filtering_by_category(self):
        """Verify filtering DataFrame by category returns only selected categories."""
        df = database.get_all_expenses()
        if not df.empty:
            target_cat = "Food & Dining"
            filtered = df[df["category"] == target_cat]
            for c in filtered["category"]:
                self.assertEqual(c, target_cat)

    def test_02_filtering_by_source(self):
        """Verify filtering DataFrame by source ('manual' vs 'ocr')."""
        df = database.get_all_expenses()
        manual_subset = df[df["source"] == "manual"]
        for s in manual_subset["source"]:
            self.assertEqual(s, "manual")

    def test_03_csv_export_format(self):
        """Verify CSV export contains valid header and data rows including currency."""
        df = database.get_all_expenses()
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        csv_text = csv_bytes.decode("utf-8")
        self.assertIn("id,expense_date,amount,category,description,source,currency,created_at", csv_text)

    def test_04_filtering_by_currency(self):
        """Verify filtering DataFrame by currency returns only records matching that currency."""
        test_usd_id = database.add_expense("2026-11-22", 75.0, "Entertainment", "USD Filter Test", "manual", "USD")
        df_all = database.get_all_expenses()
        usd_rows = df_all[df_all["currency"] == "USD"]
        self.assertGreaterEqual(len(usd_rows), 1)
        for c in usd_rows["currency"]:
            self.assertEqual(c, "USD")
        database.delete_expense(test_usd_id)


if __name__ == "__main__":
    unittest.main()

"""
test_forecaster.py - Automated tests for forecaster.py (Prophet Month-End Forecaster)
Uses a temporary SQLite database so live project data in finsmart.db is untouched.
"""

import os
import tempfile
import unittest
from datetime import date, timedelta

import database
import forecaster


class Test06_MonthEndForecaster(unittest.TestCase):
    def setUp(self):
        self.orig_db_file = database.DB_FILE
        self.tmp_dir = tempfile.TemporaryDirectory()
        database.DB_FILE = os.path.join(self.tmp_dir.name, "test_forecast.db")
        database.init_db()

    def tearDown(self):
        database.DB_FILE = self.orig_db_file
        self.tmp_dir.cleanup()

    def test_01_insufficient_data_guardrail(self):
        """Empty or sparse series should safely return status='insufficient_data'."""
        res_empty = forecaster.forecast_month_end_spending("INR", ref_date=date(2026, 11, 22))
        self.assertEqual(res_empty["status"], "insufficient_data")
        self.assertIsNone(res_empty["estimated_month_end"])
        self.assertEqual(res_empty["actual_to_date"], 0.0)

        # Add only 2 days of expenses (below MIN_UNIQUE_DAYS=5)
        database.add_expense("2026-11-10", 200.0, "Food & Dining", "Lunch", currency="INR")
        database.add_expense("2026-11-11", 350.0, "Transportation", "Cab", currency="INR")

        res_sparse = forecaster.forecast_month_end_spending("INR", ref_date=date(2026, 11, 22))
        self.assertEqual(res_sparse["status"], "insufficient_data")
        self.assertEqual(res_sparse["actual_to_date"], 550.0)
        self.assertIsNone(res_sparse["predicted_remaining"])

    def test_02_currency_isolation_in_forecast(self):
        """USD expenses must not affect an INR forecast."""
        base = date(2026, 11, 10)
        for i in range(6):
            d_str = (base + timedelta(days=i)).isoformat()
            database.add_expense(d_str, 100.0 + i * 25.0, "Food & Dining", f"INR item {i}", currency="INR")
            database.add_expense(d_str, 9000.0, "Shopping", f"USD item {i}", currency="USD")

        inr_res = forecaster.forecast_month_end_spending("INR", ref_date=date(2026, 11, 22))
        self.assertEqual(inr_res["status"], "ok")
        self.assertEqual(inr_res["currency"], "INR")
        # Actual MTD in INR should be sum of 100, 125, 150, 175, 200, 225 = 975.0 (not inflated by USD)
        self.assertAlmostEqual(inr_res["actual_to_date"], 975.0, places=2)
        self.assertTrue((inr_res["daily_history"]["y"] < 1000.0).all())

    def test_03_valid_prophet_forecast_structure(self):
        """Forecast with enough varied daily data returns valid totals and DataFrame."""
        base = date(2026, 11, 12)
        amounts = [120.0, 240.0, 90.0, 310.0, 180.0, 275.0, 150.0]
        for idx, amt in enumerate(amounts):
            d_str = (base + timedelta(days=idx)).isoformat()
            database.add_expense(d_str, amt, "Food & Dining", f"Expense {idx}", currency="INR")

        res = forecaster.forecast_month_end_spending("INR", ref_date=date(2026, 11, 22))
        self.assertEqual(res["status"], "ok")
        self.assertAlmostEqual(res["actual_to_date"], sum(amounts), places=2)
        self.assertGreaterEqual(res["predicted_remaining"], 0.0)
        self.assertAlmostEqual(
            res["estimated_month_end"],
            res["actual_to_date"] + res["predicted_remaining"],
            places=5,
        )
        self.assertFalse(res["forecast_df"].empty)
        for col in ["ds", "yhat", "yhat_lower", "yhat_upper", "y_actual", "is_future"]:
            self.assertIn(col, res["forecast_df"].columns)


if __name__ == "__main__":
    unittest.main()
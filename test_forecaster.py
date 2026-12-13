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

    def test_04_one_day_multiple_txns_and_zero_fill_days(self):
        """One-day history is insufficient; multiple txns per day sum; gaps fill with 0.0."""
        # Multiple transactions on a single day -> still 1 unique day -> insufficient_data
        database.add_expense("2026-11-10", 150.0, "Food & Dining", "Lunch", currency="INR")
        database.add_expense("2026-11-10", 250.0, "Shopping", "Shirt", currency="INR")
        res_one_day = forecaster.forecast_month_end_spending("INR", ref_date=date(2026, 11, 20))
        self.assertEqual(res_one_day["status"], "insufficient_data")
        self.assertEqual(res_one_day["actual_to_date"], 400.0)

        # Add 4 more varied days with gaps in between (Nov 12, 14, 17, 19)
        database.add_expense("2026-11-12", 180.0, "Groceries", "Milk", currency="INR")
        database.add_expense("2026-11-14", 320.0, "Transportation", "Fuel", currency="INR")
        database.add_expense("2026-11-17", 450.0, "Utilities & Bills", "Power", currency="INR")
        database.add_expense("2026-11-19", 210.0, "Entertainment", "Movie", currency="INR")

        daily = forecaster.prepare_daily_series("INR", end_date=date(2026, 11, 20), fill_missing_zeros=True)
        # Span Nov 10..Nov 20 = 11 calendar days; Nov 10 summed to 400.0; 6 zero-spend days
        self.assertEqual(len(daily), 11)
        nov10_val = float(daily.loc[daily["ds"] == "2026-11-10", "y"].iloc[0])
        nov11_val = float(daily.loc[daily["ds"] == "2026-11-11", "y"].iloc[0])
        self.assertAlmostEqual(nov10_val, 400.0, places=2)
        self.assertEqual(nov11_val, 0.0)
        self.assertEqual(int(daily["is_zero_day"].sum()), 6)

    def test_05_large_one_time_outlier_isolation_preserves_db(self):
        """Large one-time expense must be isolated in forecast without modifying SQLite."""
        base = date(2026, 11, 1)
        for i in range(15):
            amt = 250.0 + (i % 4) * 75.0
            database.add_expense((base + timedelta(days=i)).isoformat(), amt, "Food & Dining", f"Meal {i}", currency="INR")
        # Add one-time 40,000 fee + everyday spend in Dec
        database.add_expense("2026-12-13", 40000.0, "Education & Stationery", "College Fee", currency="INR")
        database.add_expense("2026-12-13", 300.0, "Food & Dining", "Lunch", currency="INR")

        res = forecaster.forecast_month_end_spending("INR", ref_date=date(2026, 12, 13))
        self.assertEqual(res["status"], "ok")
        self.assertAlmostEqual(res["actual_to_date"], 40300.0, places=2)
        self.assertTrue(len(res["outliers"]) >= 1)
        self.assertEqual(res["outliers"][0]["amount"], 40000.0)
        self.assertIsNotNone(res["unadjusted_comparison"])
        # Adjusted forecast must remain bounded near normal pace rather than exploding
        self.assertLess(res["predicted_remaining"], 15000.0)
        self.assertLess(res["estimated_month_end"], res["unadjusted_comparison"]["estimated_month_end"])
        # Legitimate DB record must remain untouched
        all_df = database.get_all_expenses(currency="INR")
        self.assertTrue((all_df["amount"] == 40000.0).any())

    def test_06_completed_month_and_non_negative_downward_trend(self):
        """Completed month yields 0 remaining; steep downward series never predicts negative."""
        # Steeply decreasing series toward zero
        base = date(2026, 11, 1)
        amounts = [2000.0, 1500.0, 1000.0, 600.0, 300.0, 100.0, 50.0, 20.0]
        for idx, amt in enumerate(amounts):
            database.add_expense((base + timedelta(days=idx)).isoformat(), amt, "Shopping", f"Drop {idx}", currency="INR")

        res_mid = forecaster.forecast_month_end_spending("INR", ref_date=date(2026, 11, 15))
        self.assertEqual(res_mid["status"], "ok")
        self.assertGreaterEqual(res_mid["predicted_remaining"], 0.0)
        self.assertTrue((res_mid["forecast_df"]["yhat"] >= 0.0).all())
        self.assertTrue((res_mid["forecast_df"]["yhat_lower"] >= 0.0).all())

        # Completed month (ref_date == Nov 30) -> remaining must be 0.0
        res_done = forecaster.forecast_month_end_spending("INR", ref_date=date(2026, 11, 30))
        self.assertEqual(res_done["status"], "ok")
        self.assertEqual(res_done["predicted_remaining"], 0.0)
        self.assertTrue(res_done["data_summary"]["is_month_complete"])
        self.assertAlmostEqual(res_done["estimated_month_end"], sum(amounts), places=2)

    def test_07_backtest_holdout_evaluation_and_insufficient_guard(self):
        """Backtesting trains strictly before cutoff and evaluates unseen period vs baseline."""
        # Empty/sparse should return insufficient_data honestly
        bt_empty = forecaster.backtest_forecast("INR", eval_days=7)
        self.assertEqual(bt_empty["status"], "insufficient_data")

        # Realistic 45-day daily spending pattern (weekdays ~300, weekends ~520, some zero days + 1 spike)
        start = date(2026, 10, 1)
        for day_idx in range(45):
            cur = start + timedelta(days=day_idx)
            if day_idx % 5 == 4:
                continue  # zero-spend day
            amt = 520.0 if cur.weekday() >= 5 else (280.0 + (day_idx % 3) * 40.0)
            database.add_expense(cur.isoformat(), amt, "Food & Dining", f"Daily {day_idx}", currency="INR")
        # Add one-time laptop outlier in training period
        database.add_expense("2026-10-15", 35000.0, "Shopping", "Laptop one-time", currency="INR")

        bt = forecaster.backtest_forecast("INR", eval_days=14, end_date=date(2026, 11, 14))
        self.assertEqual(bt["status"], "ok")
        self.assertGreater(bt["actual_period_total"], 0.0)
        self.assertGreaterEqual(bt["prophet_daily_mae"], 0.0)
        self.assertGreaterEqual(bt["baseline_daily_mae"], 0.0)
        # Outlier isolation keeps 14-day period prediction realistic (not blown up by 35k laptop)
        self.assertLess(bt["prophet_period_total"], 10000.0)
        print(
            f"\n[Backtest 14-day Holdout] Actual={bt['actual_period_total']:.2f} | "
            f"Prophet={bt['prophet_period_total']:.2f} (MAE={bt['prophet_daily_mae']:.2f}, RMSE={bt['prophet_daily_rmse']:.2f}) | "
            f"Baseline={bt['baseline_period_total']:.2f} (MAE={bt['baseline_daily_mae']:.2f}, RMSE={bt['baseline_daily_rmse']:.2f})"
        )


if __name__ == "__main__":
    unittest.main()
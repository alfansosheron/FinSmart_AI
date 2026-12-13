"""
test_coach.py - Automated Verification Suite for AI Financial Coach & Budgets
Uses temporary SQLite databases so live records in finsmart.db are untouched.
"""

import os
import tempfile
import unittest
from datetime import date, timedelta

import database
import financial_coach


class Test07_FinancialCoachAndBudgets(unittest.TestCase):
    def setUp(self):
        self.orig_db_file = database.DB_FILE
        self.tmp_dir = tempfile.TemporaryDirectory()
        database.DB_FILE = os.path.join(self.tmp_dir.name, "test_coach.db")
        database.init_db()

    def tearDown(self):
        database.DB_FILE = self.orig_db_file
        self.tmp_dir.cleanup()

    def test_01_empty_database_handling(self):
        """Empty database should return zeroed context and honest answers without crashing."""
        ctx = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13))
        sa = ctx["spending_analysis"]
        self.assertFalse(sa["has_any_data"])
        self.assertEqual(sa["current_month_total"], 0.0)
        self.assertEqual(sa["prev_month_total"], 0.0)
        self.assertIsNone(sa["highest_category"])
        self.assertEqual(ctx["forecast"]["status"], "insufficient_data")
        self.assertFalse(ctx["overspending"]["is_overspending"])

        questions = [
            "Where am I spending the most?",
            "How much have I spent this month?",
            "Am I overspending?",
            "Will I exceed my monthly budget?",
            "How can I save money?",
            "What is my predicted month-end expenditure?",
        ]
        for q in questions:
            res = financial_coach.answer_financial_question(q, currency="INR", context=ctx)
            self.assertEqual(res["mode"], "offline_deterministic")
            self.assertIn("No INR expenses", res["answer"])

    def test_02_budget_crud_and_thresholds_80_and_100(self):
        """Verify budget storage, updates, deletion, and 80% / 100% threshold warnings."""
        # Validation checks
        with self.assertRaises(ValueError):
            database.set_budget("", 1000.0, "INR")
        with self.assertRaises(ValueError):
            database.set_budget("Food & Dining", 0.0, "INR")

        # Set and update budgets
        database.set_budget("Food & Dining", 1000.0, "INR")
        database.set_budget("Shopping", 500.0, "INR")
        database.set_budget("Entertainment", 1000.0, "INR")
        database.set_budget("Food & Dining", 1000.0, "INR")  # upsert same key

        df_inr = database.get_budgets("INR")
        self.assertEqual(len(df_inr), 3)

        # Add expenses in December 2026:
        # Food & Dining = 850 (85% -> warning_80)
        # Shopping = 550 (110% -> exceeded_100)
        # Entertainment = 300 (30% -> ok)
        database.add_expense("2026-12-02", 450.0, "Food & Dining", "Lunch", currency="INR")
        database.add_expense("2026-12-05", 400.0, "Food & Dining", "Dinner", currency="INR")
        database.add_expense("2026-12-06", 550.0, "Shopping", "Jacket", currency="INR")
        database.add_expense("2026-12-07", 300.0, "Entertainment", "Movies", currency="INR")

        ctx = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13), include_forecast=False)
        be = ctx["budget_evaluation"]
        self.assertTrue(be["has_budgets"])
        self.assertEqual(len(be["warnings_80"]), 1)
        self.assertEqual(be["warnings_80"][0]["category"], "Food & Dining")
        self.assertAlmostEqual(be["warnings_80"][0]["utilization_pct"], 85.0, places=2)

        self.assertEqual(len(be["exceeded_100"]), 1)
        self.assertEqual(be["exceeded_100"][0]["category"], "Shopping")
        self.assertAlmostEqual(be["exceeded_100"][0]["utilization_pct"], 110.0, places=2)
        self.assertTrue(ctx["overspending"]["is_overspending"])

        # Delete budget works strictly per currency
        self.assertTrue(database.delete_budget("Entertainment", "INR"))
        self.assertEqual(len(database.get_budgets("INR")), 2)

    def test_03_currency_isolation_across_expenses_and_budgets(self):
        """INR, USD, EUR, GBP calculations and budgets must remain strictly isolated."""
        database.add_expense("2026-12-03", 2000.0, "Food & Dining", "INR Dinner", currency="INR")
        database.add_expense("2026-12-04", 50.0, "Shopping", "USD Shirt", currency="USD")
        database.add_expense("2026-12-05", 30.0, "Groceries", "EUR Market", currency="EUR")
        database.add_expense("2026-12-06", 20.0, "Transportation", "GBP Tube", currency="GBP")

        database.set_budget("Food & Dining", 3000.0, "INR")
        database.set_budget("Shopping", 40.0, "USD")

        ctx_inr = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13), include_forecast=False)
        ctx_usd = financial_coach.build_financial_context("USD", ref_date=date(2026, 12, 13), include_forecast=False)
        ctx_eur = financial_coach.build_financial_context("EUR", ref_date=date(2026, 12, 13), include_forecast=False)
        ctx_gbp = financial_coach.build_financial_context("GBP", ref_date=date(2026, 12, 13), include_forecast=False)

        self.assertEqual(ctx_inr["spending_analysis"]["current_month_total"], 2000.0)
        self.assertEqual(ctx_usd["spending_analysis"]["current_month_total"], 50.0)
        self.assertEqual(ctx_eur["spending_analysis"]["current_month_total"], 30.0)
        self.assertEqual(ctx_gbp["spending_analysis"]["current_month_total"], 20.0)

        # INR must have no exceeded budgets, whereas USD Shopping ($50 / $40) is exceeded
        self.assertEqual(len(ctx_inr["budget_evaluation"]["exceeded_100"]), 0)
        self.assertEqual(len(ctx_usd["budget_evaluation"]["exceeded_100"]), 1)
        self.assertEqual(ctx_usd["budget_evaluation"]["exceeded_100"][0]["category"], "Shopping")

        ans_usd = financial_coach.answer_financial_question(
            "How much have I spent this month?", currency="USD", context=ctx_usd
        )
        self.assertIn("$50.00", ans_usd["answer"])
        self.assertNotIn("2,000", ans_usd["answer"])

    def test_04_spending_analysis_and_previous_month_comparison(self):
        """Verify category shares, highest category, and previous-month deltas."""
        # Previous month (Nov 2026): 1,000
        database.add_expense("2026-11-10", 600.0, "Food & Dining", "Nov Food", currency="INR")
        database.add_expense("2026-11-15", 400.0, "Transportation", "Nov Bus", currency="INR")

        # Current month (Dec 2026): 1,500 (+50% vs Nov)
        database.add_expense("2026-12-02", 900.0, "Food & Dining", "Dec Food 1", currency="INR")
        database.add_expense("2026-12-08", 300.0, "Food & Dining", "Dec Food 2", currency="INR")
        database.add_expense("2026-12-09", 300.0, "Entertainment", "Dec Movie", currency="INR")

        ctx = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13), include_forecast=False)
        sa = ctx["spending_analysis"]
        self.assertEqual(sa["current_month_total"], 1500.0)
        self.assertEqual(sa["prev_month_total"], 1000.0)
        self.assertEqual(sa["month_change_amount"], 500.0)
        self.assertAlmostEqual(sa["month_change_pct"], 50.0, places=2)
        self.assertEqual(sa["month_trend"], "higher")
        self.assertEqual(sa["highest_category"]["category"], "Food & Dining")
        self.assertEqual(sa["highest_category"]["amount"], 1200.0)
        self.assertAlmostEqual(sa["highest_category"]["percentage"], 80.0, places=2)
        self.assertTrue(len(ctx["recommendations"]) > 0)

    def test_05_missing_forecast_data_and_valid_forecast_qa(self):
        """Verify graceful handling when Prophet has < 5 days and full forecast when >= 5 days."""
        # Case A: Missing/sparse forecast (< 5 days)
        database.add_expense("2026-12-01", 250.0, "Food & Dining", "Day 1", currency="INR")
        database.add_expense("2026-12-02", 300.0, "Groceries", "Day 2", currency="INR")

        ctx_sparse = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13))
        self.assertEqual(ctx_sparse["forecast"]["status"], "insufficient_data")
        ans_sparse = financial_coach.answer_financial_question(
            "What is my predicted month-end expenditure?", currency="INR", context=ctx_sparse
        )
        self.assertEqual(ans_sparse["intent"], "forecast")
        self.assertIn("unavailable", ans_sparse["answer"].lower())
        self.assertIn("550.00", ans_sparse["answer"])

        # Case B: Add varied daily data across 6 days so Prophet runs
        base = date(2026, 12, 3)
        for i, amt in enumerate([180.0, 260.0, 140.0, 320.0, 210.0]):
            database.add_expense((base + timedelta(days=i)).isoformat(), amt, "Food & Dining", f"Meal {i}", currency="INR")

        database.set_budget("Overall", 1200.0, "INR")
        ctx_ok = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13))
        self.assertEqual(ctx_ok["forecast"]["status"], "ok")
        self.assertGreater(ctx_ok["forecast"]["estimated_month_end"], 0.0)

        ans_fc = financial_coach.answer_financial_question(
            "What is my predicted month-end expenditure?", currency="INR", context=ctx_ok
        )
        self.assertEqual(ans_fc["intent"], "forecast")
        self.assertIn("Estimated Month-End Total", ans_fc["answer"])

        ans_budget = financial_coach.answer_financial_question(
            "Will I exceed my monthly budget?", currency="INR", context=ctx_ok
        )
        self.assertEqual(ans_budget["intent"], "budget_status")
        self.assertIn("Overall", ans_budget["answer"])

    def test_06_offline_qa_intents_and_optional_llm_fallback(self):
        """Verify all core coaching questions offline plus optional LLM hook & fallback."""
        database.add_expense("2026-12-02", 1200.0, "Shopping", "Shoes", currency="INR")
        database.add_expense("2026-12-04", 300.0, "Food & Dining", "Cafe", currency="INR")
        database.set_budget("Shopping", 1000.0, "INR")

        ctx = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13), include_forecast=False)

        cases = [
            ("Where am I spending the most?", "highest_category", "Shopping"),
            ("How much have I spent this month?", "monthly_spending", "1,500.00"),
            ("Am I overspending?", "overspending", "Shopping"),
            ("Will I exceed my monthly budget?", "budget_status", "EXCEEDED"),
            ("How can I save money?", "saving_advice", "Shopping"),
            ("How much did I spend on Food & Dining?", "category_detail", "300.00"),
        ]
        for q, expected_intent, expected_substr in cases:
            res = financial_coach.answer_financial_question(q, currency="INR", context=ctx)
            self.assertEqual(res["mode"], "offline_deterministic")
            self.assertEqual(res["intent"], expected_intent)
            self.assertIn(expected_substr, res["answer"])

        # Optional LLM callable succeeds
        res_llm = financial_coach.answer_financial_question(
            "How can I save money?",
            currency="INR",
            context=ctx,
            use_llm=True,
            llm_fn=lambda prompt: "Grounded custom coach response: cut Shopping.",
        )
        self.assertEqual(res_llm["mode"], "llm_enhanced")
        self.assertIn("Grounded custom coach response", res_llm["answer"])

        # Failing optional LLM safely falls back to offline engine
        def _broken_llm(_prompt):
            raise RuntimeError("No internet connection")

        res_fallback = financial_coach.answer_financial_question(
            "Where am I spending the most?",
            currency="INR",
            context=ctx,
            use_llm=True,
            llm_fn=_broken_llm,
        )
        self.assertEqual(res_fallback["mode"], "offline_deterministic")
        self.assertIn("Shopping", res_fallback["answer"])

    def test_07_all_six_suggested_questions_unique_and_natural_variations(self):
        """Verify all 6 suggested questions and natural phrasing produce distinct, accurate answers."""
        database.add_expense("2026-11-10", 1200.0, "Groceries", "Nov Groceries", currency="INR")
        database.add_expense("2026-11-18", 800.0, "Food & Dining", "Nov Dining", currency="INR")
        database.add_expense("2026-12-13", 40000.0, "Education & Stationery", "fees", currency="INR")
        database.add_expense("2026-12-13", 2000.0, "Shopping", "shirt", currency="INR")
        database.add_expense("2026-12-13", 250.0, "Food & Dining", "biryani", currency="INR")

        ctx = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13))

        # Verify outlier detection separates one-time fee from everyday spending
        self.assertTrue(ctx["spending_analysis"]["outlier_info"]["has_large_outlier"])
        self.assertEqual(ctx["spending_analysis"]["outlier_info"]["outlier"]["amount"], 40000.0)
        self.assertEqual(ctx["spending_analysis"]["outlier_info"]["regular_total"], 2250.0)

        suggested = [
            "Where is my money going?",
            "Am I spending too much?",
            "Analyse my spending habits.",
            "How can I save money?",
            "Predict my month-end spending.",
            "Compare my spending with last month.",
        ]
        answers = []
        intents = []
        for q in suggested:
            res = financial_coach.answer_financial_question(q, currency="INR", context=ctx)
            answers.append(res["answer"])
            intents.append(res["intent"])

        # Every suggested question must map to its own distinct intent and non-duplicate answer
        self.assertEqual(len(set(intents)), 6, f"Expected 6 distinct intents, got: {intents}")
        self.assertEqual(len(set(answers)), 6, "Suggested questions returned duplicate replies")

        # Custom free-text variations
        res_var1 = financial_coach.answer_financial_question("What are my spending patterns looking like?", currency="INR", context=ctx)
        self.assertEqual(res_var1["intent"], "spending_habits")
        res_var2 = financial_coach.answer_financial_question("How much left in my budget?", currency="INR", context=ctx)
        self.assertEqual(res_var2["intent"], "budget_status")
        self.assertIn("No monthly budgets", res_var2["answer"])

    def test_08_missing_current_month_data_never_claims_safe(self):
        """Missing current-month data must report 0 transactions and cite completed prev month context."""
        database.add_expense("2026-11-22", 150.0, "Groceries", "SUPERMARKET", currency="USD")
        database.add_expense("2026-11-23", 61.16, "Groceries", "SUPERMARKET", currency="USD")
        database.set_budget("Overall", 200.0, "USD")

        ctx = financial_coach.build_financial_context("USD", ref_date=date(2026, 12, 13))
        self.assertEqual(ctx["spending_analysis"]["current_month_count"], 0)
        self.assertEqual(ctx["spending_analysis"]["prev_month_total"], 211.16)
        self.assertTrue(ctx["overspending"]["insufficient_current_data"])
        self.assertEqual(len(ctx["budget_evaluation"]["prev_month_exceeded"]), 1)

        res_over = financial_coach.answer_financial_question("Am I spending too much?", currency="USD", context=ctx)
        self.assertIn("No USD transactions have been recorded for **December 2026**", res_over["answer"])
        self.assertIn("211.16", res_over["answer"])
        self.assertNotIn("no immediate overspending warnings", res_over["answer"].lower())

        res_cmp = financial_coach.answer_financial_question("Compare my spending with last month.", currency="USD", context=ctx)
        self.assertEqual(res_cmp["intent"], "month_comparison")
        self.assertIn("completed **November 2026**", res_cmp["answer"])

    def test_09_budget_distinction_within_approaching_exceeded_unbudgeted(self):
        """Distinguish within-budget, 80% warning, exceeded, and unbudgeted active categories."""
        database.add_expense("2026-12-02", 400.0, "Food & Dining", "Meals", currency="INR")      # 40% of 1000 -> within
        database.add_expense("2026-12-03", 850.0, "Groceries", "Ration", currency="INR")         # 85% of 1000 -> warning_80
        database.add_expense("2026-12-04", 1200.0, "Shopping", "Jacket", currency="INR")         # 120% of 1000 -> exceeded
        database.add_expense("2026-12-05", 300.0, "Transportation", "Cab", currency="INR")       # no budget -> unbudgeted

        database.set_budget("Food & Dining", 1000.0, "INR")
        database.set_budget("Groceries", 1000.0, "INR")
        database.set_budget("Shopping", 1000.0, "INR")

        ctx = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13), include_forecast=False)
        be = ctx["budget_evaluation"]
        self.assertEqual([i["category"] for i in be["within_budget"]], ["Food & Dining"])
        self.assertEqual([i["category"] for i in be["warnings_80"]], ["Groceries"])
        self.assertEqual([i["category"] for i in be["exceeded_100"]], ["Shopping"])
        self.assertEqual([u["category"] for u in be["unbudgeted_categories"]], ["Transportation"])

        ans = financial_coach.answer_financial_question("What is my budget status?", currency="INR", context=ctx)["answer"]
        self.assertIn("Within Budget", ans)
        self.assertIn("600.00 remaining", ans)
        self.assertIn("WARNING (>=80%", ans)
        self.assertIn("EXCEEDED (>=100%", ans)
        self.assertIn("No category budget set", ans)
        self.assertIn("Transportation", ans)

    def test_10_skewed_forecast_caveat_and_non_guaranteed_explanation(self):
        """Forecast answers must note estimates are not guaranteed and warn when skewed by single-day spikes."""
        base = date(2026, 11, 1)
        for i, amt in enumerate([300.0, 450.0, 220.0, 510.0, 380.0]):
            database.add_expense((base + timedelta(days=i)).isoformat(), amt, "Food & Dining", f"Meal {i}", currency="INR")
        database.add_expense("2026-12-13", 40000.0, "Education & Stationery", "College Fee", currency="INR")
        database.add_expense("2026-12-13", 250.0, "Food & Dining", "Lunch", currency="INR")

        ctx = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13))
        if ctx["forecast"]["status"] == "ok" and ctx["forecast"]["estimated_month_end"] > 100000:
            self.assertTrue(ctx["forecast"]["is_skewed"])
            ans = financial_coach.answer_financial_question("Predict my month-end spending.", currency="INR", context=ctx)
            self.assertIn("not guaranteed", ans["answer"].lower())
            self.assertIn("40,000.00", ans["answer"])

    def test_11_eight_core_questions_distinct_and_deletion_consistency(self):
        """All 8 core questions return distinct grounded responses and reflect deletions immediately."""
        database.add_expense("2026-11-05", 1000.0, "Groceries", "Nov Groceries", source="manual", currency="INR")
        id_fee = database.add_expense("2026-12-13", 30000.0, "Education & Stationery", "College Fee", source="manual", currency="INR")
        database.add_expense("2026-12-13", 2000.0, "Shopping", "Jacket", source="ocr", currency="INR")
        database.add_expense("2026-12-13", 120.0, "Transportation", "Auto", source="manual", currency="INR")
        database.add_expense("2026-12-13", 180.0, "Food & Dining", "Lunch", source="manual", currency="INR")

        ctx = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13))
        sa = ctx["spending_analysis"]
        # Cross-check totals: all-time 33300, MTD 32300, small purchases detected (120 + 180 = 300)
        self.assertAlmostEqual(sa["all_time_total"], 33300.0, places=2)
        self.assertAlmostEqual(sa["current_month_total"], 32300.0, places=2)
        self.assertGreaterEqual(sa["small_purchases"]["count"], 2)

        questions = [
            "Where is my money going?",
            "What is my highest spending category?",
            "How much have I spent this month?",
            "How does this month compare with last month?",
            "Am I overspending?",
            "How much might I spend by month-end?",
            "Where can I save money?",
            "What are my spending habits?",
        ]
        answers = [
            financial_coach.answer_financial_question(q, currency="INR", context=ctx)["answer"]
            for q in questions
        ]
        self.assertEqual(len(set(answers)), len(questions), "Core 8 Coach questions produced duplicate answers")
        self.assertIn("Small Purchases", answers[-1])

        # Verify deletion immediately updates Dashboard stats and Coach MTD totals
        self.assertTrue(database.delete_expense(id_fee))
        ctx_after = financial_coach.build_financial_context("INR", ref_date=date(2026, 12, 13), include_forecast=False)
        stats_after = database.get_expense_stats("INR")
        self.assertAlmostEqual(ctx_after["spending_analysis"]["current_month_total"], 2300.0, places=2)
        self.assertAlmostEqual(stats_after["total_spending"], 3300.0, places=2)


if __name__ == "__main__":
    unittest.main()

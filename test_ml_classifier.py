"""
test_ml_classifier.py - Held-out evaluation and regression tests for FinSmart AI ML classifier.
Tests dataset balance, zero train/test overlap, cache validation, edge cases,
difficult descriptions, and computes held-out accuracy, precision, recall, and confusion matrix.
"""

import os
import tempfile
import unittest
from collections import Counter

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import ml_classifier
from ml_classifier import (
    ExpenseClassifier,
    LOW_CONFIDENCE_THRESHOLD,
    is_low_confidence,
    predict_category,
    preprocess_text,
)
from sample_data import EXPENSE_CATEGORIES, TRAINING_CORPUS


# 64 realistic held-out descriptions (8 per category), never used during training.
HELD_OUT_TEST_SET = [
    # Food & Dining (8)
    ("restaurant bill", "Food & Dining"),
    ("hyderabadi chicken biryani dinner", "Food & Dining"),
    ("filter coffee and masala dosa breakfast", "Food & Dining"),
    ("team lunch at city cafe", "Food & Dining"),
    ("evening samosa and tea snacks", "Food & Dining"),
    ("pizza order from delivery app", "Food & Dining"),
    ("bakery pastry and cappuccino", "Food & Dining"),
    ("family dinner buffet at hotel", "Food & Dining"),
    # Groceries (8)
    ("grocery shopping", "Groceries"),
    ("fresh spinach tomatoes and onions", "Groceries"),
    ("supermarket monthly pantry staples", "Groceries"),
    ("organic brown rice and lentils", "Groceries"),
    ("daily milk curd and bread", "Groceries"),
    ("fresh seasonal mangoes and apples", "Groceries"),
    ("cooking oil wheat flour and spices", "Groceries"),
    ("farmers market greens and carrots", "Groceries"),
    # Transportation (8)
    ("petrol pump", "Transportation"),
    ("ola cab commute to tech park", "Transportation"),
    ("city bus daily commute ticket", "Transportation"),
    ("auto rickshaw fare to office", "Transportation"),
    ("diesel tank refill at highway station", "Transportation"),
    ("metro travel card top up", "Transportation"),
    ("train ticket booking for hometown", "Transportation"),
    ("airport taxi shuttle fare", "Transportation"),
    # Utilities & Bills (8)
    ("electricity payment", "Utilities & Bills"),
    ("monthly apartment water bill", "Utilities & Bills"),
    ("prepaid mobile data recharge", "Utilities & Bills"),
    ("home wifi broadband plan renewal", "Utilities & Bills"),
    ("piped cooking gas cylinder payment", "Utilities & Bills"),
    ("postpaid phone bill settlement", "Utilities & Bills"),
    ("house electricity meter charges", "Utilities & Bills"),
    ("fiber internet quarterly billing", "Utilities & Bills"),
    # Shopping (8)
    ("watch", "Shopping"),
    ("smartwatch", "Shopping"),
    ("leather strap wristwatch purchase", "Shopping"),
    ("running shoes and cotton socks", "Shopping"),
    ("formal shirt and denim trousers", "Shopping"),
    ("wireless headphones electronics store", "Shopping"),
    ("shopping mall apparel bags", "Shopping"),
    ("sunglasses and wallet accessories", "Shopping"),
    # Healthcare & Medical (8)
    ("medical store", "Healthcare & Medical"),
    ("prescription fever tablets and syrup", "Healthcare & Medical"),
    ("general physician doctor consultation", "Healthcare & Medical"),
    ("hospital outpatient checkup fee", "Healthcare & Medical"),
    ("blood sugar lab test diagnostics", "Healthcare & Medical"),
    ("dental clinic scaling treatment", "Healthcare & Medical"),
    ("pharmacy vitamin capsules purchase", "Healthcare & Medical"),
    ("eye clinic optometrist examination", "Healthcare & Medical"),
    # Entertainment (8)
    ("multiplex cinema movie tickets", "Entertainment"),
    ("monthly video streaming subscription", "Entertainment"),
    ("video game digital store purchase", "Entertainment"),
    ("weekend live music concert pass", "Entertainment"),
    ("bowling alley game night", "Entertainment"),
    ("music streaming family membership", "Entertainment"),
    ("amusement park entry wristband", "Entertainment"),
    ("imax film screening popcorn pass", "Entertainment"),
    # Education & Stationery (8)
    ("college fee", "Education & Stationery"),
    ("semester university tuition installment", "Education & Stationery"),
    ("engineering reference textbooks", "Education & Stationery"),
    ("ruled notebooks and ballpoint pens", "Education & Stationery"),
    ("office stationery markers and folders", "Education & Stationery"),
    ("online coding certification course", "Education & Stationery"),
    ("exam registration portal fee", "Education & Stationery"),
    ("geometry box and drawing sheets", "Education & Stationery"),
]


class TestMLClassifierEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ensure fresh trained classifier matching current sample_data.TRAINING_CORPUS
        cls.clf = ExpenseClassifier()
        cls.clf.train()

    def test_training_corpus_balanced_and_unique(self):
        counts = Counter(label for _, label in TRAINING_CORPUS)
        self.assertEqual(set(counts.keys()), set(EXPENSE_CATEGORIES))
        expected_per_cat = len(TRAINING_CORPUS) // len(EXPENSE_CATEGORIES)
        self.assertGreaterEqual(expected_per_cat, 20)
        for cat in EXPENSE_CATEGORIES:
            self.assertEqual(counts[cat], expected_per_cat, f"Imbalance for {cat}")

        raw_texts = [text.strip().lower() for text, _ in TRAINING_CORPUS]
        self.assertEqual(len(raw_texts), len(set(raw_texts)), "Duplicate training descriptions found")

    def test_zero_overlap_with_held_out_dataset(self):
        self.assertGreaterEqual(len(HELD_OUT_TEST_SET), 50)
        train_raw = {text.strip().lower() for text, _ in TRAINING_CORPUS}
        train_norm = {preprocess_text(text) for text, _ in TRAINING_CORPUS}
        for test_text, _ in HELD_OUT_TEST_SET:
            self.assertNotIn(test_text.strip().lower(), train_raw, f"Raw overlap: {test_text}")
            self.assertNotIn(preprocess_text(test_text), train_norm, f"Normalized overlap: {test_text}")

    def test_difficult_required_examples(self):
        required_cases = {
            "watch": "Shopping",
            "smartwatch": "Shopping",
            "grocery shopping": "Groceries",
            "petrol pump": "Transportation",
            "electricity payment": "Utilities & Bills",
            "restaurant bill": "Food & Dining",
            "college fee": "Education & Stationery",
            "medical store": "Healthcare & Medical",
        }
        for desc, expected in required_cases.items():
            pred, conf, _ = predict_category(desc)
            self.assertEqual(pred, expected, f"Expected '{desc}' -> {expected}, got {pred} ({conf:.3f})")

    def test_empty_symbol_and_unknown_inputs(self):
        for empty_val in ("", "   ", "### $$$ 100% !!!", "123456"):
            pred, conf, probs = predict_category(empty_val)
            self.assertIn(pred, EXPENSE_CATEGORIES)
            self.assertEqual(conf, 0.0)
            self.assertEqual(probs, {})
            self.assertTrue(is_low_confidence(conf, empty_val))

        pred_unk, conf_unk, probs_unk = predict_category("xyzqwk plmokn")
        self.assertIn(pred_unk, EXPENSE_CATEGORIES)
        self.assertGreater(conf_unk, 0.0)
        self.assertEqual(len(probs_unk), len(EXPENSE_CATEGORIES))
        self.assertTrue(is_low_confidence(conf_unk, "xyzqwk plmokn"))

    def test_cache_invalidation_on_stale_hash(self):
        original_path = ml_classifier.MODEL_PATH
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_cache = os.path.join(tmpdir, "model_cache.joblib")
            try:
                ml_classifier.MODEL_PATH = temp_cache
                clf1 = ExpenseClassifier()
                self.assertTrue(os.path.exists(temp_cache))

                # Corrupt cache hash to simulate stale model_cache.joblib
                cached = joblib.load(temp_cache)
                cached["corpus_hash"] = "stale_hash_value"
                joblib.dump(cached, temp_cache)

                clf2 = ExpenseClassifier()
                reloaded = joblib.load(temp_cache)
                self.assertNotEqual(reloaded["corpus_hash"], "stale_hash_value")
                self.assertEqual(reloaded["corpus_hash"], clf2.corpus_hash)
            finally:
                ml_classifier.MODEL_PATH = original_path

    def test_held_out_evaluation_metrics(self):
        y_true = [label for _, label in HELD_OUT_TEST_SET]
        y_pred = []
        misclassified = []

        for desc, true_label in HELD_OUT_TEST_SET:
            pred_label, conf, _ = predict_category(desc)
            y_pred.append(pred_label)
            if pred_label != true_label:
                misclassified.append((desc, true_label, pred_label, conf))

        acc = accuracy_score(y_true, y_pred)
        report = classification_report(
            y_true, y_pred, labels=EXPENSE_CATEGORIES, zero_division=0, output_dict=True
        )
        cm = confusion_matrix(y_true, y_pred, labels=EXPENSE_CATEGORIES)

        print("\n=== HELD-OUT TEST EVALUATION (N={}) ===".format(len(HELD_OUT_TEST_SET)))
        print(f"Overall Accuracy: {acc:.4f} ({sum(t == p for t, p in zip(y_true, y_pred))}/{len(y_true)})")
        print(f"Low-Confidence Threshold: {LOW_CONFIDENCE_THRESHOLD:.2f}")
        print("\nPer-Category Metrics:")
        for cat in EXPENSE_CATEGORIES:
            m = report[cat]
            print(
                f"  {cat:<24} Precision={m['precision']:.2f}  Recall={m['recall']:.2f}  "
                f"F1={m['f1-score']:.2f}  Support={int(m['support'])}"
            )
        print("\nConfusion Matrix (rows=actual, cols=predicted):")
        print("Order:", EXPENSE_CATEGORIES)
        for idx, row in enumerate(cm):
            print(f"  {EXPENSE_CATEGORIES[idx]:<24} {row.tolist()}")
        print("\nMisclassified Examples:")
        if not misclassified:
            print("  None")
        else:
            for desc, actual, pred, conf in misclassified:
                print(f"  '{desc}' -> predicted '{pred}' (conf={conf:.3f}), actual '{actual}'")

        self.assertGreaterEqual(acc, 0.85, f"Held-out accuracy too low: {acc:.4f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

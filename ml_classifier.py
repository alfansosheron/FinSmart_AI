"""
ml_classifier.py - Naive Bayes Expense Classifier for FinSmart AI
Uses Scikit-Learn's CountVectorizer and MultinomialNB for text classification.
Ideal for VTU CSE Mini Project - clean, transparent, and easy to explain.
"""

import hashlib
import json
import os
import re
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sample_data import TRAINING_CORPUS, EXPENSE_CATEGORIES

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache.joblib")
PIPELINE_VERSION = "2.1"
LOW_CONFIDENCE_THRESHOLD = 0.30

_SKIP_SINGULAR_SUFFIXES = ("ss", "us", "is", "ics", "as")


def preprocess_text(text: str) -> str:
    """Normalise expense descriptions while preserving domain keywords."""
    if not text:
        return ""
    cleaned = str(text).lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\b\d+\b", " ", cleaned)
    tokens = []
    for tok in cleaned.split():
        if len(tok) > 3 and not tok.endswith(_SKIP_SINGULAR_SUFFIXES):
            if tok.endswith("ies") and len(tok) > 4:
                tok = tok[:-3] + "y"
            elif tok.endswith(("ches", "shes", "xes", "zes", "oes")) and len(tok) > 4:
                tok = tok[:-2]
            elif tok.endswith("s") and len(tok) > 3:
                tok = tok[:-1]
        tokens.append(tok)
    return " ".join(tokens)


def _compute_corpus_hash(corpus) -> str:
    """Return a stable SHA-256 digest of the training corpus for cache validation."""
    payload = json.dumps(corpus, sort_keys=False, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def is_low_confidence(confidence: float, text: str = "") -> bool:
    """Return True when the prediction is too uncertain and needs manual review."""
    cleaned = preprocess_text(text) if text else ""
    if not cleaned or not re.search(r"[a-z]", cleaned):
        return True
    return float(confidence) < LOW_CONFIDENCE_THRESHOLD


_NORM_STOP_WORDS = sorted({w for sw in ENGLISH_STOP_WORDS for w in preprocess_text(sw).split() if w})


class ExpenseClassifier:
    """
    Multinomial Naive Bayes text classifier for expense descriptions.
    Uses word + character n-gram TF-IDF vectorization to convert text descriptions into feature vectors.
    """

    def __init__(self):
        self.pipeline = None
        self.categories = EXPENSE_CATEGORIES
        self.accuracy = None
        self.report = None
        self.corpus_hash = None
        self._load_or_train()

    def _build_pipeline(self):
        """Construct Scikit-Learn TF-IDF FeatureUnion + MultinomialNB pipeline."""
        features = FeatureUnion(
            transformer_list=[
                (
                    "word",
                    TfidfVectorizer(
                        preprocessor=preprocess_text,
                        stop_words=_NORM_STOP_WORDS,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        preprocessor=preprocess_text,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=2,
                    ),
                ),
            ],
            transformer_weights={"word": 1.0, "char": 0.45},
        )
        return Pipeline([
            ("features", features),
            ("nb", MultinomialNB(alpha=0.5)),
        ])

    def train(self, corpus=None):
        """Train the classifier on the corpus and evaluate accuracy."""
        if corpus is None:
            corpus = TRAINING_CORPUS

        texts = [item[0] for item in corpus]
        labels = [item[1] for item in corpus]

        # Train/Test split for evaluation demonstration
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.20, random_state=42, stratify=labels
        )

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X_train, y_train)

        # Evaluate on test split
        y_pred = self.pipeline.predict(X_test)
        self.accuracy = float(accuracy_score(y_test, y_pred))
        self.report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

        # Re-train on full corpus so production predictions have maximum coverage
        self.pipeline.fit(texts, labels)

        self.corpus_hash = _compute_corpus_hash(corpus)

        # Save trained pipeline to disk with corpus hash & pipeline version
        joblib.dump({
            "pipeline": self.pipeline,
            "accuracy": self.accuracy,
            "report": self.report,
            "corpus_hash": self.corpus_hash,
            "pipeline_version": PIPELINE_VERSION,
        }, MODEL_PATH)

        return self.accuracy

    def _load_or_train(self):
        """Load cached model if current, otherwise retrain from corpus."""
        expected_hash = _compute_corpus_hash(TRAINING_CORPUS)
        if os.path.exists(MODEL_PATH):
            try:
                cached = joblib.load(MODEL_PATH)
                if (
                    cached.get("pipeline_version") == PIPELINE_VERSION
                    and cached.get("corpus_hash") == expected_hash
                    and cached.get("pipeline") is not None
                ):
                    self.pipeline = cached.get("pipeline")
                    self.accuracy = cached.get("accuracy", 0.0)
                    self.report = cached.get("report", {})
                    self.corpus_hash = cached.get("corpus_hash")
                    return
            except Exception:
                pass
        self.train()

    def predict(self, text: str):
        """
        Predict expense category for given text description.
        Returns:
            predicted_category (str)
            confidence (float between 0.0 and 1.0)
            all_probabilities (dict of category -> probability)
        """
        if not text or not text.strip():
            return "Food & Dining", 0.0, {}

        cleaned = preprocess_text(text)
        if not cleaned or not re.search(r"[a-z]", cleaned):
            return "Food & Dining", 0.0, {}

        if self.pipeline is None:
            self._load_or_train()

        probs = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_

        prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, probs)}
        # Sort descending by probability
        sorted_probs = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))

        best_idx = int(probs.argmax())
        predicted_category = str(classes[best_idx])
        confidence = float(probs[best_idx])

        return predicted_category, confidence, sorted_probs

    def get_metrics(self):
        """Return model performance metrics for display."""
        if self.accuracy is None:
            self.train()
        return {
            "accuracy": self.accuracy,
            "report": self.report,
            "total_samples": len(TRAINING_CORPUS),
            "classes_count": len(self.pipeline.classes_) if self.pipeline else len(EXPENSE_CATEGORIES)
        }


# Singleton instance for easy import
classifier = ExpenseClassifier()


def predict_category(text: str):
    """Convenience helper to predict category and confidence."""
    return classifier.predict(text)

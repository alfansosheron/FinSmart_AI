"""
ml_classifier.py - Naive Bayes Expense Classifier for FinSmart AI
Uses Scikit-Learn's CountVectorizer and MultinomialNB for text classification.
Ideal for VTU CSE Mini Project - clean, transparent, and easy to explain.
"""

import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sample_data import TRAINING_CORPUS, EXPENSE_CATEGORIES

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache.joblib")


class ExpenseClassifier:
    """
    Multinomial Naive Bayes text classifier for expense descriptions.
    Uses TF-IDF Vectorization to convert text descriptions into feature vectors.
    """

    def __init__(self):
        self.pipeline = None
        self.categories = EXPENSE_CATEGORIES
        self.accuracy = None
        self.report = None
        self._load_or_train()

    def _build_pipeline(self):
        """Construct Scikit-Learn TF-IDF + MultinomialNB pipeline."""
        return Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),  # unigrams and bigrams
                min_df=1
            )),
            ("nb", MultinomialNB(alpha=0.5))  # Laplace smoothing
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

        # Save trained pipeline to disk
        joblib.dump({
            "pipeline": self.pipeline,
            "accuracy": self.accuracy,
            "report": self.report
        }, MODEL_PATH)

        return self.accuracy

    def _load_or_train(self):
        """Load cached model or train fresh if not yet saved."""
        if os.path.exists(MODEL_PATH):
            try:
                cached = joblib.load(MODEL_PATH)
                self.pipeline = cached.get("pipeline")
                self.accuracy = cached.get("accuracy", 0.0)
                self.report = cached.get("report", {})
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

        if self.pipeline is None:
            self._load_or_train()

        probs = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_

        prob_dict = {str(cls): float(prob) for cls, prob in zip(classes, probs)}
        # Sort descending by probability
        sorted_probs = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))

        predicted_category = str(self.pipeline.predict([text])[0])
        confidence = float(prob_dict.get(predicted_category, 0.0))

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

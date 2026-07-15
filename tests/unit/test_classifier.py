"""
tests/unit/test_classifier.py
==============================
Unit tests for the PIIClassifier class.

Tests cover:
  - Model pipeline construction
  - Training a single model
  - Training all models
  - Single text prediction
  - Batch prediction
  - Model save and load
  - Feature importance retrieval
  - Error handling for untrained models

Run with: pytest tests/unit/test_classifier.py -v

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import sys
import tempfile
from typing import List

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from machine_learning.classifiers.pii_classifier import (
    ALL_MODELS,
    MODEL_LOGISTIC,
    MODEL_RANDOM_FOREST,
    MODEL_SVM,
    PIIClassifier,
)
from machine_learning.preprocessing.text_preprocessor import TextPreprocessor
from tests.fixtures.test_data import SAMPLE_DATASET_ROWS


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def trained_classifier_data():
    """
    Module-scoped fixture that trains a classifier once and reuses it
    across all tests in this module. Uses a temporary directory for models.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Build dataset
        rows = []
        for i in range(10):
            for row in SAMPLE_DATASET_ROWS:
                new_row = row.copy()
                new_row["text"] = f"{row['text']} [sample {i}]"
                rows.append(new_row)
        df = pd.DataFrame(rows)

        # Preprocess
        preprocessor = TextPreprocessor(test_size=0.2, random_state=42)
        X_train, X_test, y_train, y_test, y_enc_train, y_enc_test = (
            preprocessor.fit_transform(df)
        )
        label_classes = preprocessor.get_label_classes()

        # Build and train classifier
        classifier = PIIClassifier(
            max_features=500,  # Small for speed in tests
            random_state=42,
            models_dir=tmpdir,
        )
        classifier.train_all(X_train, y_enc_train, label_classes)

        yield {
            "classifier": classifier,
            "preprocessor": preprocessor,
            "X_train": X_train,
            "X_test": X_test,
            "y_enc_train": y_enc_train,
            "y_enc_test": y_enc_test,
            "label_classes": label_classes,
            "tmpdir": tmpdir,
        }


# ── Model Construction Tests ──────────────────────────────────────────────────

class TestModelConstruction:

    def test_valid_model_names(self) -> None:
        """ALL_MODELS should list exactly seven model names."""
        assert len(ALL_MODELS) == 7
        assert MODEL_LOGISTIC in ALL_MODELS
        assert MODEL_RANDOM_FOREST in ALL_MODELS
        assert MODEL_SVM in ALL_MODELS
        assert "gradient_boosting" in ALL_MODELS
        assert "xgboost" in ALL_MODELS
        assert "lightgbm" in ALL_MODELS
        assert "mlp" in ALL_MODELS

    def test_classifier_initializes(self) -> None:
        """PIIClassifier should initialize without error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            clf = PIIClassifier(max_features=100, models_dir=tmpdir)
            assert clf is not None
            assert clf.get_available_models() == []

    def test_invalid_model_name_raises(self) -> None:
        """Building a pipeline with an unknown model name should raise ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            clf = PIIClassifier(models_dir=tmpdir)
            with pytest.raises(ValueError, match="Unknown model"):
                clf._build_pipeline("nonexistent_model")


# ── Training Tests ────────────────────────────────────────────────────────────

class TestTraining:

    def test_all_models_trained(self, trained_classifier_data) -> None:
        """After train_all(), all three models should be available."""
        clf = trained_classifier_data["classifier"]
        assert all(clf.is_model_available(m) for m in ALL_MODELS)

    def test_available_models_list(self, trained_classifier_data) -> None:
        """get_available_models() should return all three model names."""
        clf = trained_classifier_data["classifier"]
        available = clf.get_available_models()
        assert set(available) == set(ALL_MODELS)

    def test_label_classes_set(self, trained_classifier_data) -> None:
        """Label classes should be set after training."""
        clf = trained_classifier_data["classifier"]
        classes = clf.get_label_classes()
        assert len(classes) > 0
        assert all(isinstance(c, str) for c in classes)


# ── Prediction Tests ──────────────────────────────────────────────────────────

class TestPrediction:

    def test_predict_returns_dict(self, trained_classifier_data) -> None:
        """predict() should return a dict with 'label', 'confidence', 'all_probabilities'."""
        clf = trained_classifier_data["classifier"]
        preprocessor = trained_classifier_data["preprocessor"]
        text = preprocessor.process_text("Send email to john@example.com right away.")
        result = clf.predict(text)

        assert isinstance(result, dict)
        assert "label" in result
        assert "confidence" in result
        assert "all_probabilities" in result
        assert "model_used" in result

    def test_confidence_in_range(self, trained_classifier_data) -> None:
        """Confidence score should be in [0, 1]."""
        clf = trained_classifier_data["classifier"]
        preprocessor = trained_classifier_data["preprocessor"]
        text = preprocessor.process_text("Aadhaar number 2345 6789 0123 verified.")
        result = clf.predict(text)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_predicted_label_is_known(self, trained_classifier_data) -> None:
        """The predicted label should be in the known label classes."""
        clf = trained_classifier_data["classifier"]
        preprocessor = trained_classifier_data["preprocessor"]
        text = preprocessor.process_text("PAN card ABCDE1234F submitted.")
        result = clf.predict(text)
        assert result["label"] in clf.get_label_classes()

    def test_all_probabilities_sum_to_one(self, trained_classifier_data) -> None:
        """All class probabilities should approximately sum to 1.0."""
        clf = trained_classifier_data["classifier"]
        preprocessor = trained_classifier_data["preprocessor"]
        text = preprocessor.process_text("Please call +91-9876543210 for help.")
        result = clf.predict(text)
        total = sum(result["all_probabilities"].values())
        assert abs(total - 1.0) < 0.01

    def test_batch_predict_length(self, trained_classifier_data) -> None:
        """predict_batch() should return one result per input text."""
        clf = trained_classifier_data["classifier"]
        preprocessor = trained_classifier_data["preprocessor"]
        texts = [
            preprocessor.process_text("Email john@example.com for info."),
            preprocessor.process_text("Call +91-9876543210 for support."),
            preprocessor.process_text("The quarterly report shows 15% growth."),
        ]
        results = clf.predict_batch(texts)
        assert len(results) == len(texts)

    def test_predict_untrained_raises(self) -> None:
        """predict() on an unfitted classifier should raise RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            clf = PIIClassifier(models_dir=tmpdir)
            with pytest.raises(RuntimeError, match="No models available"):
                clf.predict("some text")


# ── Model Persistence Tests ───────────────────────────────────────────────────

class TestPersistence:

    def test_save_model_creates_file(self, trained_classifier_data) -> None:
        """save_model() should create a .pkl file on disk."""
        clf = trained_classifier_data["classifier"]
        tmpdir = trained_classifier_data["tmpdir"]
        path = clf.save_model(MODEL_LOGISTIC)
        assert os.path.exists(path)
        assert path.endswith(".pkl")

    def test_load_model_predicts(self, trained_classifier_data) -> None:
        """A loaded model should produce valid predictions."""
        clf = trained_classifier_data["classifier"]
        tmpdir = trained_classifier_data["tmpdir"]
        preprocessor = trained_classifier_data["preprocessor"]

        # Save then load in a fresh classifier
        save_path = clf.save_model(MODEL_RANDOM_FOREST)
        new_clf = PIIClassifier(models_dir=tmpdir)
        loaded_name = new_clf.load_model(save_path)

        assert loaded_name == MODEL_RANDOM_FOREST
        text = preprocessor.process_text("The quarterly report shows growth.")
        result = new_clf.predict(text, model_name=MODEL_RANDOM_FOREST)
        assert "label" in result


# ── Feature Importance Tests ──────────────────────────────────────────────────

class TestFeatureImportance:

    def test_rf_feature_importance_returns_list(self, trained_classifier_data) -> None:
        """get_feature_importance() for RF should return a non-empty list."""
        clf = trained_classifier_data["classifier"]
        features = clf.get_feature_importance(MODEL_RANDOM_FOREST, top_n=10)
        assert isinstance(features, list)
        assert len(features) <= 10
        assert all(isinstance(f, tuple) and len(f) == 2 for f in features)

    def test_lr_feature_importance_raises(self, trained_classifier_data) -> None:
        """Logistic Regression does not support feature_importances_ attribute."""
        clf = trained_classifier_data["classifier"]
        with pytest.raises(ValueError):
            clf.get_feature_importance(MODEL_LOGISTIC, top_n=5)

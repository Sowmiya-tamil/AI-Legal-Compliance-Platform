"""
tests/unit/test_preprocessor.py
=================================
Unit tests for the TextPreprocessor class.

Tests cover:
  - Text cleaning (HTML, URLs, special chars)
  - Tokenization and stopword removal
  - Label encoding / decoding
  - Train-test split dimensions and stratification
  - Missing value handling
  - Duplicate removal

Run with: pytest tests/unit/test_preprocessor.py -v

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import sys

import pandas as pd
import pytest

# Ensure project root on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from machine_learning.preprocessing.text_preprocessor import TextPreprocessor
from tests.fixtures.test_data import SAMPLE_DATASET_ROWS, ALL_LABELS


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def preprocessor() -> TextPreprocessor:
    """Return a fresh TextPreprocessor instance."""
    return TextPreprocessor(
        remove_stopwords=True,
        preserve_pii_chars=True,
        test_size=0.2,
        random_state=42,
    )


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Return a small but valid sample DataFrame for testing."""
    # Repeat rows to ensure enough data for stratified split, making each text unique
    rows = []
    for i in range(5):
        for row in SAMPLE_DATASET_ROWS:
            new_row = row.copy()
            new_row["text"] = f"{row['text']} [sample {i}]"
            rows.append(new_row)
    return pd.DataFrame(rows)


# ── Text Cleaning Tests ───────────────────────────────────────────────────────

class TestTextCleaning:

    def test_clean_html_tags(self, preprocessor: TextPreprocessor) -> None:
        """HTML tags should be removed from text."""
        text = "<p>Hello <b>World</b></p>"
        result = preprocessor.process_text(text)
        assert "<" not in result
        assert ">" not in result

    def test_clean_urls(self, preprocessor: TextPreprocessor) -> None:
        """URLs should be replaced with 'URL' token."""
        text = "Visit https://www.example.com for more info."
        result = preprocessor.process_text(text)
        assert "https" not in result

    def test_lowercase_conversion(self, preprocessor: TextPreprocessor) -> None:
        """All text should be converted to lowercase."""
        text = "John Smith EMAIL@Example.COM"
        result = preprocessor.process_text(text)
        assert result == result.lower()

    def test_empty_string(self, preprocessor: TextPreprocessor) -> None:
        """Empty string should return empty string."""
        result = preprocessor.process_text("")
        assert result == ""

    def test_preserves_email_chars(self, preprocessor: TextPreprocessor) -> None:
        """@ and . should be preserved for email recognition."""
        text = "Send to john.doe@gmail.com immediately."
        result = preprocessor.process_text(text)
        assert "@" in result

    def test_removes_stopwords(self, preprocessor: TextPreprocessor) -> None:
        """Common stopwords should be removed."""
        text = "the quick brown fox and the dog"
        result = preprocessor.process_text(text)
        tokens = result.split()
        stopwords = {"the", "and", "a", "an"}
        for sw in stopwords:
            assert sw not in tokens

    def test_non_string_input(self, preprocessor: TextPreprocessor) -> None:
        """Non-string input should return empty string without raising."""
        result = preprocessor.process_text(None)
        assert result == ""

    def test_numeric_text(self, preprocessor: TextPreprocessor) -> None:
        """Pure numeric text should be processed without error."""
        result = preprocessor.process_text("1234 5678 9012")
        assert isinstance(result, str)


# ── Dataset Preparation Tests ─────────────────────────────────────────────────

class TestDatasetPreparation:

    def test_prepare_valid_dataframe(
        self, preprocessor: TextPreprocessor, sample_df: pd.DataFrame
    ) -> None:
        """prepare_dataframe() should return a cleaned DataFrame with text/label columns."""
        result = preprocessor.prepare_dataframe(sample_df)
        assert "text" in result.columns
        assert "label" in result.columns
        assert len(result) > 0

    def test_missing_columns_raises(self, preprocessor: TextPreprocessor) -> None:
        """Missing required columns should raise ValueError."""
        bad_df = pd.DataFrame({"content": ["text"], "category": ["EMAIL"]})
        with pytest.raises(ValueError, match="missing required columns"):
            preprocessor.prepare_dataframe(bad_df)

    def test_drops_missing_values(self, preprocessor: TextPreprocessor) -> None:
        """Rows with null text or label should be dropped."""
        df = pd.DataFrame([
            {"text": None, "label": "EMAIL"},
            {"text": "Valid text about email john@example.com", "label": "EMAIL"},
            {"text": "Another valid PAN text ABCDE1234F", "label": None},
        ])
        result = preprocessor.prepare_dataframe(df)
        assert result["text"].isnull().sum() == 0
        assert result["label"].isnull().sum() == 0

    def test_drops_duplicates(self, preprocessor: TextPreprocessor) -> None:
        """Duplicate text rows should be removed."""
        text = "Please contact john@example.com for more information."
        df = pd.DataFrame([
            {"text": text, "label": "EMAIL"},
            {"text": text, "label": "EMAIL"},
            {"text": "Another phone sample call +91-9876543210.", "label": "PHONE"},
        ])
        result = preprocessor.prepare_dataframe(df)
        assert len(result) == result.drop_duplicates(subset=["text"]).shape[0]


# ── Train-Test Split Tests ────────────────────────────────────────────────────

class TestTrainTestSplit:

    def test_split_dimensions(
        self, preprocessor: TextPreprocessor, sample_df: pd.DataFrame
    ) -> None:
        """Split outputs should have correct dimensions."""
        X_train, X_test, y_train, y_test, y_enc_train, y_enc_test = (
            preprocessor.fit_transform(sample_df)
        )
        total = len(X_train) + len(X_test)
        assert total > 0
        assert len(X_train) > len(X_test)  # Train should be larger
        assert len(X_train) == len(y_enc_train)
        assert len(X_test) == len(y_enc_test)

    def test_label_encoding_consistency(
        self, preprocessor: TextPreprocessor, sample_df: pd.DataFrame
    ) -> None:
        """Encoded labels should decode back to original strings."""
        _, _, y_train, _, y_enc_train, _ = preprocessor.fit_transform(sample_df)
        decoded = preprocessor.decode_labels(y_enc_train)
        assert list(decoded) == list(y_train)

    def test_classes_are_known(
        self, preprocessor: TextPreprocessor, sample_df: pd.DataFrame
    ) -> None:
        """All dataset labels should be present in the fitted class list."""
        preprocessor.fit_transform(sample_df)
        classes = preprocessor.get_label_classes()
        assert len(classes) > 0
        for label in sample_df["label"].unique():
            assert label in classes

    def test_not_fitted_raises(self, preprocessor: TextPreprocessor) -> None:
        """Calling encode_labels before fit should raise RuntimeError."""
        with pytest.raises(RuntimeError, match="not been fitted"):
            preprocessor.encode_labels(["EMAIL"])


# ── Configuration Tests ───────────────────────────────────────────────────────

class TestConfiguration:

    def test_get_config_returns_dict(self, preprocessor: TextPreprocessor) -> None:
        """get_preprocessing_config() should return a dictionary."""
        config = preprocessor.get_preprocessing_config()
        assert isinstance(config, dict)
        assert "remove_stopwords" in config
        assert "test_size" in config

    def test_config_is_not_fitted_initially(self, preprocessor: TextPreprocessor) -> None:
        """Config should show is_fitted=False before fit_transform is called."""
        config = preprocessor.get_preprocessing_config()
        assert config["is_fitted"] is False

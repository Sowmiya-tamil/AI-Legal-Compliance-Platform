"""
machine_learning/preprocessing/text_preprocessor.py
=====================================================
Text preprocessing pipeline for PII detection.

Handles:
  - Text cleaning (HTML, special characters, URLs)
  - Case normalization
  - Punctuation removal (selective)
  - Tokenization
  - Stopword removal
  - Label encoding / decoding
  - Train-test split
  - Missing value and duplicate handling

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import re
import string
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Stopword List (inline — NLTK added in Day 5) ─────────────────────────────

_BASIC_STOPWORDS: set = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "it", "its", "be", "are", "was",
    "were", "has", "have", "had", "not", "this", "that", "as", "so",
    "do", "does", "did", "if", "then", "than", "when", "where", "which",
    "who", "will", "would", "can", "could", "should", "may", "might",
    "shall", "into", "up", "out", "about", "after", "before", "during",
    "also", "i", "we", "you", "he", "she", "they", "me", "us", "him",
    "her", "them", "my", "our", "your", "his", "their", "been", "being",
    "am", "own", "no", "nor", "yet", "any", "all", "both", "each",
    "few", "more", "most", "other", "some", "such", "only", "same",
    "too", "very", "s", "t", "just", "now", "d", "ll", "re", "ve", "m",
    "over", "under", "again", "further", "once",
}

# Regex patterns
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_HTML_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_SPECIAL_CHARS_KEEP = re.compile(r"[^a-zA-Z0-9@.\-_+\s]")


class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline for PII classification.

    Supports both training (fit_transform) and inference (transform) modes.
    The label encoder is fitted on training data and reused at inference time.

    Example:
        >>> preprocessor = TextPreprocessor()
        >>> X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)
    """

    def __init__(
        self,
        remove_stopwords: bool = True,
        preserve_pii_chars: bool = True,
        min_text_length: int = 3,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> None:
        """
        Initialize the preprocessor.

        Args:
            remove_stopwords:   Remove common English stopwords from text.
            preserve_pii_chars: Keep '@', '.', '-' characters (important for PII patterns).
            min_text_length:    Minimum token count after cleaning; shorter texts are dropped.
            test_size:          Fraction of data reserved for testing.
            random_state:       Random seed for reproducibility.
        """
        self.remove_stopwords = remove_stopwords
        self.preserve_pii_chars = preserve_pii_chars
        self.min_text_length = min_text_length
        self.test_size = test_size
        self.random_state = random_state

        self._label_encoder: LabelEncoder = LabelEncoder()
        self._is_fitted: bool = False
        self._label_classes_: Optional[np.ndarray] = None

    # ── Text Cleaning ─────────────────────────────────────────────────────────

    def _clean_text(self, text: str) -> str:
        """
        Apply full cleaning pipeline to a single text string.

        Steps:
            1. Strip leading/trailing whitespace
            2. Remove HTML tags
            3. Remove URLs
            4. Lowercase
            5. Remove special characters (optionally preserving PII chars)
            6. Collapse multiple whitespace

        Args:
            text: Raw input string.

        Returns:
            str: Cleaned text string.
        """
        if not isinstance(text, str):
            return ""

        text = text.strip()
        text = _HTML_PATTERN.sub(" ", text)
        text = _URL_PATTERN.sub(" URL ", text)
        text = text.lower()

        if self.preserve_pii_chars:
            # Keep alphanumeric + PII-relevant characters
            text = re.sub(r"[^a-zA-Z0-9@.\-_+\s:/]", " ", text)
        else:
            text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

        text = _WHITESPACE_PATTERN.sub(" ", text).strip()
        return text

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text by whitespace splitting.

        Args:
            text: Cleaned text string.

        Returns:
            List[str]: List of tokens.
        """
        return text.split()

    def _remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from a token list.

        Args:
            tokens: List of word tokens.

        Returns:
            List[str]: Tokens with stopwords removed.
        """
        return [t for t in tokens if t not in _BASIC_STOPWORDS and len(t) > 1]

    def process_text(self, text: str) -> str:
        """
        Apply full preprocessing to a single text string.

        Args:
            text: Raw input text.

        Returns:
            str: Fully preprocessed text string ready for vectorization.
        """
        cleaned = self._clean_text(text)
        tokens = self._tokenize(cleaned)
        if self.remove_stopwords:
            tokens = self._remove_stopwords(tokens)
        return " ".join(tokens)

    def process_texts(self, texts: pd.Series) -> pd.Series:
        """
        Apply preprocessing to a pandas Series of texts.

        Args:
            texts: Series of raw text strings.

        Returns:
            pd.Series: Preprocessed text series.
        """
        return texts.apply(self.process_text)

    # ── Dataset Preparation ───────────────────────────────────────────────────

    def prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and prepare the dataset DataFrame.

        Steps:
            1. Drop rows with missing text or label
            2. Drop duplicate texts
            3. Apply text preprocessing
            4. Filter out empty/short texts
            5. Report cleaning statistics

        Args:
            df: Raw dataset with 'text' and 'label' columns.

        Returns:
            pd.DataFrame: Cleaned DataFrame with 'text' and 'label' columns.

        Raises:
            ValueError: If required columns are missing.
        """
        required_cols = {"text", "label"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"Dataset missing required columns: {missing_cols}")

        original_len = len(df)
        df = df.copy()

        # Handle missing values
        missing_text = df["text"].isnull().sum()
        missing_label = df["label"].isnull().sum()
        if missing_text > 0 or missing_label > 0:
            logger.warning(
                "Dropping %d rows with missing text, %d rows with missing label.",
                missing_text, missing_label
            )
        df = df.dropna(subset=["text", "label"])

        # Drop duplicate text entries
        dup_count = df.duplicated(subset=["text"]).sum()
        if dup_count > 0:
            logger.warning("Dropping %d duplicate text entries.", dup_count)
        df = df.drop_duplicates(subset=["text"])

        # Preprocess text
        logger.info("Applying text preprocessing pipeline...")
        df["text"] = self.process_texts(df["text"])

        # Filter out very short texts
        word_counts = df["text"].str.split().str.len()
        short_mask = word_counts < self.min_text_length
        if short_mask.sum() > 0:
            logger.warning(
                "Dropping %d texts shorter than %d tokens after preprocessing.",
                short_mask.sum(), self.min_text_length
            )
        df = df[~short_mask].reset_index(drop=True)

        final_len = len(df)
        logger.info(
            "Dataset prepared: %d -> %d rows (removed %d).",
            original_len, final_len, original_len - final_len
        )
        return df[["text", "label"]]

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, np.ndarray, np.ndarray]:
        """
        Full preparation pipeline: clean, encode labels, and split the dataset.

        Args:
            df: Raw dataset DataFrame with 'text' and 'label' columns.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, y_train_encoded, y_test_encoded)
            where X values are text Series and y values are label Series / encoded arrays.
        """
        # Prepare
        clean_df = self.prepare_dataframe(df)

        # Encode labels
        y_encoded = self._label_encoder.fit_transform(clean_df["label"])
        self._label_classes_ = self._label_encoder.classes_
        self._is_fitted = True

        logger.info(
            "Label encoding fitted: %d classes -> %s",
            len(self._label_classes_), list(self._label_classes_)
        )

        X = clean_df["text"]
        y = clean_df["label"]

        # Stratified split to preserve class balance
        X_train, X_test, y_train, y_test, y_enc_train, y_enc_test = train_test_split(
            X, y, y_encoded,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        logger.info(
            "Train-test split: train=%d | test=%d (test_size=%.0f%%)",
            len(X_train), len(X_test), self.test_size * 100
        )
        return X_train, X_test, y_train, y_test, y_enc_train, y_enc_test

    # ── Label Utilities ───────────────────────────────────────────────────────

    def encode_labels(self, labels: List[str]) -> np.ndarray:
        """
        Encode a list of label strings to integer array.

        Args:
            labels: List of label strings.

        Returns:
            np.ndarray: Integer-encoded labels.

        Raises:
            RuntimeError: If the preprocessor has not been fitted yet.
        """
        self._check_fitted()
        return self._label_encoder.transform(labels)

    def decode_labels(self, encoded: np.ndarray) -> List[str]:
        """
        Decode integer labels back to string class names.

        Args:
            encoded: Array of integer-encoded labels.

        Returns:
            List[str]: Original label strings.
        """
        self._check_fitted()
        return list(self._label_encoder.inverse_transform(encoded))

    def get_label_classes(self) -> List[str]:
        """Return the list of class names in encoded order."""
        self._check_fitted()
        return list(self._label_classes_)

    def get_class_index(self, label: str) -> int:
        """Return the integer index for a label string."""
        self._check_fitted()
        classes = list(self._label_classes_)
        if label not in classes:
            raise ValueError(f"Unknown label: '{label}'. Known labels: {classes}")
        return classes.index(label)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "TextPreprocessor has not been fitted. Call fit_transform() first."
            )

    def get_preprocessing_config(self) -> Dict:
        """Return the preprocessing configuration as a serializable dict."""
        return {
            "remove_stopwords": self.remove_stopwords,
            "preserve_pii_chars": self.preserve_pii_chars,
            "min_text_length": self.min_text_length,
            "test_size": self.test_size,
            "random_state": self.random_state,
            "is_fitted": self._is_fitted,
            "num_classes": len(self._label_classes_) if self._label_classes_ is not None else 0,
            "classes": self.get_label_classes() if self._is_fitted else [],
        }

"""
machine_learning/classifiers/pii_classifier.py
===============================================
PII classification using three Scikit-learn models with TF-IDF vectorization.

Models:
  - Logistic Regression (multinomial, L2 regularized)
  - Random Forest (100 estimators)
  - Support Vector Machine (LinearSVC with probability calibration)

Features:
  - TF-IDF with unigrams + bigrams
  - Joblib model persistence
  - Batch and single-text prediction
  - Per-class probability scores

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from utils.logger import get_logger

logger = get_logger(__name__)

# ── Model Definitions ─────────────────────────────────────────────────────────

MODEL_LOGISTIC = "logistic_regression"
MODEL_RANDOM_FOREST = "random_forest"
MODEL_SVM = "svm"
MODEL_GB = "gradient_boosting"
MODEL_XGB = "xgboost"
MODEL_LGBM = "lightgbm"
MODEL_MLP = "mlp"

ALL_MODELS: List[str] = [
    MODEL_LOGISTIC,
    MODEL_RANDOM_FOREST,
    MODEL_SVM,
    MODEL_GB,
    MODEL_XGB,
    MODEL_LGBM,
    MODEL_MLP,
]


def _build_tfidf_vectorizer(
    max_features: int = 10000,
    ngram_min: int = 1,
    ngram_max: int = 2,
) -> TfidfVectorizer:
    """
    Build a TF-IDF vectorizer with both word and character n-gram subword features.

    Using sublinear_tf and min_df reduces the impact of very frequent terms
    and filters out very rare terms that might be noise.

    Args:
        max_features: Maximum vocabulary size.
        ngram_min:    Minimum n-gram range.
        ngram_max:    Maximum n-gram range.

    Returns:
        TfidfVectorizer: Configured vectorizer (not yet fitted).
    """
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(ngram_min, ngram_max),
        max_features=max_features,
        sublinear_tf=True,      # log(1 + tf) — reduces skew from high-freq terms
        min_df=2,               # Ignore terms that appear fewer than 2 times
        max_df=0.95,            # Ignore terms in more than 95% of documents
        strip_accents="unicode",
        lowercase=True,
    )


def _build_logistic_regression(random_state: int = 42) -> LogisticRegression:
    """
    Build a multinomial logistic regression classifier.

    Solver 'lbfgs' supports multi-class natively and works well with L2 penalty.
    C=5.0 provides moderate regularization.

    Args:
        random_state: Random seed for reproducibility.

    Returns:
        LogisticRegression: Configured classifier.
    """
    return LogisticRegression(
        C=5.0,
        max_iter=1000,
        multi_class="multinomial",
        solver="lbfgs",
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )


def _build_random_forest(random_state: int = 42) -> RandomForestClassifier:
    """
    Build a Random Forest classifier.

    100 estimators with max_depth=30 provides good coverage without overfitting.
    class_weight='balanced' handles any class imbalance.

    Args:
        random_state: Random seed.

    Returns:
        RandomForestClassifier: Configured classifier.
    """
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )


def _build_svm(random_state: int = 42) -> CalibratedClassifierCV:
    """
    Build a calibrated LinearSVC for probabilistic output.

    LinearSVC is efficient for high-dimensional sparse TF-IDF features.
    CalibratedClassifierCV wraps it to provide predict_proba support.

    Args:
        random_state: Random seed.

    Returns:
        CalibratedClassifierCV: SVM with probability calibration.
    """
    svc = LinearSVC(
        C=1.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
    )
    return CalibratedClassifierCV(svc, cv=3, method="sigmoid")


def _build_gradient_boosting(random_state: int = 42) -> GradientBoostingClassifier:
    """
    Build a Gradient Boosting classifier.
    """
    return GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=random_state,
    )


def _build_xgboost(random_state: int = 42) -> XGBClassifier:
    """
    Build an XGBoost classifier.
    """
    return XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=random_state,
        eval_metric="mlogloss",
        n_jobs=-1,
    )


def _build_lightgbm(random_state: int = 42) -> LGBMClassifier:
    """
    Build a LightGBM classifier.
    """
    return LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        class_weight="balanced",
        random_state=random_state,
        verbose=-1,
        n_jobs=-1,
    )


def _build_mlp(random_state: int = 42) -> MLPClassifier:
    """
    Build a Multi-Layer Perceptron (Deep Learning) classifier.
    """
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=0.0001,
        max_iter=500,
        early_stopping=True,
        n_iter_no_change=10,
        random_state=random_state,
    )


# ── PII Classifier ────────────────────────────────────────────────────────────

class PIIClassifier:
    """
    Multi-class PII classifier using TF-IDF + Scikit-learn models.

    Supports training, prediction, saving, and loading for three model types.
    Each model is stored as a Sklearn Pipeline (TF-IDF + classifier).

    Example:
        >>> clf = PIIClassifier(max_features=10000)
        >>> clf.train_all(X_train, y_train_encoded, label_classes)
        >>> predictions = clf.predict("Your email john@example.com is on file.")
    """

    def __init__(
        self,
        max_features: int = 10000,
        ngram_min: int = 1,
        ngram_max: int = 2,
        random_state: int = 42,
        models_dir: str = "models",
    ) -> None:
        """
        Initialize the PII classifier.

        Args:
            max_features:  TF-IDF vocabulary size.
            ngram_min:     Minimum n-gram size.
            ngram_max:     Maximum n-gram size.
            random_state:  Random seed.
            models_dir:    Directory for saving/loading model files.
        """
        self.max_features = max_features
        self.ngram_min = ngram_min
        self.ngram_max = ngram_max
        self.random_state = random_state
        self.models_dir = models_dir

        self._pipelines: Dict[str, Pipeline] = {}
        self._label_classes: List[str] = []
        self._vectorizer: Optional[TfidfVectorizer] = None

        os.makedirs(models_dir, exist_ok=True)

    def _build_pipeline(self, model_name: str) -> Pipeline:
        """
        Build a scikit-learn Pipeline (TF-IDF + classifier) for a given model.

        Args:
            model_name: The name of the model to build.

        Returns:
            Pipeline: Untrained sklearn pipeline.

        Raises:
            ValueError: If an unknown model name is provided.
        """
        vectorizer = _build_tfidf_vectorizer(
            self.max_features, self.ngram_min, self.ngram_max
        )

        if model_name == MODEL_LOGISTIC:
            classifier = _build_logistic_regression(self.random_state)
        elif model_name == MODEL_RANDOM_FOREST:
            classifier = _build_random_forest(self.random_state)
        elif model_name == MODEL_SVM:
            classifier = _build_svm(self.random_state)
        elif model_name == MODEL_GB:
            classifier = _build_gradient_boosting(self.random_state)
        elif model_name == MODEL_XGB:
            classifier = _build_xgboost(self.random_state)
        elif model_name == MODEL_LGBM:
            classifier = _build_lightgbm(self.random_state)
        elif model_name == MODEL_MLP:
            classifier = _build_mlp(self.random_state)
        else:
            raise ValueError(
                f"Unknown model: '{model_name}'. Valid options: {ALL_MODELS}"
            )

        return Pipeline([
            ("tfidf", vectorizer),
            ("classifier", classifier),
        ])

    def train(
        self, model_name: str, X_train: np.ndarray, y_train: np.ndarray
    ) -> Pipeline:
        """
        Train a single model on the provided training data.

        Args:
            model_name: One of MODEL_LOGISTIC, MODEL_RANDOM_FOREST, MODEL_SVM.
            X_train:    Array/Series of preprocessed text strings.
            y_train:    Array of integer-encoded labels.

        Returns:
            Pipeline: The fitted sklearn pipeline.
        """
        logger.info("Training model: %s (n=%d samples)...", model_name, len(X_train))
        pipeline = self._build_pipeline(model_name)
        pipeline.fit(X_train, y_train)
        self._pipelines[model_name] = pipeline
        logger.info("Model trained: %s ✓", model_name)
        return pipeline

    def train_all(
        self,
        X_train,
        y_train: np.ndarray,
        label_classes: List[str],
    ) -> Dict[str, Pipeline]:
        """
        Train all three models (LR, RF, SVM) on the training data.

        Args:
            X_train:       Training text data (Series or array of strings).
            y_train:       Integer-encoded training labels.
            label_classes: Ordered list of class name strings.

        Returns:
            Dict[str, Pipeline]: Dictionary of {model_name: fitted_pipeline}.
        """
        self._label_classes = label_classes
        logger.info(
            "Training all models on %d samples, %d classes...",
            len(X_train), len(label_classes)
        )

        for model_name in ALL_MODELS:
            self.train(model_name, X_train, y_train)

        # Save the vectorizer from the best pipeline for reuse
        if MODEL_LOGISTIC in self._pipelines:
            self._vectorizer = self._pipelines[MODEL_LOGISTIC].named_steps["tfidf"]

        logger.info("All models trained successfully: %s", ALL_MODELS)
        return self._pipelines

    def predict(
        self, text: str, model_name: Optional[str] = None
    ) -> Dict[str, object]:
        """
        Predict the PII class for a single text string.

        Args:
            text:       Input text to classify.
            model_name: Which model to use. Defaults to first available.

        Returns:
            Dict with keys: label (str), confidence (float), all_probabilities (Dict).

        Raises:
            RuntimeError: If no models have been trained or loaded.
        """
        if not self._pipelines:
            raise RuntimeError(
                "No models available. Train models or load them first."
            )

        active_model = model_name or next(iter(self._pipelines))
        if active_model not in self._pipelines:
            raise ValueError(
                f"Model '{active_model}' not found. Available: {list(self._pipelines.keys())}"
            )

        pipeline = self._pipelines[active_model]
        proba = pipeline.predict_proba([text])[0]
        predicted_index = int(np.argmax(proba))
        predicted_label = (
            self._label_classes[predicted_index]
            if self._label_classes
            else str(predicted_index)
        )

        all_probs = {}
        for i, cls in enumerate(self._label_classes):
            all_probs[cls] = round(float(proba[i]), 4)

        return {
            "label": predicted_label,
            "confidence": round(float(proba[predicted_index]), 4),
            "all_probabilities": all_probs,
            "model_used": active_model,
        }

    def predict_batch(
        self, texts: List[str], model_name: Optional[str] = None
    ) -> List[Dict]:
        """
        Predict PII classes for a batch of text strings.

        Args:
            texts:      List of input text strings.
            model_name: Which model to use.

        Returns:
            List[Dict]: List of prediction result dicts.
        """
        if not self._pipelines:
            raise RuntimeError("No models available. Train or load first.")

        active_model = model_name or next(iter(self._pipelines))
        pipeline = self._pipelines[active_model]
        probas = pipeline.predict_proba(texts)

        results = []
        for proba in probas:
            predicted_index = int(np.argmax(proba))
            predicted_label = (
                self._label_classes[predicted_index]
                if self._label_classes
                else str(predicted_index)
            )
            all_probs = {
                cls: round(float(proba[i]), 4)
                for i, cls in enumerate(self._label_classes)
            }
            results.append({
                "label": predicted_label,
                "confidence": round(float(proba[predicted_index]), 4),
                "all_probabilities": all_probs,
                "model_used": active_model,
            })
        return results

    def get_feature_importance(
        self, model_name: str = MODEL_RANDOM_FOREST, top_n: int = 20
    ) -> List[Tuple[str, float]]:
        """
        Return top N important features for tree-based models.

        Args:
            model_name: Must be MODEL_RANDOM_FOREST.
            top_n:      Number of top features to return.

        Returns:
            List[Tuple[str, float]]: Sorted list of (feature_name, importance).

        Raises:
            ValueError: If model doesn't support feature importance.
        """
        if model_name not in self._pipelines:
            raise ValueError(f"Model '{model_name}' is not trained.")

        pipeline = self._pipelines[model_name]
        vectorizer = pipeline.named_steps["tfidf"]
        classifier = pipeline.named_steps["classifier"]

        if not hasattr(classifier, "feature_importances_"):
            raise ValueError(
                f"Model '{model_name}' does not support feature_importances_."
            )

        feature_names = vectorizer.get_feature_names_out()
        importances = classifier.feature_importances_
        sorted_idx = np.argsort(importances)[::-1][:top_n]

        return [(feature_names[i], round(float(importances[i]), 6)) for i in sorted_idx]

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_model(self, model_name: str) -> str:
        """
        Save a trained model pipeline to disk using Joblib.

        Args:
            model_name: Name of the model to save.

        Returns:
            str: Absolute path to the saved model file.

        Raises:
            ValueError: If the model has not been trained.
        """
        if model_name not in self._pipelines:
            raise ValueError(f"Model '{model_name}' has not been trained.")

        filepath = os.path.join(self.models_dir, f"{model_name}.pkl")
        payload = {
            "pipeline": self._pipelines[model_name],
            "label_classes": self._label_classes,
            "model_name": model_name,
            "max_features": self.max_features,
        }
        joblib.dump(payload, filepath, compress=3)
        size_kb = os.path.getsize(filepath) / 1024
        logger.info("Model saved: %s (%.1f KB)", filepath, size_kb)
        return filepath

    def save_all_models(self) -> Dict[str, str]:
        """Save all trained model pipelines to disk."""
        paths = {}
        for model_name in self._pipelines:
            paths[model_name] = self.save_model(model_name)
        return paths

    def save_best_model(self, best_model_name: str, output_path: str) -> str:
        """
        Save the best model to a designated 'best model' file.

        Args:
            best_model_name: Name of the best model.
            output_path:     Path for the best model file.

        Returns:
            str: Path to the saved best model file.
        """
        if best_model_name not in self._pipelines:
            raise ValueError(f"Model '{best_model_name}' is not trained.")

        payload = {
            "pipeline": self._pipelines[best_model_name],
            "label_classes": self._label_classes,
            "model_name": best_model_name,
            "max_features": self.max_features,
        }
        joblib.dump(payload, output_path, compress=3)
        logger.info("Best model (%s) saved: %s", best_model_name, output_path)
        return output_path

    def load_model(self, filepath: str) -> str:
        """
        Load a model pipeline from disk.

        Args:
            filepath: Path to the .pkl model file.

        Returns:
            str: The loaded model name.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")

        payload = joblib.load(filepath)
        model_name = payload["model_name"]
        self._pipelines[model_name] = payload["pipeline"]
        self._label_classes = payload.get("label_classes", [])
        logger.info("Model loaded: %s from %s", model_name, filepath)
        return model_name

    def load_best_model(self, filepath: str) -> str:
        """
        Load the best model from its designated file.

        Args:
            filepath: Path to the best model .pkl file.

        Returns:
            str: The loaded model name.
        """
        return self.load_model(filepath)

    def is_model_available(self, model_name: str) -> bool:
        """Check if a model is loaded in memory."""
        return model_name in self._pipelines

    def get_available_models(self) -> List[str]:
        """Return names of all currently loaded models."""
        return list(self._pipelines.keys())

    def get_label_classes(self) -> List[str]:
        """Return the label class names."""
        return self._label_classes

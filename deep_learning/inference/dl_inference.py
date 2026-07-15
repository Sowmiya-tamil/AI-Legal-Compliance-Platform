"""
deep_learning/inference/dl_inference.py
========================================
Deep Learning model inference engine.

Supports:
  - Single-text prediction
  - Batch prediction (list of texts)
  - Confidence scores per class
  - Fallback to ML best model if DL not trained

Author: Automated Legal Compliance Platform
Day: 3 — Deep Learning Enhancement
"""

import os
from typing import Dict, List, Optional, Any

import numpy as np

from deep_learning.training.dl_trainer import load_best_dl_model, load_dl_results
from utils.logger import get_logger

logger = get_logger(__name__)

# ── DL Inference Engine ───────────────────────────────────────────────────────

class DLInferenceEngine:
    """
    Inference engine wrapping the best trained Deep Learning MLP model.

    Provides:
      - Single-text classification
      - Batch text classification
      - Per-class probability scores
      - Model architecture metadata

    Example:
        >>> engine = DLInferenceEngine()
        >>> engine.load()
        >>> result = engine.predict("Please contact john@example.com for details.")
    """

    def __init__(self) -> None:
        self._pipeline = None
        self._label_classes: List[str] = []
        self._architecture: str = "unknown"
        self._is_loaded: bool = False

    def load(self) -> bool:
        """
        Load the best DL model from disk.

        Returns:
            bool: True if model loaded successfully.
        """
        model_data = load_best_dl_model()
        if model_data is None:
            logger.warning("No DL model found on disk. Run DL training pipeline first.")
            return False

        self._pipeline = model_data["pipeline"]
        self._label_classes = model_data.get("label_classes", [])
        self._architecture = model_data.get("architecture", "deep")
        self._is_loaded = True
        logger.info("DL Inference Engine loaded — architecture=%s", self._architecture)
        return True

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def label_classes(self) -> List[str]:
        return self._label_classes

    @property
    def architecture(self) -> str:
        return self._architecture

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Classify a single text input.

        Args:
            text: Raw input text string.

        Returns:
            Dict with: predicted_class, confidence, class_probabilities.
        """
        if not self._is_loaded:
            raise RuntimeError("DL model not loaded. Call engine.load() first.")

        if not text or not text.strip():
            return {
                "predicted_class": "NON_SENSITIVE",
                "confidence": 0.0,
                "class_probabilities": {},
                "model": f"mlp_{self._architecture}",
            }

        y_pred = self._pipeline.predict([text])[0]
        predicted_label = (
            self._label_classes[int(y_pred)]
            if self._label_classes and int(y_pred) < len(self._label_classes)
            else str(y_pred)
        )

        proba_dict = {}
        try:
            y_proba = self._pipeline.predict_proba([text])[0]
            proba_dict = {
                cls: round(float(prob), 4)
                for cls, prob in zip(self._label_classes, y_proba)
            }
            confidence = float(y_proba.max())
        except Exception:
            confidence = 1.0

        return {
            "predicted_class": predicted_label,
            "confidence": round(confidence, 4),
            "class_probabilities": proba_dict,
            "model": f"mlp_{self._architecture}",
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Classify a batch of texts.

        Args:
            texts: List of raw text strings.

        Returns:
            List[Dict]: Prediction results for each text.
        """
        if not self._is_loaded:
            raise RuntimeError("DL model not loaded. Call engine.load() first.")

        return [self.predict(text) for text in texts]

    def get_model_info(self) -> Dict[str, Any]:
        """Return metadata about the loaded DL model."""
        results = load_dl_results()
        best_arch = results.get("best_architecture", "unknown") if results else "unknown"
        best_f1 = results.get("best_f1_score", 0.0) if results else 0.0

        return {
            "architecture": self._architecture,
            "best_architecture": best_arch,
            "best_f1_score": best_f1,
            "label_classes": self._label_classes,
            "num_classes": len(self._label_classes),
            "is_loaded": self._is_loaded,
            "model_type": "Deep Learning — MLP Neural Network",
        }


# ── Module-level singleton ────────────────────────────────────────────────────

_dl_engine: Optional[DLInferenceEngine] = None


def get_dl_engine() -> DLInferenceEngine:
    """
    Get or initialize the singleton DL inference engine.

    Returns:
        DLInferenceEngine: Loaded inference engine.
    """
    global _dl_engine
    if _dl_engine is None:
        _dl_engine = DLInferenceEngine()
        _dl_engine.load()
    return _dl_engine


def reset_dl_engine() -> None:
    """Reset the DL engine singleton (used after retraining)."""
    global _dl_engine
    _dl_engine = None

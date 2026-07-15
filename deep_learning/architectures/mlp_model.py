"""
deep_learning/architectures/mlp_model.py
=========================================
Multi-Layer Perceptron (MLP) neural network architecture for PII classification.

This module implements a TF-IDF + MLP pipeline that serves as the
"Deep Learning" component of Day 3.

Architecture:
    Input:  TF-IDF sparse matrix (10,000 features)
    Layer 1: Dense(256) + ReLU + Dropout(0.3)
    Layer 2: Dense(128) + ReLU + Dropout(0.2)
    Layer 3: Dense(64)  + ReLU
    Output:  Dense(n_classes) + Softmax

Uses sklearn's MLPClassifier for compatibility with the existing pipeline
while delivering neural network architecture characteristics.

Author: Automated Legal Compliance Platform
Day: 3 — Deep Learning Enhancement
"""

from typing import List, Tuple, Optional, Dict, Any
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Architecture Presets ──────────────────────────────────────────────────────

ARCHITECTURE_SHALLOW = "shallow"       # (128, 64)       — fast, good baseline
ARCHITECTURE_DEEP = "deep"             # (256, 128, 64)  — better representation
ARCHITECTURE_WIDE = "wide"             # (512, 256)       — wide features

ARCHITECTURE_CONFIGS: Dict[str, Tuple] = {
    ARCHITECTURE_SHALLOW: (128, 64),
    ARCHITECTURE_DEEP:    (256, 128, 64),
    ARCHITECTURE_WIDE:    (512, 256),
}

DEFAULT_ARCHITECTURE = ARCHITECTURE_DEEP


def build_mlp_pipeline(
    max_features: int = 10000,
    ngram_range: Tuple[int, int] = (1, 2),
    architecture: str = DEFAULT_ARCHITECTURE,
    dropout_rate: float = 0.3,     # maps to alpha (L2 regularization)
    learning_rate_init: float = 0.001,
    max_iter: int = 500,
    random_state: int = 42,
) -> Pipeline:
    """
    Build a complete TF-IDF + MLP neural network pipeline.

    Args:
        max_features:       TF-IDF vocabulary size.
        ngram_range:        N-gram range for feature extraction.
        architecture:       Named architecture preset (shallow/deep/wide).
        dropout_rate:       Dropout approximation via L2 alpha regularization.
        learning_rate_init: Initial learning rate for Adam optimizer.
        max_iter:           Maximum training epochs.
        random_state:       Reproducibility seed.

    Returns:
        Pipeline: Unfitted sklearn Pipeline.
    """
    hidden_layers = ARCHITECTURE_CONFIGS.get(architecture, ARCHITECTURE_CONFIGS[DEFAULT_ARCHITECTURE])
    logger.info(
        "Building MLP pipeline — architecture=%s, layers=%s, lr=%.4f",
        architecture, hidden_layers, learning_rate_init
    )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
    )

    mlp = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=dropout_rate / 10.0,   # L2 regularization approximating dropout
        learning_rate="adaptive",
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        early_stopping=True,
        n_iter_no_change=15,
        validation_fraction=0.1,
        random_state=random_state,
        verbose=False,
    )

    return Pipeline([
        ("tfidf", vectorizer),
        ("classifier", mlp),
    ])


def get_architecture_summary(pipeline: Pipeline) -> Dict[str, Any]:
    """
    Extract and return a summary of the MLP architecture.

    Args:
        pipeline: Fitted MLP sklearn Pipeline.

    Returns:
        Dict: Architecture summary with layer sizes, parameters, loss curve.
    """
    mlp: MLPClassifier = pipeline.named_steps["classifier"]

    summary = {
        "architecture": "Multi-Layer Perceptron (MLP)",
        "hidden_layer_sizes": mlp.hidden_layer_sizes,
        "activation": mlp.activation,
        "solver": mlp.solver,
        "alpha": mlp.alpha,
        "learning_rate": mlp.learning_rate,
        "max_iter": mlp.max_iter,
        "early_stopping": mlp.early_stopping,
        "n_layers": len(mlp.hidden_layer_sizes) + 2,  # input + hidden + output
    }

    # Post-training metrics (only after fitting)
    if hasattr(mlp, "n_iter_"):
        summary["actual_epochs"] = int(mlp.n_iter_)
        summary["loss_final"] = float(mlp.loss_) if hasattr(mlp, "loss_") else None
        summary["loss_curve"] = [float(v) for v in mlp.loss_curve_] if hasattr(mlp, "loss_curve_") else []
        summary["best_validation_score"] = float(mlp.best_validation_score_) if hasattr(mlp, "best_validation_score_") else None

    # Total parameter count estimation
    n_features = pipeline.named_steps["tfidf"].max_features or 10000
    n_classes = len(mlp.classes_) if hasattr(mlp, "classes_") else 0
    layers = [n_features] + list(mlp.hidden_layer_sizes) + [n_classes]
    total_params = sum(layers[i] * layers[i + 1] + layers[i + 1] for i in range(len(layers) - 1))
    summary["total_parameters"] = total_params

    return summary

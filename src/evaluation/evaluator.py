"""
Evaluation: Anomaly Detection Evaluator
Computes reconstruction-based anomaly detection metrics.

Strategy:
    1. Train VAE on normal (BENIGN) data only.
    2. Compute reconstruction loss on held-out normal test data.
    3. Set threshold at the Nth percentile of normal reconstruction loss.
    4. Classify samples with loss > threshold as anomalies (attacks).
    5. Evaluate using Precision, Recall, F1, and Confusion Matrix.
"""

import json
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, classification_report, confusion_matrix
)
from tensorflow.keras.models import Model

from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_reconstruction_loss(vae: Model, X: np.ndarray) -> np.ndarray:
    """
    Computes per-sample reconstruction loss (MSE) for a set of inputs.

    Args:
        vae: Trained VAE-LSTM model.
        X:   Input array of shape (N, timesteps, features).

    Returns:
        1D array of reconstruction losses, shape (N,).
    """
    reconstructed = vae.predict(X, verbose=0)

    # Flatten to (N, features) for MSE calculation
    X_flat = X.reshape((X.shape[0], X.shape[2]))
    rec_flat = reconstructed.reshape((reconstructed.shape[0], reconstructed.shape[2]))

    loss = np.mean(np.square(X_flat - rec_flat), axis=1)
    return loss


def compute_threshold(normal_loss: np.ndarray, percentile: int = 90) -> float:
    """
    Computes the anomaly detection threshold from normal data reconstruction losses.

    Args:
        normal_loss: Reconstruction losses from normal test samples.
        percentile:  Percentile to use as threshold (default: 90).

    Returns:
        Threshold value (float).
    """
    threshold = float(np.percentile(normal_loss, percentile))
    logger.info(f"Anomaly threshold ({percentile}th percentile): {threshold:.8f}")
    return threshold


def evaluate(vae: Model, X_normal: np.ndarray, X_attack: np.ndarray,
             threshold: float, config: dict) -> dict:
    """
    Evaluates the VAE anomaly detector on normal and attack data.

    Labels:
        - Normal samples → label 0
        - Attack samples → label 1

    Predictions:
        - reconstruction_loss > threshold → predicted anomaly (1)
        - reconstruction_loss <= threshold → predicted normal (0)

    Args:
        vae:       Trained VAE-LSTM model.
        X_normal:  Normal data array, shape (N, 1, features).
        X_attack:  Attack data array, shape (M, 1, features).
        threshold: Detection threshold float.
        config:    Full config dict.

    Returns:
        Dict with precision, recall, f1, accuracy, and report.
    """
    logger.info("Evaluating model on normal and attack data...")

    # Reconstruction losses
    normal_loss = compute_reconstruction_loss(vae, X_normal)
    attack_loss = compute_reconstruction_loss(vae, X_attack)

    # Predictions (1 = anomaly, 0 = normal)
    normal_preds = np.zeros(len(normal_loss), dtype=int)
    attack_preds = (attack_loss > threshold).astype(int)

    # True labels
    y_true = np.concatenate([np.zeros(len(normal_preds)), np.ones(len(attack_preds))])
    y_pred = np.concatenate([normal_preds, attack_preds])

    # Metrics
    precision = precision_score(y_true, y_pred, average="binary", zero_division=0)
    recall    = recall_score(y_true, y_pred, average="binary", zero_division=0)
    f1        = f1_score(y_true, y_pred, average="binary", zero_division=0)
    accuracy  = accuracy_score(y_true, y_pred)
    report    = classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"])
    cm        = confusion_matrix(y_true, y_pred)

    logger.info(f"Accuracy  : {accuracy:.4f}")
    logger.info(f"Precision : {precision:.4f}")
    logger.info(f"Recall    : {recall:.4f}")
    logger.info(f"F1 Score  : {f1:.4f}")
    logger.info(f"Classification Report:\n{report}")
    logger.info(f"Confusion Matrix:\n{cm}")

    results = {
        "accuracy":  round(accuracy, 6),
        "precision": round(precision, 6),
        "recall":    round(recall, 6),
        "f1_score":  round(f1, 6),
        "threshold": threshold,
        "normal_samples": int(len(normal_preds)),
        "attack_samples": int(len(attack_preds)),
        "confusion_matrix": cm.tolist(),
    }

    # Save metrics to JSON
    metrics_path = config["paths"]["metrics_save"]
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Metrics saved to: {metrics_path}")

    return results, normal_loss, attack_loss, cm

"""
Training: VAE-LSTM Trainer
Handles the full training loop, callbacks, and saving of model + history.
"""

import json
import numpy as np
from pathlib import Path
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Model

from src.utils.logger import get_logger

logger = get_logger(__name__)


def train(vae: Model, X_train: np.ndarray, X_test: np.ndarray, config: dict) -> object:
    """
    Trains the VAE-LSTM model on normal (BENIGN) data only.

    Uses EarlyStopping to prevent overfitting and saves:
        - Model weights to outputs/models/vae_lstm.h5
        - Training history to outputs/results/history.json

    Args:
        vae:     Compiled Keras VAE model.
        X_train: Training data, shape (N, 1, features).
        X_test:  Validation data, shape (M, 1, features).
        config:  Full config dict.

    Returns:
        Keras History object from model.fit().
    """
    epochs     = config["training"]["epochs"]
    batch_size = config["training"]["batch_size"]
    patience   = config["training"]["patience"]
    monitor    = config["training"]["monitor"]
    model_path = config["paths"]["model_save"]
    hist_path  = config["paths"]["history_save"]

    # Create output directories if they don't exist
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(hist_path).parent.mkdir(parents=True, exist_ok=True)

    logger.info("Starting VAE-LSTM training on BENIGN data only...")
    logger.info(f"  Epochs     : {epochs}")
    logger.info(f"  Batch size : {batch_size}")
    logger.info(f"  Patience   : {patience}")

    early_stopping = EarlyStopping(
        monitor=monitor,
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )

    history = vae.fit(
        X_train, X_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        validation_data=(X_test, X_test),
        callbacks=[early_stopping],
        verbose=1
    )

    # Save model weights
    vae.save(model_path)
    logger.info(f"Model saved to: {model_path}")

    # Save training history
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(hist_path, "w") as f:
        json.dump(history_dict, f, indent=2)
    logger.info(f"Training history saved to: {hist_path}")

    return history

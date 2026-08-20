"""
Main Entry Point
===============
Run the full IoV CAN Bus Anomaly Detection pipeline:
    1. Load & preprocess data
    2. Build VAE-LSTM model
    3. Train on BENIGN data
    4. Evaluate on normal + attack data
    5. Save model, metrics, and plots

Usage:
    python main.py --config configs/config.yaml
"""

import argparse
import numpy as np
import tensorflow as tf

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.data.dataset import (
    load_data, get_normal_data, get_attack_data,
    preprocess_normal, preprocess_attack, split_data
)
from src.models.vae_lstm import build_vae
from src.training.trainer import train
from src.evaluation.evaluator import compute_reconstruction_loss, compute_threshold, evaluate
from src.utils.visualization import (
    plot_class_distribution,
    plot_loss_curves,
    plot_reconstructions,
    plot_reconstruction_loss_distribution,
    plot_confusion_matrix
)

logger = get_logger(__name__)


def set_seeds(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="IoV CAN Bus Anomaly Detection — VAE-LSTM with Attention"
    )
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="Path to the YAML configuration file."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    # Reproducibility
    set_seeds(config["data"]["random_state"])

    logger.info("=" * 60)
    logger.info("  IoV CAN Bus Anomaly Detection — VAE-LSTM + Attention  ")
    logger.info("=" * 60)

    plots_dir = config["paths"]["plots_dir"]

    # ── Step 1: Load Data ────────────────────────────────────
    logger.info("[Step 1/5] Loading dataset...")
    df = load_data(config["data"]["path"])
    plot_class_distribution(df, config["data"]["target_column"], plots_dir)

    # ── Step 2: Preprocess ───────────────────────────────────
    logger.info("[Step 2/5] Preprocessing data...")
    normal_df = get_normal_data(df, config)
    attack_df = get_attack_data(df, config)

    X_normal_scaled, scaler = preprocess_normal(normal_df, config)
    X_attack_scaled          = preprocess_attack(attack_df, config, scaler)

    X_train, X_test = split_data(X_normal_scaled, config)

    # ── Step 3: Build Model ──────────────────────────────────
    logger.info("[Step 3/5] Building VAE-LSTM model...")
    input_shape = (X_train.shape[1], X_train.shape[2])  # (timesteps, features)
    vae = build_vae(input_shape, config)
    vae.summary()

    # ── Step 4: Train ────────────────────────────────────────
    logger.info("[Step 4/5] Training...")
    history = train(vae, X_train, X_test, config)
    plot_loss_curves(history, plots_dir)

    # Reconstruction plots — normal samples
    plot_reconstructions(
        X_test, vae.predict(X_test, verbose=0),
        n=5, title_prefix="Normal", plots_dir=plots_dir,
        filename="reconstructions_normal.png"
    )

    # Reconstruction plots — attack samples
    plot_reconstructions(
        X_attack_scaled, vae.predict(X_attack_scaled, verbose=0),
        n=5, title_prefix="Attack", plots_dir=plots_dir,
        filename="reconstructions_attack.png"
    )

    # ── Step 5: Evaluate ─────────────────────────────────────
    logger.info("[Step 5/5] Evaluating...")

    # Compute threshold from test (normal) reconstruction loss
    normal_test_loss = compute_reconstruction_loss(vae, X_test)
    threshold = compute_threshold(normal_test_loss, config["evaluation"]["threshold_percentile"])

    # Full evaluation
    results, normal_loss, attack_loss, cm = evaluate(
        vae, X_normal_scaled, X_attack_scaled, threshold, config
    )

    # Plots
    plot_reconstruction_loss_distribution(normal_loss, attack_loss, threshold, plots_dir)
    plot_confusion_matrix(cm, plots_dir)

    # ── Summary ──────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  RESULTS SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Accuracy  : {results['accuracy'] * 100:.2f}%")
    logger.info(f"  Precision : {results['precision'] * 100:.2f}%")
    logger.info(f"  Recall    : {results['recall'] * 100:.2f}%")
    logger.info(f"  F1 Score  : {results['f1_score'] * 100:.2f}%")
    logger.info(f"  Threshold : {results['threshold']:.8f}")
    logger.info("=" * 60)
    logger.info("Pipeline complete. All outputs saved to 'outputs/'.")


if __name__ == "__main__":
    main()

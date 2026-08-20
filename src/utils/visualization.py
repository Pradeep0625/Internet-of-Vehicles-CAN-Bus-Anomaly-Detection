"""
Utility: Visualization
All plotting functions for EDA, training, and evaluation.
Plots are auto-saved to the configured output directory.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def _save_fig(fig, plots_dir: str, filename: str):
    """Helper to save a figure to disk."""
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    filepath = Path(plots_dir) / filename
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    print(f"[Plot saved] {filepath}")


def plot_class_distribution(df, target_column: str, plots_dir: str = "outputs/plots"):
    """
    Plots the class distribution of the dataset.

    Args:
        df:            Raw DataFrame.
        target_column: Name of the label column.
        plots_dir:     Output directory for saving the plot.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    counts = df[target_column].value_counts()
    palette = sns.color_palette("viridis", len(counts))
    sns.barplot(x=counts.index, y=counts.values, palette=palette, ax=ax)
    ax.set_title("Class Distribution — Normal vs Attack Types", fontsize=14, fontweight="bold")
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 500, f"{v:,}", ha="center", fontsize=9)
    plt.tight_layout()
    _save_fig(fig, plots_dir, "class_distribution.png")
    plt.show()


def plot_loss_curves(history, plots_dir: str = "outputs/plots"):
    """
    Plots training and validation loss over epochs.

    Args:
        history:   Keras History object from model.fit().
        plots_dir: Output directory for saving the plot.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history["loss"], label="Training Loss", linewidth=2, color="#4C72B0")
    ax.plot(history.history["val_loss"], label="Validation Loss", linewidth=2,
            color="#DD8452", linestyle="--")
    ax.set_title("VAE-LSTM Training & Validation Loss", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_fig(fig, plots_dir, "loss_curves.png")
    plt.show()


def plot_reconstructions(original: np.ndarray, reconstructed: np.ndarray,
                         n: int = 5, title_prefix: str = "Sample",
                         plots_dir: str = "outputs/plots",
                         filename: str = "reconstructions.png"):
    """
    Plots original vs reconstructed samples side by side.

    Args:
        original:      Original input samples, shape (N, 1, features).
        reconstructed: Reconstructed samples from VAE, same shape.
        n:             Number of samples to plot.
        title_prefix:  Prefix for subplot titles.
        plots_dir:     Output directory.
        filename:      Output filename.
    """
    indices = np.random.choice(len(original), n, replace=False)
    fig, axes = plt.subplots(n, 2, figsize=(12, 3 * n))
    fig.suptitle(f"Original vs Reconstructed — {title_prefix}", fontsize=14, fontweight="bold")

    for i, idx in enumerate(indices):
        axes[i, 0].plot(original[idx].reshape(-1), color="#4C72B0", linewidth=1.5)
        axes[i, 0].set_title(f"Original {title_prefix} {i + 1}")
        axes[i, 0].grid(True, alpha=0.3)

        axes[i, 1].plot(reconstructed[idx].reshape(-1), color="#C44E52", linewidth=1.5)
        axes[i, 1].set_title(f"Reconstructed {title_prefix} {i + 1}")
        axes[i, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    _save_fig(fig, plots_dir, filename)
    plt.show()


def plot_reconstruction_loss_distribution(normal_loss: np.ndarray, attack_loss: np.ndarray,
                                           threshold: float, plots_dir: str = "outputs/plots"):
    """
    Plots the distribution of reconstruction errors for normal vs attack data.

    Args:
        normal_loss: Reconstruction losses for normal samples.
        attack_loss: Reconstruction losses for attack samples.
        threshold:   Detection threshold value.
        plots_dir:   Output directory.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(normal_loss, bins=100, alpha=0.6, label="Normal (BENIGN)", color="#4C72B0")
    ax.hist(attack_loss, bins=100, alpha=0.6, label="Attack", color="#C44E52")
    ax.axvline(threshold, color="green", linewidth=2, linestyle="--",
               label=f"Threshold = {threshold:.6f}")
    ax.set_title("Reconstruction Error Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Reconstruction Loss (MSE)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_fig(fig, plots_dir, "reconstruction_loss_distribution.png")
    plt.show()


def plot_confusion_matrix(cm: np.ndarray, plots_dir: str = "outputs/plots"):
    """
    Plots the confusion matrix as a heatmap.

    Args:
        cm:        Confusion matrix array from sklearn.
        plots_dir: Output directory.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Anomaly"],
                yticklabels=["Normal", "Anomaly"],
                ax=ax, linewidths=0.5, linecolor="gray")
    ax.set_title("Confusion Matrix — VAE-LSTM Anomaly Detection", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    _save_fig(fig, plots_dir, "confusion_matrix.png")
    plt.show()

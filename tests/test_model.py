"""
Tests: Model and Data Pipeline
Basic unit tests to verify correctness without running full training.
"""

import numpy as np
import pytest
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# ── Dummy config for testing ─────────────────────────────────
DUMMY_CONFIG = {
    "data": {
        "path": "data/raw/CICIoV2024.csv",
        "features": ["ID", "DATA_0", "DATA_1", "DATA_2", "DATA_3",
                     "DATA_4", "DATA_5", "DATA_6", "DATA_7"],
        "target_column": "specific_class",
        "normal_class": "BENIGN",
        "test_size": 0.2,
        "random_state": 42,
    },
    "model": {
        "latent_dim": 2,
        "lstm_units": 64,
        "attention_units": 32,
        "dense_units": 32,
        "dropout_rate": 0.3,
        "gaussian_noise": 0.1,
    },
    "training": {
        "epochs": 1,
        "batch_size": 8,
        "learning_rate": 0.001,
        "patience": 2,
        "monitor": "val_loss",
    },
    "evaluation": {
        "threshold_percentile": 90,
    },
    "paths": {
        "model_save": "outputs/models/vae_lstm_test.h5",
        "history_save": "outputs/results/history_test.json",
        "metrics_save": "outputs/results/metrics_test.json",
        "plots_dir": "outputs/plots",
    },
}


class TestAttentionLayer:
    """Tests for the custom Attention Layer."""

    def test_output_shape(self):
        """Attention layer should return context vector of shape (batch, features)."""
        import tensorflow as tf
        from src.models.attention import AttentionLayer

        batch, timesteps, features = 4, 1, 9
        dummy_input = tf.random.normal((batch, timesteps, features))
        layer = AttentionLayer(units=16)
        context, weights = layer(dummy_input)

        assert context.shape == (batch, features), \
            f"Expected ({batch}, {features}), got {context.shape}"
        assert weights.shape == (batch, timesteps, 1), \
            f"Expected ({batch}, {timesteps}, 1), got {weights.shape}"

    def test_attention_weights_sum_to_one(self):
        """Attention weights should sum to 1 along the timesteps axis."""
        import tensorflow as tf
        import numpy as np
        from src.models.attention import AttentionLayer

        dummy_input = tf.random.normal((8, 5, 16))
        layer = AttentionLayer(units=8)
        _, weights = layer(dummy_input)

        weight_sums = np.sum(weights.numpy(), axis=1)
        np.testing.assert_allclose(weight_sums, np.ones_like(weight_sums), atol=1e-5)


class TestVAELSTM:
    """Tests for the VAE-LSTM model builder."""

    def test_model_builds(self):
        """Model should build without errors."""
        from src.models.vae_lstm import build_vae
        input_shape = (1, 9)
        vae = build_vae(input_shape, DUMMY_CONFIG)
        assert vae is not None

    def test_model_output_shape(self):
        """VAE output shape should match input shape."""
        import numpy as np
        from src.models.vae_lstm import build_vae

        input_shape = (1, 9)
        vae = build_vae(input_shape, DUMMY_CONFIG)
        dummy_input = np.random.rand(16, 1, 9).astype(np.float32)
        output = vae.predict(dummy_input, verbose=0)
        assert output.shape == dummy_input.shape, \
            f"Expected {dummy_input.shape}, got {output.shape}"

    def test_model_has_kl_loss(self):
        """Model should have KL divergence in its losses."""
        from src.models.vae_lstm import build_vae
        vae = build_vae((1, 9), DUMMY_CONFIG)
        # KL loss is added via add_loss(), check losses list is non-empty
        assert len(vae.losses) > 0


class TestEvaluator:
    """Tests for the evaluator utilities."""

    def test_threshold_computation(self):
        """Threshold should be at the correct percentile."""
        from src.evaluation.evaluator import compute_threshold

        losses = np.array([0.01, 0.02, 0.03, 0.04, 0.05,
                           0.06, 0.07, 0.08, 0.09, 0.10])
        threshold = compute_threshold(losses, percentile=90)
        expected = np.percentile(losses, 90)
        assert abs(threshold - expected) < 1e-8

    def test_reconstruction_loss_shape(self):
        """Reconstruction loss should have one value per sample."""
        import numpy as np
        from src.models.vae_lstm import build_vae
        from src.evaluation.evaluator import compute_reconstruction_loss

        vae = build_vae((1, 9), DUMMY_CONFIG)
        X = np.random.rand(20, 1, 9).astype(np.float32)
        loss = compute_reconstruction_loss(vae, X)
        assert loss.shape == (20,), f"Expected (20,), got {loss.shape}"

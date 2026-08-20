"""
Model: VAE-LSTM with Attention Mechanism
Builds the full Variational Autoencoder with LSTM encoder and attention layer.

Architecture:
    Input → GaussianNoise → LSTM(64) → AttentionLayer(32)
          → Dense(32) → Dropout → z_mean / z_log_var
          → Sampling (reparameterization trick)
          → Dense(32) → Dropout → RepeatVector → LSTM(64) → TimeDistributed(Dense)
          → Reconstructed Output
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Lambda, Dropout,
    GaussianNoise, LSTM, RepeatVector,
    TimeDistributed, Flatten, Reshape
)
from tensorflow.keras.optimizers import Adam

from src.models.attention import AttentionLayer
from src.models.losses import vae_reconstruction_loss
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _sampling(args):
    """
    Reparameterization trick: samples z from N(z_mean, exp(z_log_var)).

    Args:
        args: Tuple of (z_mean, z_log_var) tensors.

    Returns:
        Sampled latent vector z.
    """
    z_mean, z_log_var = args
    latent_dim = K.shape(z_mean)[1]
    epsilon = K.random_normal(shape=(K.shape(z_mean)[0], latent_dim), mean=0.0, stddev=1.0)
    return z_mean + K.exp(0.5 * z_log_var) * epsilon


def build_vae(input_shape: tuple, config: dict) -> Model:
    """
    Builds and compiles the VAE-LSTM with Attention model.

    Args:
        input_shape: Shape of the input tensor (timesteps, features).
        config:      Full config dict loaded from config.yaml.

    Returns:
        Compiled Keras Model (VAE).
    """
    # Hyperparameters from config
    latent_dim    = config["model"]["latent_dim"]
    lstm_units    = config["model"]["lstm_units"]
    attn_units    = config["model"]["attention_units"]
    dense_units   = config["model"]["dense_units"]
    dropout_rate  = config["model"]["dropout_rate"]
    noise_stddev  = config["model"]["gaussian_noise"]
    learning_rate = config["training"]["learning_rate"]

    timesteps, n_features = input_shape

    # ── Encoder ──────────────────────────────────────────────
    input_layer = Input(shape=(timesteps, n_features), name="encoder_input")

    # Denoising: add Gaussian noise to input during training
    noisy_input = GaussianNoise(noise_stddev, name="gaussian_noise")(input_layer)

    # LSTM encoder — captures temporal patterns in CAN bus frames
    lstm_out = LSTM(lstm_units, activation="relu", return_sequences=True, name="encoder_lstm")(noisy_input)

    # Attention mechanism — focuses on informative time steps
    context_vector, _ = AttentionLayer(units=attn_units, name="attention")(lstm_out)
    context_vector = Flatten(name="attention_flatten")(context_vector)

    # Bottleneck dense layer
    x = Dense(dense_units, activation="relu", name="encoder_dense")(context_vector)
    x = Dropout(dropout_rate, name="encoder_dropout")(x)

    # ── Latent Space ──────────────────────────────────────────
    z_mean    = Dense(latent_dim, name="z_mean")(x)
    z_log_var = Dense(latent_dim, name="z_log_var")(x)

    # Reparameterization sampling
    z = Lambda(_sampling, output_shape=(latent_dim,), name="z_sampling")([z_mean, z_log_var])

    # ── Decoder ──────────────────────────────────────────────
    decoded = Dense(dense_units, activation="relu", name="decoder_dense")(z)
    decoded = Dropout(dropout_rate, name="decoder_dropout")(decoded)

    # Expand back to sequence
    decoded = RepeatVector(timesteps, name="repeat_vector")(decoded)
    decoded = Reshape((timesteps, dense_units), name="decoder_reshape")(decoded)

    # LSTM decoder — reconstructs temporal structure
    decoded = LSTM(lstm_units, activation="relu", return_sequences=True, name="decoder_lstm")(decoded)

    # Output layer — reconstructs original feature space
    output_layer = TimeDistributed(
        Dense(n_features, activation="sigmoid"),
        name="decoder_output"
    )(decoded)

    # ── Build & Compile ──────────────────────────────────────
    vae = Model(input_layer, output_layer, name="VAE_LSTM_Attention")
    vae.compile(optimizer=Adam(learning_rate=learning_rate), loss=vae_reconstruction_loss)

    logger.info("VAE-LSTM model built successfully.")
    logger.info(f"  Input shape  : {input_shape}")
    logger.info(f"  Latent dim   : {latent_dim}")
    logger.info(f"  Total params : {vae.count_params():,}")

    return vae
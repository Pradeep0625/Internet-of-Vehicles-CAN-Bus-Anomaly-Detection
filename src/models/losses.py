"""
Model Component: Loss Functions
Defines the KL Divergence Layer and VAE reconstruction loss for the VAE-LSTM.
"""

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Layer


class KLLossLayer(Layer):
    """
    Custom Keras Layer that computes and adds the KL Divergence loss.

    The KL divergence is computed between the learned latent distribution
    N(z_mean, exp(z_log_var)) and the standard normal N(0, 1).

    KL = -0.5 * sum(1 + z_log_var - z_mean^2 - exp(z_log_var))

    This layer adds the KL loss to the model's total loss via `add_loss()`
    and passes inputs through unchanged.
    """

    def call(self, inputs):
        """
        Computes and registers KL divergence loss.

        Args:
            inputs: List of [z_mean, z_log_var] tensors.

        Returns:
            Same [z_mean, z_log_var] tensors (pass-through).
        """
        z_mean, z_log_var = inputs
        kl_loss = -0.5 * K.sum(
            1 + z_log_var - K.square(z_mean) - K.exp(z_log_var),
            axis=-1
        )
        self.add_loss(K.mean(kl_loss))
        return inputs

    def get_config(self):
        return super(KLLossLayer, self).get_config()


def vae_reconstruction_loss(y_true, y_pred):
    """
    VAE Reconstruction Loss (Mean Squared Error).

    Measures how well the decoder reconstructs the original CAN bus frames.
    Lower loss on normal data, higher loss on attack data.

    Args:
        y_true: Ground truth input tensor.
        y_pred: Reconstructed output tensor from decoder.

    Returns:
        Scalar MSE reconstruction loss.
    """
    return K.mean(K.square(y_true - y_pred))

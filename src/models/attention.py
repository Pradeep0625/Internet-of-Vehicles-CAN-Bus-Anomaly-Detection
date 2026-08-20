"""
Model Component: Custom Attention Layer
Implements a context-based attention mechanism for the LSTM encoder output.
"""

import tensorflow as tf
from tensorflow.keras import layers, backend as K


class AttentionLayer(layers.Layer):
    """
    Custom Attention Layer for weighting LSTM hidden states.

    Given a sequence of LSTM outputs, computes attention scores and
    returns a weighted context vector and the attention weights.

    Architecture:
        score = tanh(inputs @ W + b)
        attention_weights = softmax(score @ u)
        context_vector = sum(attention_weights * inputs, axis=1)

    Args:
        units: Dimensionality of the attention space.
    """

    def __init__(self, units: int, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        """Initialize trainable weights."""
        self.W = self.add_weight(
            name="attention_W",
            shape=(input_shape[-1], self.units),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="attention_b",
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
        )
        self.u = self.add_weight(
            name="attention_u",
            shape=(self.units, 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs):
        """
        Forward pass of the attention mechanism.

        Args:
            inputs: LSTM output tensor of shape (batch, timesteps, features).

        Returns:
            Tuple of:
                - context_vector: Weighted sum of inputs, shape (batch, features).
                - attention_weights: Per-timestep weights, shape (batch, timesteps, 1).
        """
        # Score computation: (batch, timesteps, units)
        score = K.tanh(K.dot(inputs, self.W) + self.b)

        # Attention weights: (batch, timesteps, 1)
        attention_weights = K.softmax(K.dot(score, self.u), axis=1)

        # Context vector: (batch, features)
        context_vector = attention_weights * inputs
        context_vector = K.sum(context_vector, axis=1)

        return context_vector, attention_weights

    def get_config(self):
        """Returns the config for serialization."""
        config = super(AttentionLayer, self).get_config()
        config.update({"units": self.units})
        return config

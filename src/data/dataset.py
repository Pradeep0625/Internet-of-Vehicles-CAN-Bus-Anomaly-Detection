"""
Data Pipeline: Dataset Loading, Preprocessing, and Splitting
Handles all data-related operations for the VAE-LSTM anomaly detector.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
from typing import Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_data(path: str) -> pd.DataFrame:
    """
    Loads the CICIoV2024 dataset from a CSV file.

    Args:
        path: Path to the CSV file.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            f"Please download CICIoV2024.csv and place it in 'data/raw/'."
        )
    logger.info(f"Loading dataset from: {path}")
    df = pd.read_csv(path)
    df = df.dropna()
    logger.info(f"Dataset loaded — shape: {df.shape}")
    logger.info(f"Class distribution:\n{df['specific_class'].value_counts().to_string()}")
    return df


def get_normal_data(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Filters and returns only the normal (BENIGN) samples.

    Args:
        df:     Full DataFrame.
        config: Config dict (data section).

    Returns:
        Filtered DataFrame with only BENIGN samples.
    """
    normal_class = config["data"]["normal_class"]
    normal_df = df[df[config["data"]["target_column"]] == normal_class]
    logger.info(f"Normal samples ('{normal_class}'): {len(normal_df):,}")
    return normal_df


def get_attack_data(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Filters and returns only the attack (non-BENIGN) samples.

    Args:
        df:     Full DataFrame.
        config: Config dict (data section).

    Returns:
        Filtered DataFrame with only attack samples.
    """
    normal_class = config["data"]["normal_class"]
    target_col = config["data"]["target_column"]
    attack_df = df[df[target_col] != normal_class]
    logger.info(f"Attack samples: {len(attack_df):,}")
    logger.info(f"Attack class breakdown:\n{attack_df[target_col].value_counts().to_string()}")
    return attack_df


def preprocess_normal(normal_df: pd.DataFrame, config: dict) -> Tuple[np.ndarray, MinMaxScaler]:
    """
    Scales and reshapes BENIGN data for VAE-LSTM input.

    Args:
        normal_df: DataFrame of normal samples.
        config:    Config dict.

    Returns:
        Tuple of (scaled_reshaped_array, fitted_scaler).
    """
    features = config["data"]["features"]
    X = normal_df[features].values

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Reshape to (samples, timesteps=1, features)
    X_scaled = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))
    logger.info(f"Normal data preprocessed — shape: {X_scaled.shape}")
    return X_scaled, scaler


def preprocess_attack(attack_df: pd.DataFrame, config: dict, scaler: MinMaxScaler) -> np.ndarray:
    """
    Scales and reshapes attack data using the already-fitted scaler.

    Args:
        attack_df: DataFrame of attack samples.
        config:    Config dict.
        scaler:    Fitted MinMaxScaler from normal data preprocessing.

    Returns:
        Scaled and reshaped attack array.
    """
    features = config["data"]["features"]
    X_attack = attack_df[features].values
    X_attack_scaled = scaler.transform(X_attack)

    # Reshape to (samples, timesteps=1, features)
    X_attack_scaled = X_attack_scaled.reshape((X_attack_scaled.shape[0], 1, X_attack_scaled.shape[1]))
    logger.info(f"Attack data preprocessed — shape: {X_attack_scaled.shape}")
    return X_attack_scaled


def split_data(X: np.ndarray, config: dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Splits data into training and test sets.

    Args:
        X:      Input array.
        config: Config dict.

    Returns:
        Tuple of (X_train, X_test).
    """
    test_size = config["data"]["test_size"]
    random_state = config["data"]["random_state"]
    X_train, X_test = train_test_split(X, test_size=test_size, random_state=random_state)
    logger.info(f"Train size: {X_train.shape[0]:,} | Test size: {X_test.shape[0]:,}")
    return X_train, X_test

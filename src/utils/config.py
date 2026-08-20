"""
Utility: Configuration Loader
Loads and returns the YAML config as a nested dict/object.
"""

import yaml
import os
from pathlib import Path


class ConfigLoader:
    """Loads and provides access to the YAML configuration file."""

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        self._config = self._load()

    def _load(self) -> dict:
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def get(self, *keys, default=None):
        """
        Access nested config keys using dot-style arguments.
        Example: config.get('model', 'latent_dim') -> 2
        """
        result = self._config
        for key in keys:
            if isinstance(result, dict) and key in result:
                result = result[key]
            else:
                return default
        return result

    def __getitem__(self, key):
        return self._config[key]

    def __repr__(self):
        return f"ConfigLoader(path={self.config_path})"


def load_config(config_path: str = "configs/config.yaml") -> ConfigLoader:
    """
    Convenience function to load the config from a given path.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        ConfigLoader instance.
    """
    return ConfigLoader(config_path)

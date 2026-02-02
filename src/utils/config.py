"""
Configuration management utilities.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
import yaml
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = "qwen2.5-7b-instruct"
    hidden_size: int = 3584
    prediction_head: Dict[str, Any] = field(default_factory=lambda: {
        "hidden_dims": [512, 256],
        "dropout": 0.1,
        "num_bins": 20
    })


@dataclass
class TrainingConfig:
    """Training configuration."""
    optimizer: str = "adamw"
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 10
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0


@dataclass
class LossConfig:
    """Loss configuration."""
    lambda_weight: float = 0.95
    label_smoothing: float = 0.0


@dataclass
class BinsConfig:
    """Binning configuration."""
    num_bins: int = 20
    min_length: int = 1
    max_length: int = 8192
    scale: str = "log"


@dataclass
class DataConfig:
    """Data configuration."""
    max_input_length: int = 8192
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    num_workers: int = 4


@dataclass
class GPUConfig:
    """GPU configuration."""
    precision: str = "fp16"
    use_tf32: bool = True
    compile_model: bool = True
    compile_mode: str = "reduce-overhead"


@dataclass
class Config:
    """Complete configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    bins: BinsConfig = field(default_factory=BinsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    gpu: GPUConfig = field(default_factory=GPUConfig)
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)

        config = cls()

        if "model" in data:
            config.model = ModelConfig(**data["model"])
        if "training" in data:
            config.training = TrainingConfig(**data["training"])
        if "loss" in data:
            config.loss = LossConfig(**data["loss"])
        if "bins" in data:
            config.bins = BinsConfig(**data["bins"])
        if "data" in data:
            config.data = DataConfig(**data["data"])
        if "gpu" in data:
            config.gpu = GPUConfig(**data["gpu"])
        if "seed" in data:
            config.seed = data["seed"]

        return config

    def to_yaml(self, path: Union[str, Path]):
        """Save configuration to YAML file."""
        data = {
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "loss": self.loss.__dict__,
            "bins": self.bins.__dict__,
            "data": self.data.__dict__,
            "gpu": self.gpu.__dict__,
            "seed": self.seed
        }

        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "loss": self.loss.__dict__,
            "bins": self.bins.__dict__,
            "data": self.data.__dict__,
            "gpu": self.gpu.__dict__,
            "seed": self.seed
        }


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from file or use defaults.

    Args:
        config_path: Path to config file. If None, uses default.

    Returns:
        Configuration object
    """
    if config_path is None:
        # Try default locations
        default_paths = [
            Path("configs/training_config.yaml"),
            Path(__file__).parent.parent.parent / "configs" / "training_config.yaml"
        ]

        for path in default_paths:
            if path.exists():
                config_path = str(path)
                break

    if config_path and Path(config_path).exists():
        logger.info(f"Loading config from {config_path}")
        return Config.from_yaml(config_path)
    else:
        logger.info("Using default configuration")
        return Config()


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge override config into base config.

    Args:
        base: Base configuration dictionary
        override: Override values

    Returns:
        Merged configuration
    """
    result = base.copy()

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value

    return result


def get_model_config(model_name: str) -> Dict[str, Any]:
    """
    Get configuration for a specific model.

    Args:
        model_name: Model identifier

    Returns:
        Model-specific configuration
    """
    configs_dir = Path(__file__).parent.parent.parent / "configs" / "model_configs"

    # Try to find model-specific config
    model_name_normalized = model_name.lower().replace("/", "_").replace("-", "_")

    for suffix in [".yaml", ".yml"]:
        config_path = configs_dir / f"{model_name_normalized}{suffix}"
        if config_path.exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)

    # Return defaults based on model family
    if "qwen" in model_name.lower():
        return {
            "model_name": model_name,
            "model_type": "open_source",
            "hidden_size": 3584,
            "max_length": 32768,
            "recommended_batch_size": 8
        }
    elif "llama" in model_name.lower():
        return {
            "model_name": model_name,
            "model_type": "open_source",
            "hidden_size": 4096,
            "max_length": 8192,
            "recommended_batch_size": 4
        }
    else:
        # Default for API models
        return {
            "model_name": model_name,
            "model_type": "api",
            "max_length": 8192,
            "recommended_batch_size": 32
        }

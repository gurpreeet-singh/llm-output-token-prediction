#!/usr/bin/env python3
"""
Training script for LLM output length prediction using EGTP.

Usage:
    python scripts/train.py --config configs/training_config.yaml --data data/train.jsonl

Examples:
    # Train EGTP model with Llama (default)
    python scripts/train.py --data data/train.jsonl

    # Train EGTP model with Qwen (alternative)
    python scripts/train.py --model qwen --data data/train.jsonl

    # Resume from checkpoint
    python scripts/train.py --resume checkpoints/best_model.pt
"""

import argparse
import sys
from pathlib import Path
import yaml
import torch
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.bin_utils import LengthBinner
from src.data.dataset import LengthPredictionDataset, create_dataloader
from src.models.egtp import create_egtp_model, DEFAULT_MODEL, ALTERNATIVE_MODEL
from src.models.prediction_head import PredictionHead
from src.training.trainer import Trainer
from transformers import AutoTokenizer

# Model name mapping
MODEL_MAPPING = {
    "llama": DEFAULT_MODEL,  # meta-llama/Meta-Llama-3-8B-Instruct
    "qwen": ALTERNATIVE_MODEL,  # Qwen/Qwen2.5-7B-Instruct
}


def setup_gpu():
    """Configure GPU settings for L4."""
    if torch.cuda.is_available():
        # Enable TF32 for better performance on Ada Lovelace
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Log GPU info
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"Using GPU: {gpu_name} ({gpu_memory:.1f}GB)")


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_model(model_type: str, config: dict, device: str):
    """Create EGTP model based on type (llama or qwen)."""
    num_bins = config.get("bins", {}).get("num_bins", 20)
    hidden_dims = config.get("model", {}).get("prediction_head", {}).get("hidden_dims", [512, 256])
    dropout = config.get("model", {}).get("prediction_head", {}).get("dropout", 0.1)

    # Get model name from mapping or config
    if model_type in MODEL_MAPPING:
        model_name = MODEL_MAPPING[model_type]
    else:
        model_name = config.get("model", {}).get("name", DEFAULT_MODEL)

    logger.info(f"Using LLM: {model_name}")

    model = create_egtp_model(
        model_name=model_name,
        num_bins=num_bins,
        device=device,
        hidden_dims=hidden_dims,
        dropout=dropout,
        compile_model=config.get("gpu", {}).get("compile_model", False)
    )

    return model, model_name


def create_datasets(
    data_path: str,
    config: dict,
    tokenizer
):
    """Create train and validation datasets for EGTP training."""
    binner = LengthBinner(
        num_bins=config.get("bins", {}).get("num_bins", 20),
        min_length=config.get("bins", {}).get("min_length", 1),
        max_length=config.get("bins", {}).get("max_length", 8192),
        scale=config.get("bins", {}).get("scale", "log")
    )

    max_length = config.get("data", {}).get("max_input_length", 8192)

    # Load full dataset
    dataset = LengthPredictionDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        binner=binner,
        max_length=max_length
    )

    # Split into train/val
    train_ratio = config.get("data", {}).get("train_split", 0.9)
    train_size = int(len(dataset) * train_ratio)
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(config.get("seed", 42))
    )

    logger.info(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    return train_dataset, val_dataset, binner


def main():
    parser = argparse.ArgumentParser(description="Train LLM output length predictor")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config file"
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to training data (JSON/JSONL)"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["llama", "qwen"],
        default="llama",
        help="LLM to use for EGTP (llama=Llama-3-8B-Instruct, qwen=Qwen2.5-7B-Instruct)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of epochs (overrides config)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (overrides config)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    # Setup logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Setup GPU
    setup_gpu()

    # Load config
    config = load_config(args.config)

    # Override config with CLI args
    if args.epochs:
        config["training"] = config.get("training", {})
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"] = config.get("training", {})
        config["training"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"] = config.get("training", {})
        config["training"]["learning_rate"] = args.lr
    config["seed"] = args.seed

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)

    # Create EGTP model
    logger.info(f"Creating EGTP model with {args.model}...")
    model, model_name = create_model(args.model, config, args.device)

    # Get tokenizer from the loaded model
    tokenizer = model.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Create datasets
    logger.info("Loading datasets...")
    train_dataset, val_dataset, binner = create_datasets(
        args.data, config, tokenizer
    )

    # Create dataloaders
    batch_size = config.get("training", {}).get("batch_size", 16)
    train_loader = create_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.get("data", {}).get("num_workers", 4)
    )
    val_loader = create_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.get("data", {}).get("num_workers", 4)
    )

    # Create trainer config
    trainer_config = {
        "learning_rate": config.get("training", {}).get("learning_rate", 2e-5),
        "weight_decay": config.get("training", {}).get("weight_decay", 0.01),
        "epochs": config.get("training", {}).get("epochs", 10),
        "lambda_weight": config.get("loss", {}).get("lambda_weight", 0.95),
        "label_smoothing": config.get("loss", {}).get("label_smoothing", 0.0),
        "max_grad_norm": config.get("training", {}).get("max_grad_norm", 1.0),
        "precision": config.get("gpu", {}).get("precision", "fp16"),
        "scheduler": "cosine",
        "warmup_ratio": config.get("training", {}).get("warmup_ratio", 0.1),
        "save_every": 5
    }

    # Create trainer
    logger.info("Creating trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        binner=binner,
        config=trainer_config,
        device=args.device
    )

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(Path(args.resume))

    # Train
    logger.info("Starting training...")
    history = trainer.train(
        epochs=trainer_config["epochs"],
        save_dir=output_dir,
        early_stopping_patience=5
    )

    logger.info(f"Training complete! Best MAE: {history['best_val_mae']:.2f}")
    logger.info(f"Checkpoints saved to: {output_dir}")


if __name__ == "__main__":
    main()

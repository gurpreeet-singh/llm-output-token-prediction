#!/usr/bin/env python3
"""
Training script for DistilBERT API encoder.

This trains a lightweight model to predict output length for API-based models
(GPT-4, Claude, etc.) where we don't have access to internal hidden states.

Usage:
    python scripts/train_api_encoder.py --data data/api_train.jsonl
    python scripts/train_api_encoder.py --data data/api_train.jsonl --epochs 10 --batch-size 32
"""

import argparse
import sys
from pathlib import Path
import json
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from tqdm import tqdm
from loguru import logger
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.bin_utils import LengthBinner
from src.data.dataset import APIEncoderDataset, create_dataloader
from src.models.encoders.api_encoder import APILengthPredictor
from src.training.losses import JointPredictionLoss
from src.training.metrics import PredictionMetrics


def setup_gpu():
    """Configure GPU settings."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"Using GPU: {gpu_name} ({gpu_memory:.1f}GB)")
        return "cuda"
    else:
        logger.info("Using CPU")
        return "cpu"


class APIEncoderTrainer:
    """
    Trainer for DistilBERT API encoder.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        binner: LengthBinner,
        config: dict,
        device: str = "cuda"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.binner = binner
        self.config = config
        self.device = device

        # Loss function
        self.criterion = JointPredictionLoss(
            binner=binner,
            lambda_weight=config.get("lambda_weight", 0.95),
            label_smoothing=config.get("label_smoothing", 0.0)
        )

        # Optimizer - train all parameters (encoder + head)
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get("learning_rate", 2e-5),
            weight_decay=config.get("weight_decay", 0.01)
        )

        # Scheduler
        total_steps = len(train_loader) * config.get("epochs", 10)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=config.get("learning_rate", 2e-5) * 0.01
        )

        # Metrics
        self.val_metrics = PredictionMetrics(binner)

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_mae = float("inf")

        # Mixed precision
        self.use_amp = config.get("use_amp", True) and torch.cuda.is_available()
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

    def train_epoch(self) -> dict:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0
        total_ce_loss = 0
        total_mse_loss = 0
        total_mae = 0
        num_batches = 0

        progress = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")

        for batch in progress:
            # Move to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            soft_labels = batch["soft_labels"].to(self.device)
            true_lengths = batch["true_length"].to(self.device)

            # Optional: sampling parameters
            temperature = batch.get("temperature")
            top_k = batch.get("top_k")
            top_p = batch.get("top_p")

            if temperature is not None:
                temperature = temperature.to(self.device)
            if top_k is not None:
                top_k = top_k.to(self.device)
            if top_p is not None:
                top_p = top_p.to(self.device)

            self.optimizer.zero_grad()

            # Build kwargs for model (only pass sampling params if using enhanced encoder)
            model_kwargs = {}
            if self.config.get("include_sampling_params", False):
                if temperature is not None:
                    model_kwargs["temperature"] = temperature
                if top_k is not None:
                    model_kwargs["top_k"] = top_k
                if top_p is not None:
                    model_kwargs["top_p"] = top_p

            if self.use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model(input_ids, attention_mask, **model_kwargs)
                    loss_dict = self.criterion(logits, soft_labels, true_lengths)

                self.scaler.scale(loss_dict["loss"]).backward()

                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(input_ids, attention_mask, **model_kwargs)
                loss_dict = self.criterion(logits, soft_labels, true_lengths)

                loss_dict["loss"].backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            self.scheduler.step()

            # Compute MAE
            with torch.no_grad():
                mae = torch.abs(loss_dict["pred_lengths"] - true_lengths).mean().item()

            total_loss += loss_dict["loss"].item()
            total_ce_loss += loss_dict["ce_loss"].item()
            total_mse_loss += loss_dict["mse_loss"].item()
            total_mae += mae
            num_batches += 1

            progress.set_postfix({
                "loss": f"{loss_dict['loss'].item():.4f}",
                "mae": f"{mae:.1f}"
            })

            self.global_step += 1

        return {
            "loss": total_loss / num_batches,
            "ce_loss": total_ce_loss / num_batches,
            "mse_loss": total_mse_loss / num_batches,
            "mae": total_mae / num_batches
        }

    @torch.no_grad()
    def validate(self) -> dict:
        """Run validation."""
        self.model.eval()
        self.val_metrics.reset()

        for batch in tqdm(self.val_loader, desc="Validation", leave=False):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            true_lengths = batch["true_length"].to(self.device)

            temperature = batch.get("temperature")
            top_k = batch.get("top_k")
            top_p = batch.get("top_p")

            if temperature is not None:
                temperature = temperature.to(self.device)
            if top_k is not None:
                top_k = top_k.to(self.device)
            if top_p is not None:
                top_p = top_p.to(self.device)

            # Build kwargs for model (only pass sampling params if using enhanced encoder)
            model_kwargs = {}
            if self.config.get("include_sampling_params", False):
                if temperature is not None:
                    model_kwargs["temperature"] = temperature
                if top_k is not None:
                    model_kwargs["top_k"] = top_k
                if top_p is not None:
                    model_kwargs["top_p"] = top_p

            if self.use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model(input_ids, attention_mask, **model_kwargs)
            else:
                logits = self.model(input_ids, attention_mask, **model_kwargs)

            self.val_metrics.update(logits, true_lengths)

        return self.val_metrics.compute()

    def train(
        self,
        epochs: int,
        save_dir: Path,
        early_stopping_patience: int = 5
    ) -> dict:
        """Full training loop."""
        save_dir.mkdir(parents=True, exist_ok=True)

        history = {
            "train": [],
            "val": [],
            "best_epoch": 0,
            "best_val_mae": float("inf")
        }

        patience_counter = 0

        for epoch in range(epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            logger.info(f"Epoch {epoch + 1} - Train: loss={train_metrics['loss']:.4f}, mae={train_metrics['mae']:.1f}")
            history["train"].append(train_metrics)

            # Validate
            val_metrics = self.validate()
            logger.info(f"Epoch {epoch + 1} - Val: mae={val_metrics['mae']:.1f}, rmse={val_metrics['rmse']:.1f}, bin_acc={val_metrics['bin_accuracy']:.3f}")
            history["val"].append(val_metrics)

            # Check for improvement
            if val_metrics["mae"] < self.best_val_mae:
                self.best_val_mae = val_metrics["mae"]
                history["best_epoch"] = epoch + 1
                history["best_val_mae"] = val_metrics["mae"]
                patience_counter = 0

                # Save best model
                self.save_checkpoint(save_dir / "best_model.pt")
                logger.info(f"New best model saved! MAE: {val_metrics['mae']:.1f}")
            else:
                patience_counter += 1

            # Early stopping
            if patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

            # Save periodic checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(save_dir / f"checkpoint_epoch_{epoch + 1}.pt")

        # Save final model
        self.save_checkpoint(save_dir / "final_model.pt")

        # Save history
        with open(save_dir / "training_history.json", "w") as f:
            json.dump(history, f, indent=2)

        return history

    def save_checkpoint(self, path: Path):
        """Save model checkpoint."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_val_mae": self.best_val_mae,
            "config": self.config
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: Path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_mae = checkpoint.get("best_val_mae", float("inf"))
        logger.info(f"Loaded checkpoint from {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train DistilBERT API encoder for length prediction"
    )

    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to training data (JSONL)"
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default=None,
        help="Path to validation data (JSONL). If not provided, splits from train."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints/api_encoder",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="distilbert-base-uncased",
        help="Encoder model name"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum input sequence length"
    )
    parser.add_argument(
        "--num-bins",
        type=int,
        default=20,
        help="Number of prediction bins"
    )
    parser.add_argument(
        "--include-sampling-params",
        action="store_true",
        help="Include sampling parameters (temperature, top_k, top_p)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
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
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Setup device
    device = setup_gpu()

    # Create binner
    binner = LengthBinner(
        num_bins=args.num_bins,
        min_length=1,
        max_length=8192,
        scale="log"
    )

    logger.info("Creating model...")

    # Create model
    model = APILengthPredictor(
        encoder_model=args.encoder,
        num_bins=args.num_bins,
        hidden_dims=[512, 256],
        include_sampling_params=args.include_sampling_params,
        device=device
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)

    # Load datasets
    logger.info(f"Loading training data from {args.data}...")

    full_dataset = APIEncoderDataset(
        data_path=args.data,
        tokenizer=tokenizer,
        binner=binner,
        max_length=args.max_length
    )

    if args.val_data:
        logger.info(f"Loading validation data from {args.val_data}...")
        val_dataset = APIEncoderDataset(
            data_path=args.val_data,
            tokenizer=tokenizer,
            binner=binner,
            max_length=args.max_length
        )
        train_dataset = full_dataset
    else:
        # Split training data
        train_size = int(0.9 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(
            full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed)
        )

    logger.info(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    # Create dataloaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4
    )
    val_loader = create_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )

    # Training config
    config = {
        "learning_rate": args.lr,
        "weight_decay": 0.01,
        "epochs": args.epochs,
        "lambda_weight": 0.95,
        "label_smoothing": 0.0,
        "use_amp": True,
        "encoder": args.encoder,
        "num_bins": args.num_bins,
        "max_length": args.max_length,
        "include_sampling_params": args.include_sampling_params
    }

    # Create output directory and save config
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)

    # Create trainer
    trainer = APIEncoderTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        binner=binner,
        config=config,
        device=device
    )

    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(Path(args.resume))

    # Train
    logger.info("Starting training...")
    logger.info(f"Config: {config}")

    history = trainer.train(
        epochs=args.epochs,
        save_dir=output_dir,
        early_stopping_patience=5
    )

    logger.info(f"Training complete!")
    logger.info(f"Best validation MAE: {history['best_val_mae']:.1f} (epoch {history['best_epoch']})")
    logger.info(f"Checkpoints saved to: {output_dir}")


if __name__ == "__main__":
    main()

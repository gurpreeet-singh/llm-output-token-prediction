"""
Training loop for LLM output length prediction.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
from typing import Dict, Optional, Callable, Any
from pathlib import Path
import json
from tqdm import tqdm
from loguru import logger

from src.data.bin_utils import LengthBinner
from src.training.losses import JointPredictionLoss
from src.training.metrics import PredictionMetrics, MetricTracker


class Trainer:
    """
    Trainer for length prediction models.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        binner: LengthBinner,
        config: Dict[str, Any],
        device: str = "cuda"
    ):
        """
        Initialize the trainer.

        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            binner: LengthBinner for metrics
            config: Training configuration
            device: Device to use
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.binner = binner
        self.config = config
        self.device = device

        # Setup loss function
        self.criterion = JointPredictionLoss(
            binner=binner,
            lambda_weight=config.get("lambda_weight", 0.95),
            label_smoothing=config.get("label_smoothing", 0.0)
        )

        # Setup optimizer
        self.optimizer = self._setup_optimizer()

        # Setup scheduler
        self.scheduler = self._setup_scheduler()

        # Setup metrics
        self.train_metrics = MetricTracker(["loss", "ce_loss", "mse_loss", "mae"])
        self.val_metrics = PredictionMetrics(binner)

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_mae = float("inf")

        # Enable mixed precision if configured
        self.use_amp = config.get("precision", "fp32") == "fp16"
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

    def _setup_optimizer(self) -> torch.optim.Optimizer:
        """Setup optimizer."""
        lr = self.config.get("learning_rate", 2e-5)
        weight_decay = self.config.get("weight_decay", 0.01)

        # Get trainable parameters
        if hasattr(self.model, "get_trainable_parameters"):
            params = self.model.get_trainable_parameters()
        else:
            params = self.model.parameters()

        return AdamW(params, lr=lr, weight_decay=weight_decay)

    def _setup_scheduler(self):
        """Setup learning rate scheduler."""
        scheduler_type = self.config.get("scheduler", "cosine")
        epochs = self.config.get("epochs", 10)
        steps_per_epoch = len(self.train_loader)
        total_steps = epochs * steps_per_epoch

        if scheduler_type == "onecycle":
            return OneCycleLR(
                self.optimizer,
                max_lr=self.config.get("learning_rate", 2e-5),
                total_steps=total_steps,
                pct_start=self.config.get("warmup_ratio", 0.1)
            )
        elif scheduler_type == "cosine":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps,
                eta_min=self.config.get("learning_rate", 2e-5) * 0.01
            )
        else:
            return None

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        self.train_metrics.reset()

        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch + 1}",
            leave=False
        )

        for batch in progress_bar:
            loss_dict = self.train_step(batch)

            # Update metrics
            batch_size = batch["input_ids"].size(0)
            self.train_metrics.update({
                "loss": loss_dict["loss"].item(),
                "ce_loss": loss_dict["ce_loss"].item(),
                "mse_loss": loss_dict["mse_loss"].item(),
            }, n=batch_size)

            # Update progress bar
            progress_bar.set_postfix({
                "loss": f"{loss_dict['loss'].item():.4f}",
                "mae": f"{loss_dict.get('mae', 0):.2f}"
            })

            self.global_step += 1

        return self.train_metrics.get_values()

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Execute one training step.

        Args:
            batch: Batch of data

        Returns:
            Dictionary of loss values
        """
        # Move to device
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        soft_labels = batch["soft_labels"].to(self.device)
        true_lengths = batch["true_length"].to(self.device)

        self.optimizer.zero_grad()

        if self.use_amp:
            with torch.cuda.amp.autocast():
                pred_logits = self.model(input_ids, attention_mask)
                loss_dict = self.criterion(pred_logits, soft_labels, true_lengths)

            self.scaler.scale(loss_dict["loss"]).backward()

            # Gradient clipping
            if self.config.get("max_grad_norm", 0) > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["max_grad_norm"]
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            pred_logits = self.model(input_ids, attention_mask)
            loss_dict = self.criterion(pred_logits, soft_labels, true_lengths)

            loss_dict["loss"].backward()

            if self.config.get("max_grad_norm", 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["max_grad_norm"]
                )

            self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        # Compute MAE for logging
        with torch.no_grad():
            mae = torch.abs(loss_dict["pred_lengths"] - true_lengths).mean()
            loss_dict["mae"] = mae

        return loss_dict

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Run validation.

        Returns:
            Dictionary of validation metrics
        """
        if self.val_loader is None:
            return {}

        self.model.eval()
        self.val_metrics.reset()

        for batch in tqdm(self.val_loader, desc="Validation", leave=False):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            true_lengths = batch["true_length"].to(self.device)

            if self.use_amp:
                with torch.cuda.amp.autocast():
                    pred_logits = self.model(input_ids, attention_mask)
            else:
                pred_logits = self.model(input_ids, attention_mask)

            self.val_metrics.update(pred_logits, true_lengths)

        return self.val_metrics.compute()

    def train(
        self,
        epochs: Optional[int] = None,
        save_dir: Optional[str] = None,
        early_stopping_patience: int = 5
    ) -> Dict[str, Any]:
        """
        Full training loop.

        Args:
            epochs: Number of epochs (overrides config)
            save_dir: Directory to save checkpoints
            early_stopping_patience: Epochs without improvement before stopping

        Returns:
            Training history
        """
        epochs = epochs or self.config.get("epochs", 10)
        save_dir = Path(save_dir) if save_dir else None

        if save_dir:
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
            logger.info(f"Epoch {epoch + 1} - Train: {train_metrics}")
            history["train"].append(train_metrics)

            # Validate
            val_metrics = self.validate()
            if val_metrics:
                logger.info(f"Epoch {epoch + 1} - Val: {val_metrics}")
                history["val"].append(val_metrics)

                # Check for improvement
                if val_metrics["mae"] < self.best_val_mae:
                    self.best_val_mae = val_metrics["mae"]
                    history["best_epoch"] = epoch + 1
                    history["best_val_mae"] = val_metrics["mae"]
                    patience_counter = 0

                    # Save best model
                    if save_dir:
                        self.save_checkpoint(save_dir / "best_model.pt")
                else:
                    patience_counter += 1

                # Early stopping
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

            # Save periodic checkpoint
            if save_dir and (epoch + 1) % self.config.get("save_every", 5) == 0:
                self.save_checkpoint(save_dir / f"checkpoint_epoch_{epoch + 1}.pt")

        # Save final model
        if save_dir:
            self.save_checkpoint(save_dir / "final_model.pt")
            with open(save_dir / "training_history.json", "w") as f:
                json.dump(history, f, indent=2)

        return history

    def save_checkpoint(self, path: Path):
        """Save model checkpoint."""
        # Get model state dict
        if hasattr(self.model, "prediction_head"):
            # For EGTP, only save prediction head
            state_dict = self.model.prediction_head.state_dict()
        else:
            state_dict = self.model.state_dict()

        checkpoint = {
            "model_state_dict": state_dict,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_val_mae": self.best_val_mae,
            "config": self.config
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: Path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        if hasattr(self.model, "prediction_head"):
            self.model.prediction_head.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint["model_state_dict"])

        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_mae = checkpoint.get("best_val_mae", float("inf"))

        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        logger.info(f"Loaded checkpoint from {path}")


class FeatureTrainer(Trainer):
    """
    Trainer for prediction head with precomputed features.

    More efficient when LLM features are cached.
    """

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Training step with precomputed features."""
        features = batch["features"].to(self.device)
        soft_labels = batch["soft_labels"].to(self.device)
        true_lengths = batch["true_length"].to(self.device)

        self.optimizer.zero_grad()

        pred_logits = self.model(features)
        loss_dict = self.criterion(pred_logits, soft_labels, true_lengths)

        loss_dict["loss"].backward()

        if self.config.get("max_grad_norm", 0) > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config["max_grad_norm"]
            )

        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        with torch.no_grad():
            mae = torch.abs(loss_dict["pred_lengths"] - true_lengths).mean()
            loss_dict["mae"] = mae

        return loss_dict

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validation with precomputed features."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        self.val_metrics.reset()

        for batch in tqdm(self.val_loader, desc="Validation", leave=False):
            features = batch["features"].to(self.device)
            true_lengths = batch["true_length"].to(self.device)

            pred_logits = self.model(features)
            self.val_metrics.update(pred_logits, true_lengths)

        return self.val_metrics.compute()

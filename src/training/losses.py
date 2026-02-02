"""
Loss functions for LLM output length prediction.

Based on the ICLR 2026 paper "Predicting LLM Output Length via Entropy-Guided Representations".
Joint loss: L = λ * CrossEntropy + (1 - λ) * MSE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

from src.data.bin_utils import LengthBinner, distribution_to_expected_length


class JointPredictionLoss(nn.Module):
    """
    Joint Cross-Entropy and MSE loss for length prediction.

    L = λ * CE(pred_dist, soft_labels) + (1 - λ) * MSE(expected_length, true_length)
    """

    def __init__(
        self,
        binner: LengthBinner,
        lambda_weight: float = 0.95,
        label_smoothing: float = 0.0,
        normalize_mse: bool = True
    ):
        """
        Initialize the joint loss.

        Args:
            binner: LengthBinner for converting distributions to lengths
            lambda_weight: Weight for CE loss (paper uses 0.95)
            label_smoothing: Label smoothing for CE loss
            normalize_mse: Whether to normalize MSE by max_length^2
        """
        super().__init__()
        self.binner = binner
        self.lambda_weight = lambda_weight
        self.label_smoothing = label_smoothing
        self.normalize_mse = normalize_mse

        # Normalization factor for MSE
        self.mse_norm = binner.max_length ** 2 if normalize_mse else 1.0

    def forward(
        self,
        pred_logits: torch.Tensor,
        soft_labels: torch.Tensor,
        true_lengths: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the joint loss.

        Args:
            pred_logits: Predicted logits [batch_size, num_bins]
            soft_labels: Soft label distributions [batch_size, num_bins]
            true_lengths: True output lengths [batch_size]

        Returns:
            Dictionary with 'loss', 'ce_loss', 'mse_loss'
        """
        # Cross-entropy loss with soft labels
        pred_log_probs = F.log_softmax(pred_logits, dim=-1)

        if self.label_smoothing > 0:
            # Apply label smoothing
            n_classes = soft_labels.size(-1)
            soft_labels = (1 - self.label_smoothing) * soft_labels + \
                         self.label_smoothing / n_classes

        ce_loss = -(soft_labels * pred_log_probs).sum(dim=-1).mean()

        # MSE loss on expected length
        pred_probs = F.softmax(pred_logits, dim=-1)
        pred_lengths = distribution_to_expected_length(pred_probs, self.binner)

        mse_loss = F.mse_loss(pred_lengths, true_lengths.float())
        if self.normalize_mse:
            mse_loss = mse_loss / self.mse_norm

        # Combined loss
        total_loss = self.lambda_weight * ce_loss + (1 - self.lambda_weight) * mse_loss

        return {
            'loss': total_loss,
            'ce_loss': ce_loss,
            'mse_loss': mse_loss,
            'pred_lengths': pred_lengths.detach()
        }


class SoftCrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss for soft labels (probability distributions).
    """

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(
        self,
        pred_logits: torch.Tensor,
        soft_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute soft cross-entropy loss.

        Args:
            pred_logits: Predicted logits [batch_size, num_bins]
            soft_labels: Soft label distributions [batch_size, num_bins]

        Returns:
            Scalar loss value
        """
        pred_log_probs = F.log_softmax(pred_logits, dim=-1)

        if self.label_smoothing > 0:
            n_classes = soft_labels.size(-1)
            soft_labels = (1 - self.label_smoothing) * soft_labels + \
                         self.label_smoothing / n_classes

        loss = -(soft_labels * pred_log_probs).sum(dim=-1).mean()
        return loss


class LengthMSELoss(nn.Module):
    """
    MSE loss on predicted length values.
    """

    def __init__(
        self,
        binner: LengthBinner,
        normalize: bool = True
    ):
        super().__init__()
        self.binner = binner
        self.normalize = normalize
        self.norm_factor = binner.max_length ** 2 if normalize else 1.0

    def forward(
        self,
        pred_logits: torch.Tensor,
        true_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute MSE loss on expected lengths.

        Args:
            pred_logits: Predicted logits [batch_size, num_bins]
            true_lengths: True output lengths [batch_size]

        Returns:
            Scalar loss value
        """
        pred_probs = F.softmax(pred_logits, dim=-1)
        pred_lengths = distribution_to_expected_length(pred_probs, self.binner)

        mse = F.mse_loss(pred_lengths, true_lengths.float())
        return mse / self.norm_factor


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance in bin distribution.

    Useful when certain length bins are underrepresented.
    """

    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None):
        """
        Args:
            gamma: Focusing parameter (higher = more focus on hard examples)
            alpha: Per-class weights [num_bins]
        """
        super().__init__()
        self.gamma = gamma
        self.register_buffer('alpha', alpha)

    def forward(
        self,
        pred_logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            pred_logits: Predicted logits [batch_size, num_bins]
            targets: Target bin indices [batch_size]

        Returns:
            Scalar loss value
        """
        probs = F.softmax(pred_logits, dim=-1)
        ce_loss = F.cross_entropy(pred_logits, targets, reduction='none')

        # Get probability of true class
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        # Focal weight
        focal_weight = (1 - p_t) ** self.gamma

        # Apply class weights if provided
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_weight = alpha_t * focal_weight

        loss = (focal_weight * ce_loss).mean()
        return loss


def create_loss_function(
    binner: LengthBinner,
    loss_type: str = "joint",
    lambda_weight: float = 0.95,
    label_smoothing: float = 0.0,
    **kwargs
) -> nn.Module:
    """
    Factory function to create loss functions.

    Args:
        binner: LengthBinner instance
        loss_type: "joint", "ce", "mse", or "focal"
        lambda_weight: Weight for CE in joint loss
        label_smoothing: Label smoothing factor

    Returns:
        Loss module
    """
    if loss_type == "joint":
        return JointPredictionLoss(
            binner=binner,
            lambda_weight=lambda_weight,
            label_smoothing=label_smoothing,
            **kwargs
        )
    elif loss_type == "ce":
        return SoftCrossEntropyLoss(label_smoothing=label_smoothing)
    elif loss_type == "mse":
        return LengthMSELoss(binner=binner, **kwargs)
    elif loss_type == "focal":
        return FocalLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

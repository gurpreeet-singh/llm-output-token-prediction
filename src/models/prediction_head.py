"""
Prediction head for LLM output length prediction.

Based on the ICLR 2026 paper "Predicting LLM Output Length via Entropy-Guided Representations".
Architecture: 2-layer MLP with soft-label output.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from src.data.bin_utils import LengthBinner, distribution_to_prediction


class PredictionHead(nn.Module):
    """
    MLP prediction head that outputs a distribution over length bins.

    Architecture from paper: input_dim -> 512 -> 256 -> num_bins
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [512, 256],
        num_bins: int = 20,
        dropout: float = 0.1,
        activation: str = "gelu"
    ):
        """
        Initialize the prediction head.

        Args:
            input_dim: Dimension of input features (LLM hidden size or encoder output)
            hidden_dims: List of hidden layer dimensions
            num_bins: Number of output bins (K in paper)
            dropout: Dropout probability
            activation: Activation function ("gelu" or "relu")
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_bins = num_bins

        # Build MLP layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU() if activation == "gelu" else nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        # Output layer (no activation - logits for softmax)
        layers.append(nn.Linear(prev_dim, num_bins))

        self.mlp = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier/Glorot initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            Logits over bins [batch_size, num_bins]
        """
        return self.mlp(x)

    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability distribution over bins.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            Probability distribution [batch_size, num_bins]
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def predict_length(
        self,
        x: torch.Tensor,
        binner: LengthBinner,
        method: str = "expected"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict length and confidence.

        Args:
            x: Input features [batch_size, input_dim]
            binner: LengthBinner for converting to lengths
            method: "expected" or "argmax"

        Returns:
            Tuple of (predicted_lengths, confidences)
        """
        probs = self.predict_probs(x)
        return distribution_to_prediction(probs, binner, method)


class MultiScalePredictionHead(nn.Module):
    """
    Prediction head with multiple resolution outputs.

    Predicts at coarse (fewer bins) and fine (more bins) granularity
    for improved calibration.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [512, 256],
        num_bins_coarse: int = 5,
        num_bins_fine: int = 20,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_bins_coarse = num_bins_coarse
        self.num_bins_fine = num_bins_fine

        # Shared backbone
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims[:-1]:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)

        # Separate heads for coarse and fine predictions
        final_hidden = hidden_dims[-1] if hidden_dims else input_dim

        self.coarse_head = nn.Sequential(
            nn.Linear(prev_dim, final_hidden),
            nn.LayerNorm(final_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(final_hidden, num_bins_coarse)
        )

        self.fine_head = nn.Sequential(
            nn.Linear(prev_dim, final_hidden),
            nn.LayerNorm(final_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(final_hidden, num_bins_fine)
        )

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            Tuple of (coarse_logits, fine_logits)
        """
        features = self.backbone(x)
        coarse_logits = self.coarse_head(features)
        fine_logits = self.fine_head(features)
        return coarse_logits, fine_logits


class TemperatureScaledHead(nn.Module):
    """
    Prediction head with learnable temperature scaling for calibration.
    """

    def __init__(
        self,
        base_head: PredictionHead,
        initial_temperature: float = 1.0
    ):
        super().__init__()
        self.base_head = base_head
        self.temperature = nn.Parameter(torch.tensor(initial_temperature))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Get temperature-scaled logits."""
        logits = self.base_head(x)
        return logits / self.temperature

    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Get calibrated probabilities."""
        scaled_logits = self.forward(x)
        return F.softmax(scaled_logits, dim=-1)


class EnsemblePredictionHead(nn.Module):
    """
    Ensemble of prediction heads for uncertainty estimation.
    """

    def __init__(
        self,
        input_dim: int,
        num_heads: int = 5,
        hidden_dims: List[int] = [512, 256],
        num_bins: int = 20,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_heads = num_heads

        self.heads = nn.ModuleList([
            PredictionHead(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                num_bins=num_bins,
                dropout=dropout
            )
            for _ in range(num_heads)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get averaged logits from all heads.

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            Averaged logits [batch_size, num_bins]
        """
        all_logits = torch.stack([head(x) for head in self.heads], dim=0)
        return all_logits.mean(dim=0)

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        binner: LengthBinner
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict with uncertainty estimation.

        Args:
            x: Input features [batch_size, input_dim]
            binner: LengthBinner for converting to lengths

        Returns:
            Tuple of (mean_prediction, std_prediction, confidences)
        """
        all_probs = torch.stack(
            [F.softmax(head(x), dim=-1) for head in self.heads],
            dim=0
        )  # [num_heads, batch_size, num_bins]

        # Get predictions from each head
        bin_centers = torch.from_numpy(binner.bin_centers).to(x.device)
        all_predictions = (all_probs * bin_centers).sum(dim=-1)  # [num_heads, batch_size]

        mean_pred = all_predictions.mean(dim=0)
        std_pred = all_predictions.std(dim=0)

        # Confidence from ensemble agreement
        mean_probs = all_probs.mean(dim=0)
        entropy = -(mean_probs * (mean_probs + 1e-10).log()).sum(dim=-1)
        max_entropy = torch.log(torch.tensor(binner.num_bins, device=x.device).float())
        confidences = 1.0 - (entropy / max_entropy)

        return mean_pred, std_pred, confidences

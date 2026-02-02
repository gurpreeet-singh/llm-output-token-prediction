"""
Binning utilities for discretizing output length space and generating soft labels.

Based on the ICLR 2026 paper "Predicting LLM Output Length via Entropy-Guided Representations".
"""

import numpy as np
import torch
from typing import Tuple, List, Optional


class LengthBinner:
    """
    Discretizes the output length space into K bins for classification.

    Supports both linear and logarithmic scaling for bin boundaries.
    """

    def __init__(
        self,
        num_bins: int = 20,
        min_length: int = 1,
        max_length: int = 8192,
        scale: str = "log"
    ):
        """
        Initialize the length binner.

        Args:
            num_bins: Number of bins (K in the paper)
            min_length: Minimum output length
            max_length: Maximum output length
            scale: "linear" or "log" for bin boundary computation
        """
        self.num_bins = num_bins
        self.min_length = min_length
        self.max_length = max_length
        self.scale = scale

        self.bin_edges = self._compute_bin_edges()
        self.bin_centers = self._compute_bin_centers()

    def _compute_bin_edges(self) -> np.ndarray:
        """Compute bin edges based on scaling method."""
        if self.scale == "log":
            # Logarithmic scaling for better resolution at lower lengths
            log_min = np.log1p(self.min_length)
            log_max = np.log1p(self.max_length)
            log_edges = np.linspace(log_min, log_max, self.num_bins + 1)
            edges = np.expm1(log_edges)
        else:
            # Linear scaling
            edges = np.linspace(self.min_length, self.max_length, self.num_bins + 1)

        return edges.astype(np.float32)

    def _compute_bin_centers(self) -> np.ndarray:
        """Compute the center value of each bin."""
        centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2
        return centers.astype(np.float32)

    def length_to_bin(self, length: int) -> int:
        """
        Convert a length value to its corresponding bin index.

        Args:
            length: Output length in tokens

        Returns:
            Bin index (0 to num_bins - 1)
        """
        length = np.clip(length, self.min_length, self.max_length)
        bin_idx = np.searchsorted(self.bin_edges[1:], length, side='right')
        return int(np.clip(bin_idx, 0, self.num_bins - 1))

    def bin_to_length(self, bin_idx: int) -> float:
        """
        Convert a bin index to its center length value.

        Args:
            bin_idx: Bin index

        Returns:
            Center length of the bin
        """
        bin_idx = np.clip(bin_idx, 0, self.num_bins - 1)
        return float(self.bin_centers[bin_idx])

    def lengths_to_bins(self, lengths: np.ndarray) -> np.ndarray:
        """Batch conversion of lengths to bins."""
        lengths = np.clip(lengths, self.min_length, self.max_length)
        bin_indices = np.searchsorted(self.bin_edges[1:], lengths, side='right')
        return np.clip(bin_indices, 0, self.num_bins - 1)

    def get_bin_range(self, bin_idx: int) -> Tuple[float, float]:
        """Get the (min, max) range for a bin."""
        bin_idx = np.clip(bin_idx, 0, self.num_bins - 1)
        return float(self.bin_edges[bin_idx]), float(self.bin_edges[bin_idx + 1])


def generate_soft_labels(
    length: int,
    binner: LengthBinner,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Generate soft labels for a given output length.

    From the paper: p_j = exp(-|j - i|) / Σ exp(-|k - i|)
    where i is the true bin index and j iterates over all bins.

    Args:
        length: True output length
        binner: LengthBinner instance
        temperature: Temperature for softmax (lower = sharper distribution)

    Returns:
        Soft label distribution over bins [num_bins]
    """
    true_bin = binner.length_to_bin(length)

    # Compute distances from true bin
    bin_indices = np.arange(binner.num_bins)
    distances = np.abs(bin_indices - true_bin)

    # Apply exponential decay and normalize
    logits = -distances / temperature
    soft_labels = torch.softmax(torch.from_numpy(logits).float(), dim=0)

    return soft_labels


def generate_soft_labels_batch(
    lengths: np.ndarray,
    binner: LengthBinner,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Generate soft labels for a batch of lengths.

    Args:
        lengths: Array of output lengths [batch_size]
        binner: LengthBinner instance
        temperature: Temperature for softmax

    Returns:
        Soft label distributions [batch_size, num_bins]
    """
    batch_size = len(lengths)
    true_bins = binner.lengths_to_bins(lengths)

    # Create bin indices matrix
    bin_indices = np.arange(binner.num_bins)[np.newaxis, :]  # [1, num_bins]
    true_bins_expanded = true_bins[:, np.newaxis]  # [batch_size, 1]

    # Compute distances
    distances = np.abs(bin_indices - true_bins_expanded)  # [batch_size, num_bins]

    # Apply exponential decay and normalize
    logits = -distances / temperature
    soft_labels = torch.softmax(torch.from_numpy(logits).float(), dim=1)

    return soft_labels


def distribution_to_expected_length(
    distribution: torch.Tensor,
    binner: LengthBinner
) -> torch.Tensor:
    """
    Convert a probability distribution over bins to expected length.

    Args:
        distribution: Probability distribution [batch_size, num_bins] or [num_bins]
        binner: LengthBinner instance

    Returns:
        Expected lengths [batch_size] or scalar
    """
    bin_centers = torch.from_numpy(binner.bin_centers).to(distribution.device)

    if distribution.dim() == 1:
        return (distribution * bin_centers).sum()
    else:
        return (distribution * bin_centers).sum(dim=1)


def distribution_to_prediction(
    distribution: torch.Tensor,
    binner: LengthBinner,
    method: str = "expected"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert distribution to point prediction and confidence.

    Args:
        distribution: Probability distribution [batch_size, num_bins]
        binner: LengthBinner instance
        method: "expected" for weighted average, "argmax" for mode

    Returns:
        Tuple of (predicted_lengths, confidences)
    """
    if method == "argmax":
        max_probs, max_indices = distribution.max(dim=-1)
        bin_centers = torch.from_numpy(binner.bin_centers).to(distribution.device)
        predicted_lengths = bin_centers[max_indices]
        confidences = max_probs
    else:  # expected
        predicted_lengths = distribution_to_expected_length(distribution, binner)
        # Confidence based on distribution entropy (lower entropy = higher confidence)
        entropy = -(distribution * (distribution + 1e-10).log()).sum(dim=-1)
        max_entropy = np.log(binner.num_bins)
        confidences = 1.0 - (entropy / max_entropy)

    return predicted_lengths, confidences


def get_confidence_interval(
    distribution: torch.Tensor,
    binner: LengthBinner,
    confidence_level: float = 0.9
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute confidence interval from bin distribution.

    Args:
        distribution: Probability distribution [batch_size, num_bins]
        binner: LengthBinner instance
        confidence_level: Probability mass to capture (e.g., 0.9 for 90%)

    Returns:
        Tuple of (lower_bounds, upper_bounds)
    """
    bin_edges = torch.from_numpy(binner.bin_edges).to(distribution.device)

    # Compute cumulative distribution
    cdf = distribution.cumsum(dim=-1)

    # Find lower and upper bounds
    alpha = (1 - confidence_level) / 2

    # Lower bound: first bin where CDF >= alpha
    lower_mask = cdf >= alpha
    lower_indices = lower_mask.float().argmax(dim=-1)

    # Upper bound: first bin where CDF >= 1 - alpha
    upper_mask = cdf >= (1 - alpha)
    upper_indices = upper_mask.float().argmax(dim=-1)

    # Get corresponding length values
    lower_bounds = bin_edges[lower_indices]
    upper_bounds = bin_edges[upper_indices + 1]

    return lower_bounds, upper_bounds

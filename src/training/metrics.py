"""
Evaluation metrics for LLM output length prediction.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from src.data.bin_utils import LengthBinner, distribution_to_expected_length


class PredictionMetrics:
    """
    Computes evaluation metrics for length prediction.
    """

    def __init__(self, binner: LengthBinner):
        """
        Initialize metrics calculator.

        Args:
            binner: LengthBinner for converting distributions to lengths
        """
        self.binner = binner
        self.reset()

    def reset(self):
        """Reset accumulated metrics."""
        self.predictions = []
        self.targets = []
        self.pred_distributions = []
        self.bin_predictions = []
        self.bin_targets = []

    def update(
        self,
        pred_logits: torch.Tensor,
        true_lengths: torch.Tensor,
        pred_probs: Optional[torch.Tensor] = None
    ):
        """
        Update metrics with a batch of predictions.

        Args:
            pred_logits: Predicted logits [batch_size, num_bins]
            true_lengths: True lengths [batch_size]
            pred_probs: Optional precomputed probabilities
        """
        if pred_probs is None:
            pred_probs = torch.softmax(pred_logits, dim=-1)

        # Get predicted lengths
        pred_lengths = distribution_to_expected_length(pred_probs, self.binner)

        # Get bin predictions and targets
        bin_preds = pred_logits.argmax(dim=-1)
        bin_targets = torch.tensor([
            self.binner.length_to_bin(int(l.item()))
            for l in true_lengths
        ], device=pred_logits.device)

        # Store for later computation
        self.predictions.extend(pred_lengths.cpu().tolist())
        self.targets.extend(true_lengths.cpu().tolist())
        self.pred_distributions.append(pred_probs.cpu())
        self.bin_predictions.extend(bin_preds.cpu().tolist())
        self.bin_targets.extend(bin_targets.cpu().tolist())

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics.

        Returns:
            Dictionary of metric values
        """
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        bin_preds = np.array(self.bin_predictions)
        bin_targets = np.array(self.bin_targets)

        metrics = {}

        # MAE (Mean Absolute Error)
        metrics["mae"] = float(np.mean(np.abs(predictions - targets)))

        # RMSE (Root Mean Squared Error)
        metrics["rmse"] = float(np.sqrt(np.mean((predictions - targets) ** 2)))

        # MAPE (Mean Absolute Percentage Error)
        # Avoid division by zero
        nonzero_mask = targets > 0
        if nonzero_mask.sum() > 0:
            mape = np.mean(np.abs(predictions[nonzero_mask] - targets[nonzero_mask])
                          / targets[nonzero_mask]) * 100
            metrics["mape"] = float(mape)
        else:
            metrics["mape"] = 0.0

        # Bin accuracy (exact match)
        metrics["bin_accuracy"] = float(np.mean(bin_preds == bin_targets))

        # Bin accuracy within 1 (adjacent bins)
        metrics["bin_accuracy_within_1"] = float(
            np.mean(np.abs(bin_preds - bin_targets) <= 1)
        )

        # Bin accuracy within 2
        metrics["bin_accuracy_within_2"] = float(
            np.mean(np.abs(bin_preds - bin_targets) <= 2)
        )

        # Relative error statistics
        relative_errors = np.abs(predictions - targets) / np.maximum(targets, 1)
        metrics["median_relative_error"] = float(np.median(relative_errors))
        metrics["p90_relative_error"] = float(np.percentile(relative_errors, 90))

        # Underestimate/overestimate ratio
        metrics["underestimate_ratio"] = float(np.mean(predictions < targets))
        metrics["overestimate_ratio"] = float(np.mean(predictions > targets))

        # Mean bias (signed error)
        metrics["mean_bias"] = float(np.mean(predictions - targets))

        return metrics

    def compute_by_length_range(
        self,
        ranges: List[Tuple[int, int]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute metrics broken down by length ranges.

        Args:
            ranges: List of (min, max) tuples for ranges

        Returns:
            Dictionary mapping range names to metric dicts
        """
        if ranges is None:
            ranges = [
                (0, 50),
                (50, 100),
                (100, 200),
                (200, 500),
                (500, 1000),
                (1000, float('inf'))
            ]

        predictions = np.array(self.predictions)
        targets = np.array(self.targets)

        results = {}

        for min_len, max_len in ranges:
            mask = (targets >= min_len) & (targets < max_len)
            if mask.sum() == 0:
                continue

            range_preds = predictions[mask]
            range_targets = targets[mask]

            range_name = f"{min_len}-{max_len if max_len != float('inf') else 'inf'}"
            results[range_name] = {
                "mae": float(np.mean(np.abs(range_preds - range_targets))),
                "rmse": float(np.sqrt(np.mean((range_preds - range_targets) ** 2))),
                "count": int(mask.sum())
            }

        return results


def compute_mae(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute Mean Absolute Error.

    Args:
        predictions: Predicted lengths [batch_size]
        targets: True lengths [batch_size]

    Returns:
        Scalar MAE value
    """
    return torch.abs(predictions - targets).mean()


def compute_rmse(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute Root Mean Squared Error.

    Args:
        predictions: Predicted lengths [batch_size]
        targets: True lengths [batch_size]

    Returns:
        Scalar RMSE value
    """
    return torch.sqrt(torch.mean((predictions - targets) ** 2))


def compute_bin_accuracy(
    pred_logits: torch.Tensor,
    true_lengths: torch.Tensor,
    binner: LengthBinner,
    tolerance: int = 0
) -> torch.Tensor:
    """
    Compute bin classification accuracy.

    Args:
        pred_logits: Predicted logits [batch_size, num_bins]
        true_lengths: True lengths [batch_size]
        binner: LengthBinner for getting true bins
        tolerance: How many adjacent bins to count as correct

    Returns:
        Scalar accuracy value
    """
    pred_bins = pred_logits.argmax(dim=-1)
    true_bins = torch.tensor([
        binner.length_to_bin(int(l.item()))
        for l in true_lengths
    ], device=pred_logits.device)

    if tolerance == 0:
        correct = (pred_bins == true_bins).float()
    else:
        correct = (torch.abs(pred_bins - true_bins) <= tolerance).float()

    return correct.mean()


def compute_calibration_error(
    pred_probs: torch.Tensor,
    true_lengths: torch.Tensor,
    binner: LengthBinner,
    num_bins: int = 10
) -> float:
    """
    Compute Expected Calibration Error (ECE).

    Args:
        pred_probs: Predicted probabilities [batch_size, num_classes]
        true_lengths: True lengths [batch_size]
        binner: LengthBinner for getting true bins
        num_bins: Number of confidence bins for ECE

    Returns:
        ECE value
    """
    # Get confidence and predictions
    confidences, pred_bins = pred_probs.max(dim=-1)
    true_bins = torch.tensor([
        binner.length_to_bin(int(l.item()))
        for l in true_lengths
    ], device=pred_probs.device)

    accuracies = (pred_bins == true_bins).float()

    # Bin by confidence
    bin_boundaries = torch.linspace(0, 1, num_bins + 1, device=pred_probs.device)
    ece = 0.0
    total_samples = len(confidences)

    for i in range(num_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.float().sum() / total_samples

        if prop_in_bin > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += torch.abs(avg_accuracy - avg_confidence) * prop_in_bin

    return float(ece)


class RunningAverageMetric:
    """
    Tracks running average of a metric during training.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset the running average."""
        self._sum = 0.0
        self._count = 0

    def update(self, value: float, n: int = 1):
        """
        Update with new value(s).

        Args:
            value: Metric value
            n: Number of samples (for batch average)
        """
        self._sum += value * n
        self._count += n

    @property
    def value(self) -> float:
        """Get current average."""
        if self._count == 0:
            return 0.0
        return self._sum / self._count


class MetricTracker:
    """
    Tracks multiple metrics during training.
    """

    def __init__(self, metrics: List[str]):
        """
        Initialize tracker with metric names.

        Args:
            metrics: List of metric names to track
        """
        self.metrics = {name: RunningAverageMetric() for name in metrics}

    def reset(self):
        """Reset all metrics."""
        for metric in self.metrics.values():
            metric.reset()

    def update(self, values: Dict[str, float], n: int = 1):
        """
        Update metrics with new values.

        Args:
            values: Dictionary of metric values
            n: Number of samples
        """
        for name, value in values.items():
            if name in self.metrics:
                self.metrics[name].update(value, n)

    def get_values(self) -> Dict[str, float]:
        """Get current values of all metrics."""
        return {name: metric.value for name, metric in self.metrics.items()}

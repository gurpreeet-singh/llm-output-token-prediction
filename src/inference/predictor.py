"""
Unified inference wrapper for length prediction using EGTP.

Default model: Llama-3-8B-Instruct
Alternative: Qwen2.5-7B-Instruct
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Union
from pathlib import Path

from src.data.bin_utils import (
    LengthBinner,
    distribution_to_prediction,
    get_confidence_interval
)
from src.models.egtp import EGTP, create_egtp_model, DEFAULT_MODEL, ALTERNATIVE_MODEL
from src.utils.gpu_utils import setup_gpu_optimizations, get_recommended_dtype


class LengthPredictor:
    """
    Unified interface for EGTP-based length prediction.

    Uses Llama-3-8B-Instruct by default, Qwen2.5-7B-Instruct as alternative.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        num_bins: int = 20,
        min_length: int = 1,
        max_length: int = 8192,
        bin_scale: str = "log",
        device: str = "cuda",
        compile_model: bool = True
    ):
        """
        Initialize the EGTP predictor.

        Args:
            model_name: HuggingFace model ID (default: Llama-3-8B-Instruct)
            checkpoint_path: Path to trained prediction head weights
            num_bins: Number of prediction bins
            min_length: Minimum output length
            max_length: Maximum output length
            bin_scale: "linear" or "log"
            device: Device to use
            compile_model: Whether to compile with torch.compile
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_name = model_name or DEFAULT_MODEL

        # Setup GPU optimizations
        if torch.cuda.is_available():
            setup_gpu_optimizations()

        # Initialize binner
        self.binner = LengthBinner(
            num_bins=num_bins,
            min_length=min_length,
            max_length=max_length,
            scale=bin_scale
        )

        # Initialize EGTP model
        self.model = create_egtp_model(
            model_name=self.model_name,
            num_bins=num_bins,
            device=self.device,
            compile_model=compile_model
        )

        # Load checkpoint if provided
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)

        self.model.eval()

    def load_checkpoint(self, path: Union[str, Path]):
        """Load prediction head weights from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        self.model.prediction_head.load_state_dict(state_dict)

    @torch.no_grad()
    def predict(
        self,
        texts: Union[str, List[str]],
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        return_distribution: bool = False,
        prediction_method: str = "expected"
    ) -> Dict[str, torch.Tensor]:
        """
        Predict output length for given text(s).

        Args:
            texts: Input text or list of texts
            temperature: Sampling temperature (affects confidence)
            top_k: Top-k sampling parameter
            top_p: Top-p sampling parameter
            return_distribution: Whether to return full bin distribution
            prediction_method: "expected" or "argmax"

        Returns:
            Dictionary with predictions
        """
        if isinstance(texts, str):
            texts = [texts]
            single_input = True
        else:
            single_input = False

        # Run EGTP prediction
        result = self.model.predict(
            texts=texts,
            binner=self.binner,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )

        # Get predictions and confidence
        if prediction_method == "argmax":
            probs = result["bin_distribution"]
            max_probs, max_indices = probs.max(dim=-1)
            bin_centers = torch.from_numpy(
                self.binner.bin_centers
            ).to(probs.device)
            predicted_lengths = bin_centers[max_indices]
            confidences = max_probs
        else:
            predicted_lengths = result["predicted_tokens"]
            confidences = result["confidence"]

        output = {
            "predicted_tokens": predicted_lengths,
            "confidence": confidences
        }

        if return_distribution:
            output["bin_distribution"] = result["bin_distribution"]

        # Squeeze if single input
        if single_input:
            output = {k: v.squeeze(0) for k, v in output.items()}

        return output

    @torch.no_grad()
    def predict_with_interval(
        self,
        texts: Union[str, List[str]],
        confidence_level: float = 0.9,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Predict with confidence interval.

        Args:
            texts: Input text(s)
            confidence_level: Confidence level for interval
            **kwargs: Additional arguments for predict()

        Returns:
            Dictionary with predictions and intervals
        """
        result = self.predict(texts, return_distribution=True, **kwargs)

        # Get confidence interval
        lower, upper = get_confidence_interval(
            result["bin_distribution"],
            self.binner,
            confidence_level
        )

        result["lower_bound"] = lower
        result["upper_bound"] = upper
        result["confidence_level"] = confidence_level

        return result

    def estimate_cost(
        self,
        text: str,
        model: str,
        pricing: Dict[str, Dict[str, float]],
        tokenizer=None,
        **kwargs
    ) -> Dict[str, float]:
        """
        Estimate API cost for a prompt.

        Args:
            text: Input prompt
            model: Target model name
            pricing: Pricing dictionary {model: {input: price, output: price}}
            tokenizer: Tokenizer for counting input tokens
            **kwargs: Additional prediction arguments

        Returns:
            Cost estimation dictionary
        """
        # Get prediction
        result = self.predict(text, **kwargs)
        predicted_output = int(result["predicted_tokens"].item())

        # Count input tokens
        if tokenizer is not None:
            input_tokens = len(tokenizer.encode(text))
        else:
            # Use the model's tokenizer
            input_tokens = len(self.model.tokenizer.encode(text))

        # Get pricing
        model_pricing = pricing.get(model, {"input": 0.0, "output": 0.0})
        input_price = model_pricing.get("input", 0.0)
        output_price = model_pricing.get("output", 0.0)

        # Calculate costs
        input_cost = (input_tokens / 1000) * input_price
        output_cost = (predicted_output / 1000) * output_price
        total_cost = input_cost + output_cost

        return {
            "input_tokens": input_tokens,
            "predicted_output_tokens": predicted_output,
            "input_cost": input_cost,
            "output_cost": output_cost,
            "total_cost": total_cost,
            "confidence": float(result["confidence"].item())
        }

    @torch.no_grad()
    def batch_predict(
        self,
        texts: List[str],
        batch_size: int = 4,
        **kwargs
    ) -> Dict[str, List]:
        """
        Predict for large list of texts in batches.

        Args:
            texts: List of input texts
            batch_size: Batch size for processing (default 4 for L4 GPU)
            **kwargs: Additional prediction arguments

        Returns:
            Dictionary with batched predictions
        """
        all_predictions = []
        all_confidences = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            result = self.predict(batch_texts, **kwargs)

            all_predictions.extend(result["predicted_tokens"].tolist())
            all_confidences.extend(result["confidence"].tolist())

        return {
            "predicted_tokens": all_predictions,
            "confidence": all_confidences
        }


def load_predictor(
    checkpoint_path: str,
    model_name: Optional[str] = None,
    device: str = "cuda"
) -> LengthPredictor:
    """
    Load a trained predictor from checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint
        model_name: Model name (default: Llama-3-8B-Instruct)
        device: Device to use

    Returns:
        Initialized LengthPredictor
    """
    # Load checkpoint to get config
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {})

    predictor = LengthPredictor(
        model_name=model_name or config.get("model_name", DEFAULT_MODEL),
        checkpoint_path=checkpoint_path,
        num_bins=config.get("num_bins", 20),
        device=device
    )

    return predictor

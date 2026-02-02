"""
EGTP (Entropy-Guided Token Pooling) for static length prediction.

Based on the ICLR 2026 paper "Predicting LLM Output Length via Entropy-Guided Representations".
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Union
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from src.models.prediction_head import PredictionHead
from src.data.bin_utils import LengthBinner, distribution_to_prediction


class EntropyComputer(nn.Module):
    """
    Computes token-level entropy from LLM logits.

    H_i = -Σ P(v|x<i) log P(v|x<i)
    """

    def __init__(self, vocab_size: Optional[int] = None):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(
        self,
        logits: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute entropy for each token position.

        Args:
            logits: Model logits [batch_size, seq_len, vocab_size]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            Token entropies [batch_size, seq_len]
        """
        # Convert to probabilities
        probs = F.softmax(logits, dim=-1)

        # Compute entropy: H = -sum(p * log(p))
        # Add small epsilon for numerical stability
        log_probs = torch.log(probs + 1e-10)
        entropy = -(probs * log_probs).sum(dim=-1)

        # Mask padded positions
        if attention_mask is not None:
            entropy = entropy * attention_mask

        return entropy


class EntropyGuidedPooling(nn.Module):
    """
    Entropy-guided pooling of hidden states.

    w_i = softmax(H_i)
    h = Σ w_i * h_i
    """

    def __init__(self, temperature: float = 1.0):
        """
        Args:
            temperature: Temperature for softmax over entropies
        """
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        hidden_states: torch.Tensor,
        entropies: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Pool hidden states using entropy-based weights.

        Args:
            hidden_states: Hidden states [batch_size, seq_len, hidden_size]
            entropies: Token entropies [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            Pooled representation [batch_size, hidden_size]
        """
        # Scale entropies by temperature
        scaled_entropies = entropies / self.temperature

        # Mask padded positions with large negative value
        if attention_mask is not None:
            scaled_entropies = scaled_entropies.masked_fill(
                attention_mask == 0,
                float('-inf')
            )

        # Compute attention weights
        weights = F.softmax(scaled_entropies, dim=-1)  # [batch_size, seq_len]

        # Weighted sum of hidden states
        weights = weights.unsqueeze(-1)  # [batch_size, seq_len, 1]
        pooled = (hidden_states * weights).sum(dim=1)  # [batch_size, hidden_size]

        return pooled


class EGTP(nn.Module):
    """
    Entropy-Guided Token Pooling for static length prediction.

    Uses LLM's hidden states from prefill phase with entropy-weighted pooling.
    """

    def __init__(
        self,
        model_name: str,
        num_bins: int = 20,
        hidden_dims: list = [512, 256],
        dropout: float = 0.1,
        pooling_temperature: float = 1.0,
        use_last_layer: bool = True,
        layer_index: int = -1,
        device: str = "cuda",
        load_in_8bit: bool = False,
        load_in_4bit: bool = False
    ):
        """
        Initialize EGTP model.

        Args:
            model_name: HuggingFace model name
            num_bins: Number of prediction bins
            hidden_dims: Hidden dimensions for prediction head
            dropout: Dropout rate
            pooling_temperature: Temperature for entropy pooling
            use_last_layer: Whether to use last layer hidden states
            layer_index: Which layer to use (-1 for last)
            device: Device to load model on
            load_in_8bit: Whether to load model in 8-bit precision
            load_in_4bit: Whether to load model in 4-bit precision
        """
        super().__init__()

        self.model_name = model_name
        self.num_bins = num_bins
        self.use_last_layer = use_last_layer
        self.layer_index = layer_index
        self.device = device

        # Load LLM
        self.llm = self._load_llm(model_name, load_in_8bit, load_in_4bit)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Get hidden size from model config
        hidden_size = self.llm.config.hidden_size

        # Initialize components
        self.entropy_computer = EntropyComputer()
        self.pooling = EntropyGuidedPooling(temperature=pooling_temperature)
        self.prediction_head = PredictionHead(
            input_dim=hidden_size,
            hidden_dims=hidden_dims,
            num_bins=num_bins,
            dropout=dropout
        )

        # Freeze LLM parameters
        for param in self.llm.parameters():
            param.requires_grad = False

    def _load_llm(
        self,
        model_name: str,
        load_in_8bit: bool,
        load_in_4bit: bool
    ) -> PreTrainedModel:
        """Load the LLM with appropriate settings."""
        kwargs = {
            "output_hidden_states": True,
            "torch_dtype": torch.float16,
        }

        if load_in_8bit:
            kwargs["load_in_8bit"] = True
        elif load_in_4bit:
            kwargs["load_in_4bit"] = True
        else:
            kwargs["device_map"] = self.device

        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        return model

    def get_hidden_states_and_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get hidden states and logits from LLM.

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            Tuple of (hidden_states, logits)
        """
        with torch.no_grad():
            outputs = self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True
            )

        # Get hidden states from specified layer
        if self.use_last_layer:
            hidden_states = outputs.hidden_states[self.layer_index]
        else:
            # Average across layers
            hidden_states = torch.stack(outputs.hidden_states, dim=0).mean(dim=0)

        return hidden_states, outputs.logits

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass for EGTP.

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            Logits over bins [batch_size, num_bins]
        """
        # Get hidden states and logits
        hidden_states, logits = self.get_hidden_states_and_logits(
            input_ids, attention_mask
        )

        # Compute token entropies
        entropies = self.entropy_computer(logits, attention_mask)

        # Entropy-guided pooling
        pooled = self.pooling(hidden_states, entropies, attention_mask)

        # Predict length distribution
        pred_logits = self.prediction_head(pooled)

        return pred_logits

    def predict(
        self,
        texts: Union[str, list],
        binner: LengthBinner,
        method: str = "expected",
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Predict output length for text input.

        Args:
            texts: Input text or list of texts
            binner: LengthBinner for converting to lengths
            method: Prediction method ("expected" or "argmax")
            temperature: Sampling temperature (for confidence adjustment)
            top_k: Top-k parameter (currently unused, for API compatibility)
            top_p: Top-p parameter (currently unused, for API compatibility)

        Returns:
            Dictionary with predictions and metadata
        """
        if isinstance(texts, str):
            texts = [texts]

        # Tokenize
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.llm.config.max_position_embeddings
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        # Forward pass
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask)
            probs = F.softmax(logits, dim=-1)

        # Get predictions
        pred_lengths, confidences = distribution_to_prediction(probs, binner, method)

        # Adjust confidence based on temperature (higher temp = lower confidence)
        if temperature > 1.0:
            confidence_factor = 1.0 / temperature
            confidences = confidences * confidence_factor

        return {
            "predicted_tokens": pred_lengths,
            "confidence": confidences,
            "bin_distribution": probs
        }

    def get_trainable_parameters(self):
        """Get only the trainable parameters (prediction head)."""
        return self.prediction_head.parameters()


class EGTPWithFeatureCache(EGTP):
    """
    EGTP variant that caches hidden states for faster training.

    Useful when training only the prediction head on precomputed features.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._feature_cache = {}

    def cache_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_key: str
    ) -> torch.Tensor:
        """
        Compute and cache pooled features.

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            cache_key: Key for caching

        Returns:
            Pooled features [batch_size, hidden_size]
        """
        if cache_key in self._feature_cache:
            return self._feature_cache[cache_key]

        hidden_states, logits = self.get_hidden_states_and_logits(
            input_ids, attention_mask
        )
        entropies = self.entropy_computer(logits, attention_mask)
        pooled = self.pooling(hidden_states, entropies, attention_mask)

        self._feature_cache[cache_key] = pooled.cpu()
        return pooled

    def forward_from_cache(self, cache_key: str) -> torch.Tensor:
        """Forward pass using cached features."""
        pooled = self._feature_cache[cache_key].to(self.device)
        return self.prediction_head(pooled)

    def clear_cache(self):
        """Clear the feature cache."""
        self._feature_cache.clear()


# Default models
DEFAULT_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
ALTERNATIVE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def create_egtp_model(
    model_name: str = None,
    num_bins: int = 20,
    device: str = "cuda",
    compile_model: bool = True,
    **kwargs
) -> EGTP:
    """
    Factory function to create EGTP model with optimizations.

    Args:
        model_name: HuggingFace model name (default: Llama-3-8B-Instruct)
        num_bins: Number of prediction bins
        device: Device to load on
        compile_model: Whether to compile with torch.compile

    Returns:
        Configured EGTP model
    """
    if model_name is None:
        model_name = DEFAULT_MODEL

    model = EGTP(
        model_name=model_name,
        num_bins=num_bins,
        device=device,
        **kwargs
    )

    if compile_model and hasattr(torch, 'compile'):
        # Only compile the prediction head (LLM is frozen)
        model.prediction_head = torch.compile(
            model.prediction_head,
            mode="reduce-overhead"
        )

    return model

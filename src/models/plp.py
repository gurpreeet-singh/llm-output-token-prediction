"""
PLP (Progressive Length Prediction) for dynamic length prediction.

Based on the ICLR 2026 paper "Predicting LLM Output Length via Entropy-Guided Representations".
Operates at each decoding step to predict remaining tokens.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from transformers import PreTrainedModel

from src.models.prediction_head import PredictionHead
from src.data.bin_utils import LengthBinner, distribution_to_prediction


class ProgressiveAggregator(nn.Module):
    """
    Aggregates hidden states progressively during decoding.

    Uses exponential moving average or attention-based aggregation.
    """

    def __init__(
        self,
        hidden_size: int,
        aggregation_method: str = "ema",
        ema_alpha: float = 0.1
    ):
        """
        Initialize the aggregator.

        Args:
            hidden_size: Dimension of hidden states
            aggregation_method: "ema" (exponential moving average) or "attention"
            ema_alpha: Alpha for EMA (higher = more weight on recent)
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.aggregation_method = aggregation_method
        self.ema_alpha = ema_alpha

        if aggregation_method == "attention":
            self.query = nn.Linear(hidden_size, hidden_size)
            self.key = nn.Linear(hidden_size, hidden_size)
            self.value = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        current_hidden: torch.Tensor,
        past_aggregate: Optional[torch.Tensor] = None,
        past_hiddens: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Aggregate current hidden state with past.

        Args:
            current_hidden: Current hidden state [batch_size, hidden_size]
            past_aggregate: Previous aggregated state (for EMA)
            past_hiddens: All past hidden states (for attention)

        Returns:
            Aggregated representation [batch_size, hidden_size]
        """
        if self.aggregation_method == "ema":
            if past_aggregate is None:
                return current_hidden
            return (1 - self.ema_alpha) * past_aggregate + self.ema_alpha * current_hidden

        elif self.aggregation_method == "attention":
            if past_hiddens is None:
                return current_hidden

            # Add current to past for self-attention
            all_hiddens = torch.cat([past_hiddens, current_hidden.unsqueeze(1)], dim=1)

            # Compute attention from current to all
            q = self.query(current_hidden).unsqueeze(1)  # [B, 1, H]
            k = self.key(all_hiddens)  # [B, T, H]
            v = self.value(all_hiddens)  # [B, T, H]

            attn_scores = torch.bmm(q, k.transpose(1, 2)) / (self.hidden_size ** 0.5)
            attn_weights = F.softmax(attn_scores, dim=-1)
            aggregated = torch.bmm(attn_weights, v).squeeze(1)

            return aggregated

        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")


class PLP(nn.Module):
    """
    Progressive Length Prediction for dynamic token count estimation.

    Predicts remaining tokens at each decoding step.
    """

    def __init__(
        self,
        llm: PreTrainedModel,
        num_bins: int = 20,
        hidden_dims: List[int] = [512, 256],
        dropout: float = 0.1,
        aggregation_method: str = "ema",
        ema_alpha: float = 0.1,
        update_frequency: int = 1
    ):
        """
        Initialize PLP model.

        Args:
            llm: Base language model
            num_bins: Number of prediction bins
            hidden_dims: Hidden dimensions for prediction head
            dropout: Dropout rate
            aggregation_method: How to aggregate hidden states
            ema_alpha: Alpha for EMA aggregation
            update_frequency: How often to update prediction (every N tokens)
        """
        super().__init__()

        self.llm = llm
        self.num_bins = num_bins
        self.update_frequency = update_frequency

        hidden_size = llm.config.hidden_size

        # Progressive aggregator
        self.aggregator = ProgressiveAggregator(
            hidden_size=hidden_size,
            aggregation_method=aggregation_method,
            ema_alpha=ema_alpha
        )

        # Prediction head for remaining tokens
        self.prediction_head = PredictionHead(
            input_dim=hidden_size,
            hidden_dims=hidden_dims,
            num_bins=num_bins,
            dropout=dropout
        )

        # Freeze LLM
        for param in self.llm.parameters():
            param.requires_grad = False

        # State for progressive prediction
        self._reset_state()

    def _reset_state(self):
        """Reset internal state for new sequence."""
        self.current_aggregate = None
        self.past_hiddens = None
        self.step_count = 0

    def forward_step(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[Tuple] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple]:
        """
        Single decoding step with length prediction.

        Args:
            input_ids: Current token(s) [batch_size, seq_len]
            past_key_values: KV cache from previous steps
            attention_mask: Attention mask

        Returns:
            Tuple of (next_token_logits, remaining_token_logits, new_past_key_values)
        """
        # Forward through LLM
        with torch.no_grad():
            outputs = self.llm(
                input_ids=input_ids,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
                use_cache=True
            )

        # Get last hidden state
        last_hidden = outputs.hidden_states[-1][:, -1, :]  # [batch_size, hidden_size]

        # Update aggregate
        self.current_aggregate = self.aggregator(
            last_hidden,
            self.current_aggregate,
            self.past_hiddens
        )

        # Store hidden for attention-based aggregation
        if self.past_hiddens is None:
            self.past_hiddens = last_hidden.unsqueeze(1)
        else:
            self.past_hiddens = torch.cat([
                self.past_hiddens,
                last_hidden.unsqueeze(1)
            ], dim=1)

        self.step_count += 1

        # Predict remaining tokens
        remaining_logits = None
        if self.step_count % self.update_frequency == 0:
            remaining_logits = self.prediction_head(self.current_aggregate)

        return outputs.logits[:, -1, :], remaining_logits, outputs.past_key_values

    def predict_at_step(
        self,
        input_ids: torch.Tensor,
        binner: LengthBinner,
        max_new_tokens: int = 100,
        return_all_predictions: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Generate with progressive length predictions.

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            binner: LengthBinner for converting predictions
            max_new_tokens: Maximum tokens to generate
            return_all_predictions: Whether to return predictions at each step

        Returns:
            Dictionary with predictions and generated tokens
        """
        self._reset_state()

        batch_size = input_ids.size(0)
        device = input_ids.device

        generated = []
        predictions = []
        confidences = []

        # Initial forward pass (prefill)
        past_key_values = None
        attention_mask = torch.ones_like(input_ids)

        for step in range(max_new_tokens):
            if step == 0:
                # Prefill
                curr_input = input_ids
            else:
                # Single token
                curr_input = generated[-1].unsqueeze(1)

            next_logits, remaining_logits, past_key_values = self.forward_step(
                curr_input,
                past_key_values,
                attention_mask
            )

            # Sample next token (greedy for simplicity)
            next_token = next_logits.argmax(dim=-1)
            generated.append(next_token)

            # Update attention mask
            attention_mask = torch.cat([
                attention_mask,
                torch.ones(batch_size, 1, device=device)
            ], dim=1)

            # Store prediction if available
            if remaining_logits is not None:
                probs = F.softmax(remaining_logits, dim=-1)
                pred_remaining, conf = distribution_to_prediction(probs, binner)
                predictions.append(pred_remaining)
                confidences.append(conf)

            # Check for EOS (simplified)
            # In practice, would check against tokenizer.eos_token_id

        # Stack results
        generated_tokens = torch.stack(generated, dim=1)

        result = {
            "generated_tokens": generated_tokens,
            "total_generated": generated_tokens.size(1)
        }

        if predictions:
            result["final_remaining_prediction"] = predictions[-1]
            result["final_confidence"] = confidences[-1]

            if return_all_predictions:
                result["all_predictions"] = torch.stack(predictions, dim=1)
                result["all_confidences"] = torch.stack(confidences, dim=1)

        return result

    def get_trainable_parameters(self):
        """Get trainable parameters."""
        params = list(self.prediction_head.parameters())
        params.extend(self.aggregator.parameters())
        return params


class PLPTrainer:
    """
    Specialized trainer for PLP models.

    Trains on (partial_sequence, remaining_length) pairs.
    """

    def __init__(
        self,
        model: PLP,
        binner: LengthBinner,
        device: str = "cuda"
    ):
        self.model = model.to(device)
        self.binner = binner
        self.device = device

    def prepare_training_data(
        self,
        full_sequences: List[torch.Tensor],
        sample_positions: Optional[List[int]] = None
    ) -> List[Dict]:
        """
        Prepare training data from complete sequences.

        For each sequence, sample positions and compute remaining length.

        Args:
            full_sequences: List of complete sequences
            sample_positions: Specific positions to sample (or random if None)

        Returns:
            List of training examples
        """
        import random

        examples = []

        for seq in full_sequences:
            seq_len = seq.size(0)

            if sample_positions is None:
                # Sample random positions
                positions = sorted(random.sample(range(1, seq_len), min(5, seq_len - 1)))
            else:
                positions = [p for p in sample_positions if p < seq_len]

            for pos in positions:
                partial = seq[:pos]
                remaining = seq_len - pos

                examples.append({
                    "partial_ids": partial,
                    "remaining_length": remaining,
                    "full_length": seq_len
                })

        return examples

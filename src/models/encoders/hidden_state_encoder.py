"""
Hidden state encoder for open-source LLMs.

Extracts and processes hidden states from HuggingFace models
for use with the prediction head.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel


class HiddenStateEncoder(nn.Module):
    """
    Encodes input text using an open-source LLM's hidden states.

    Supports multiple pooling strategies and layer selection.
    """

    def __init__(
        self,
        model_name: str,
        pooling_strategy: str = "last_token",
        layer_indices: Optional[List[int]] = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False
    ):
        """
        Initialize the hidden state encoder.

        Args:
            model_name: HuggingFace model name
            pooling_strategy: How to pool hidden states
                - "last_token": Use last non-padding token
                - "mean": Mean of all tokens
                - "max": Max pooling
                - "cls": First token (if applicable)
            layer_indices: Which layers to use (None = last layer only)
            device: Device to load model on
            torch_dtype: Data type for model weights
            load_in_8bit: Whether to use 8-bit quantization
            load_in_4bit: Whether to use 4-bit quantization
        """
        super().__init__()

        self.model_name = model_name
        self.pooling_strategy = pooling_strategy
        self.layer_indices = layer_indices or [-1]
        self.device = device

        # Load model and tokenizer
        self.model, self.tokenizer = self._load_model(
            model_name, torch_dtype, load_in_8bit, load_in_4bit
        )

        # Get hidden size
        self.hidden_size = self.model.config.hidden_size

        # If using multiple layers, add projection
        if len(self.layer_indices) > 1:
            self.layer_projection = nn.Linear(
                self.hidden_size * len(self.layer_indices),
                self.hidden_size
            )
        else:
            self.layer_projection = None

        # Freeze model parameters
        for param in self.model.parameters():
            param.requires_grad = False

    def _load_model(
        self,
        model_name: str,
        torch_dtype: torch.dtype,
        load_in_8bit: bool,
        load_in_4bit: bool
    ) -> Tuple[PreTrainedModel, AutoTokenizer]:
        """Load the model and tokenizer."""
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Set padding token if not set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        kwargs = {
            "output_hidden_states": True,
            "torch_dtype": torch_dtype,
        }

        if load_in_8bit:
            kwargs["load_in_8bit"] = True
        elif load_in_4bit:
            kwargs["load_in_4bit"] = True
        else:
            kwargs["device_map"] = self.device

        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.eval()

        return model, tokenizer

    def _pool_hidden_states(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Pool hidden states according to strategy.

        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
            attention_mask: [batch_size, seq_len]

        Returns:
            Pooled representation [batch_size, hidden_size]
        """
        if self.pooling_strategy == "last_token":
            # Get index of last non-padding token
            seq_lengths = attention_mask.sum(dim=1) - 1
            batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
            pooled = hidden_states[batch_indices, seq_lengths]

        elif self.pooling_strategy == "mean":
            # Mean pooling with mask
            mask_expanded = attention_mask.unsqueeze(-1).float()
            sum_hidden = (hidden_states * mask_expanded).sum(dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
            pooled = sum_hidden / sum_mask

        elif self.pooling_strategy == "max":
            # Max pooling with mask
            mask_expanded = attention_mask.unsqueeze(-1)
            hidden_states = hidden_states.masked_fill(~mask_expanded.bool(), float('-inf'))
            pooled = hidden_states.max(dim=1)[0]

        elif self.pooling_strategy == "cls":
            # First token
            pooled = hidden_states[:, 0]

        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

        return pooled

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode inputs to hidden state representation.

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            Encoded representation [batch_size, hidden_size]
        """
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True
            )

        # Extract specified layers
        all_hidden_states = outputs.hidden_states

        if len(self.layer_indices) == 1:
            hidden_states = all_hidden_states[self.layer_indices[0]]
            pooled = self._pool_hidden_states(hidden_states, attention_mask)
        else:
            # Concatenate multiple layers
            layer_outputs = []
            for idx in self.layer_indices:
                hidden_states = all_hidden_states[idx]
                pooled = self._pool_hidden_states(hidden_states, attention_mask)
                layer_outputs.append(pooled)

            concatenated = torch.cat(layer_outputs, dim=-1)
            pooled = self.layer_projection(concatenated)

        return pooled

    def encode_text(
        self,
        texts: Union[str, List[str]],
        max_length: Optional[int] = None
    ) -> torch.Tensor:
        """
        Encode text strings to representations.

        Args:
            texts: Input text or list of texts
            max_length: Maximum sequence length

        Returns:
            Encoded representations [batch_size, hidden_size]
        """
        if isinstance(texts, str):
            texts = [texts]

        if max_length is None:
            max_length = self.model.config.max_position_embeddings

        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        return self.forward(input_ids, attention_mask)

    def get_output_dim(self) -> int:
        """Get the output dimension of the encoder."""
        return self.hidden_size


class MultiLayerHiddenStateEncoder(HiddenStateEncoder):
    """
    Encoder that learns to combine multiple layers using attention.
    """

    def __init__(
        self,
        model_name: str,
        num_layers_to_use: int = 4,
        **kwargs
    ):
        # Get all layer indices for the last N layers
        super().__init__(model_name, layer_indices=[-1], **kwargs)

        self.num_layers = self.model.config.num_hidden_layers
        self.num_layers_to_use = min(num_layers_to_use, self.num_layers)

        # Layer indices: last N layers
        self.layer_indices = list(range(
            self.num_layers - self.num_layers_to_use + 1,
            self.num_layers + 1
        ))

        # Learnable layer attention
        self.layer_attention = nn.Sequential(
            nn.Linear(self.hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Forward with learned layer attention."""
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True
            )

        all_hidden_states = outputs.hidden_states

        # Pool each layer
        layer_pooled = []
        for idx in self.layer_indices:
            hidden_states = all_hidden_states[idx]
            pooled = self._pool_hidden_states(hidden_states, attention_mask)
            layer_pooled.append(pooled)

        # Stack: [batch_size, num_layers, hidden_size]
        stacked = torch.stack(layer_pooled, dim=1)

        # Compute attention weights
        attn_scores = self.layer_attention(stacked).squeeze(-1)  # [batch_size, num_layers]
        attn_weights = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)  # [batch_size, num_layers, 1]

        # Weighted sum
        output = (stacked * attn_weights).sum(dim=1)  # [batch_size, hidden_size]

        return output

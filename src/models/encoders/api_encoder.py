"""
API encoder using DistilBERT for API-based models (GPT-4, Claude).

Since we don't have access to hidden states from API models,
we use a lightweight encoder to create representations from the prompt text.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union
from transformers import AutoModel, AutoTokenizer


class APIEncoder(nn.Module):
    """
    DistilBERT-based encoder for API model length prediction.

    Used when we can't access internal hidden states (e.g., GPT-4, Claude).
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        pooling_strategy: str = "cls",
        max_length: int = 512,
        device: str = "cuda",
        freeze_encoder: bool = False
    ):
        """
        Initialize the API encoder.

        Args:
            model_name: HuggingFace encoder model name
            pooling_strategy: How to pool encoder outputs
                - "cls": Use [CLS] token
                - "mean": Mean pooling
                - "max": Max pooling
            max_length: Maximum input sequence length
            device: Device to use
            freeze_encoder: Whether to freeze encoder weights
        """
        super().__init__()

        self.model_name = model_name
        self.pooling_strategy = pooling_strategy
        self.max_length = max_length
        self.device = device

        # Load encoder model and tokenizer
        self.encoder = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.hidden_size = self.encoder.config.hidden_size

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.to(device)

    def _pool_outputs(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Pool encoder outputs.

        Args:
            last_hidden_state: Encoder outputs [batch_size, seq_len, hidden_size]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            Pooled representation [batch_size, hidden_size]
        """
        if self.pooling_strategy == "cls":
            return last_hidden_state[:, 0]

        elif self.pooling_strategy == "mean":
            mask_expanded = attention_mask.unsqueeze(-1).float()
            sum_hidden = (last_hidden_state * mask_expanded).sum(dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
            return sum_hidden / sum_mask

        elif self.pooling_strategy == "max":
            mask_expanded = attention_mask.unsqueeze(-1).bool()
            last_hidden_state = last_hidden_state.masked_fill(
                ~mask_expanded, float('-inf')
            )
            return last_hidden_state.max(dim=1)[0]

        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode input tokens.

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            Encoded representation [batch_size, hidden_size]
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        pooled = self._pool_outputs(outputs.last_hidden_state, attention_mask)
        return pooled

    def encode_text(
        self,
        texts: Union[str, List[str]]
    ) -> torch.Tensor:
        """
        Encode text strings.

        Args:
            texts: Input text or list of texts

        Returns:
            Encoded representations [batch_size, hidden_size]
        """
        if isinstance(texts, str):
            texts = [texts]

        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        return self.forward(input_ids, attention_mask)

    def get_output_dim(self) -> int:
        """Get the output dimension."""
        return self.hidden_size


class EnhancedAPIEncoder(nn.Module):
    """
    Enhanced encoder with additional features for API model prediction.

    Includes:
    - Text encoder (DistilBERT)
    - Sampling parameter embeddings
    - Optional instruction format detection
    """

    def __init__(
        self,
        encoder_model: str = "distilbert-base-uncased",
        max_length: int = 512,
        num_temperature_bins: int = 10,
        device: str = "cuda"
    ):
        """
        Initialize enhanced encoder.

        Args:
            encoder_model: HuggingFace encoder model
            max_length: Maximum sequence length
            num_temperature_bins: Bins for temperature embedding
            device: Device to use
        """
        super().__init__()

        self.device = device
        self.max_length = max_length

        # Text encoder
        self.text_encoder = APIEncoder(
            model_name=encoder_model,
            pooling_strategy="mean",
            max_length=max_length,
            device=device
        )

        hidden_size = self.text_encoder.hidden_size

        # Sampling parameter embeddings
        self.num_temperature_bins = num_temperature_bins
        self.temperature_embedding = nn.Embedding(num_temperature_bins, 32)
        self.top_k_embedding = nn.Embedding(11, 16)  # 0-10 (10 = "off")
        self.top_p_embedding = nn.Embedding(11, 16)  # 0.0-1.0 in 0.1 steps

        # Projection layer
        param_dim = 32 + 16 + 16
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_size + param_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU()
        )

        self.hidden_size = hidden_size
        self.to(device)

    def _discretize_temperature(self, temperature: float) -> int:
        """Convert temperature to bin index."""
        # Map 0.0-2.0 to 0-9
        bin_idx = int(min(temperature, 2.0) * (self.num_temperature_bins - 1) / 2.0)
        return min(bin_idx, self.num_temperature_bins - 1)

    def _discretize_top_k(self, top_k: Optional[int]) -> int:
        """Convert top_k to embedding index."""
        if top_k is None or top_k <= 0:
            return 10  # "off" index
        return min(top_k // 10, 9)  # 0-90 in steps of 10

    def _discretize_top_p(self, top_p: Optional[float]) -> int:
        """Convert top_p to embedding index."""
        if top_p is None or top_p >= 1.0:
            return 10  # "off" index
        return int(top_p * 10)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        temperature: Optional[torch.Tensor] = None,
        top_k: Optional[torch.Tensor] = None,
        top_p: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode with sampling parameters.

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            temperature: Temperature values [batch_size]
            top_k: Top-k indices [batch_size]
            top_p: Top-p indices [batch_size]

        Returns:
            Encoded representation [batch_size, hidden_size]
        """
        batch_size = input_ids.size(0)

        # Encode text
        text_features = self.text_encoder(input_ids, attention_mask)

        # Get sampling parameter embeddings
        if temperature is None:
            temperature = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        temp_emb = self.temperature_embedding(temperature)

        if top_k is None:
            top_k = torch.full((batch_size,), 10, dtype=torch.long, device=self.device)
        top_k_emb = self.top_k_embedding(top_k)

        if top_p is None:
            top_p = torch.full((batch_size,), 10, dtype=torch.long, device=self.device)
        top_p_emb = self.top_p_embedding(top_p)

        # Concatenate features
        param_features = torch.cat([temp_emb, top_k_emb, top_p_emb], dim=-1)
        combined = torch.cat([text_features, param_features], dim=-1)

        # Project to output dimension
        output = self.output_projection(combined)

        return output

    def encode_with_params(
        self,
        texts: Union[str, List[str]],
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> torch.Tensor:
        """
        Encode texts with sampling parameters.

        Args:
            texts: Input text(s)
            temperature: Sampling temperature
            top_k: Top-k value
            top_p: Top-p value

        Returns:
            Encoded representations
        """
        if isinstance(texts, str):
            texts = [texts]

        batch_size = len(texts)

        # Tokenize
        encoded = self.text_encoder.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        # Create parameter tensors
        temp_indices = torch.full(
            (batch_size,),
            self._discretize_temperature(temperature),
            dtype=torch.long,
            device=self.device
        )
        top_k_indices = torch.full(
            (batch_size,),
            self._discretize_top_k(top_k),
            dtype=torch.long,
            device=self.device
        )
        top_p_indices = torch.full(
            (batch_size,),
            self._discretize_top_p(top_p),
            dtype=torch.long,
            device=self.device
        )

        return self.forward(
            input_ids,
            attention_mask,
            temp_indices,
            top_k_indices,
            top_p_indices
        )

    def get_output_dim(self) -> int:
        """Get output dimension."""
        return self.hidden_size


class APILengthPredictor(nn.Module):
    """
    Complete predictor for API-based models.

    Combines encoder + prediction head.
    """

    def __init__(
        self,
        encoder_model: str = "distilbert-base-uncased",
        num_bins: int = 20,
        hidden_dims: List[int] = [512, 256],
        include_sampling_params: bool = True,
        device: str = "cuda"
    ):
        """
        Initialize the API predictor.

        Args:
            encoder_model: Encoder model name
            num_bins: Number of prediction bins
            hidden_dims: MLP hidden dimensions
            include_sampling_params: Whether to include sampling params
            device: Device to use
        """
        super().__init__()

        from src.models.prediction_head import PredictionHead

        self.device = device
        self.include_sampling_params = include_sampling_params

        # Choose encoder type
        if include_sampling_params:
            self.encoder = EnhancedAPIEncoder(
                encoder_model=encoder_model,
                device=device
            )
        else:
            self.encoder = APIEncoder(
                model_name=encoder_model,
                device=device
            )

        # Prediction head
        self.prediction_head = PredictionHead(
            input_dim=self.encoder.get_output_dim(),
            hidden_dims=hidden_dims,
            num_bins=num_bins
        )

        self.to(device)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """Forward pass returning logits."""
        features = self.encoder(input_ids, attention_mask, **kwargs)
        return self.prediction_head(features)

    def predict(
        self,
        texts: Union[str, List[str]],
        binner,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Predict output length for texts.

        Args:
            texts: Input text(s)
            binner: LengthBinner instance
            temperature: Sampling temperature
            top_k: Top-k value
            top_p: Top-p value

        Returns:
            Prediction dictionary
        """
        from src.data.bin_utils import distribution_to_prediction
        import torch.nn.functional as F

        if isinstance(texts, str):
            texts = [texts]

        with torch.no_grad():
            if self.include_sampling_params:
                features = self.encoder.encode_with_params(
                    texts, temperature, top_k, top_p
                )
            else:
                features = self.encoder.encode_text(texts)

            logits = self.prediction_head(features)
            probs = F.softmax(logits, dim=-1)

        pred_lengths, confidences = distribution_to_prediction(probs, binner)

        return {
            "predicted_tokens": pred_lengths,
            "confidence": confidences,
            "bin_distribution": probs
        }

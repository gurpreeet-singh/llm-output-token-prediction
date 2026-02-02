"""
PyTorch datasets for LLM output length prediction.
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import numpy as np
from transformers import PreTrainedTokenizer

from src.data.bin_utils import LengthBinner, generate_soft_labels_batch


class LengthPredictionDataset(Dataset):
    """
    Dataset for output length prediction training.

    Expects data in format:
    {
        "prompt": "...",
        "output_length": 123,
        "model": "qwen2.5-7b-instruct",  # optional
        "temperature": 1.0,  # optional
        "top_k": null,  # optional
        "top_p": null  # optional
    }
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        binner: LengthBinner,
        max_length: int = 8192,
        soft_label_temperature: float = 1.0
    ):
        """
        Initialize the dataset.

        Args:
            data_path: Path to JSON/JSONL data file
            tokenizer: Tokenizer for encoding prompts
            binner: LengthBinner for discretization
            max_length: Maximum input sequence length
            soft_label_temperature: Temperature for soft label generation
        """
        self.tokenizer = tokenizer
        self.binner = binner
        self.max_length = max_length
        self.soft_label_temperature = soft_label_temperature

        # Load data
        self.data = self._load_data(data_path)

        # Precompute soft labels
        lengths = np.array([d["output_length"] for d in self.data])
        self.soft_labels = generate_soft_labels_batch(
            lengths, binner, soft_label_temperature
        )

    def _load_data(self, data_path: Union[str, Path]) -> List[Dict]:
        """Load data from file."""
        data_path = Path(data_path)

        if data_path.suffix == ".jsonl":
            data = []
            with open(data_path, "r") as f:
                for line in f:
                    data.append(json.loads(line))
        else:
            with open(data_path, "r") as f:
                data = json.load(f)

        return data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]

        # Tokenize prompt
        encoded = self.tokenizer(
            item["prompt"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "soft_labels": self.soft_labels[idx],
            "true_length": torch.tensor(item["output_length"], dtype=torch.float32),
            "bin_index": torch.tensor(
                self.binner.length_to_bin(item["output_length"]),
                dtype=torch.long
            )
        }


class PrecomputedFeatureDataset(Dataset):
    """
    Dataset with precomputed hidden state features.

    Useful for training only the prediction head without running LLM forward pass.
    """

    def __init__(
        self,
        features_path: Union[str, Path],
        labels_path: Union[str, Path],
        binner: LengthBinner,
        soft_label_temperature: float = 1.0
    ):
        """
        Initialize with precomputed features.

        Args:
            features_path: Path to .pt file with features [N, hidden_dim]
            labels_path: Path to .json file with output lengths
            binner: LengthBinner for discretization
            soft_label_temperature: Temperature for soft labels
        """
        self.binner = binner

        # Load features
        self.features = torch.load(features_path)

        # Load labels
        with open(labels_path, "r") as f:
            self.labels = json.load(f)

        assert len(self.features) == len(self.labels), \
            f"Feature/label mismatch: {len(self.features)} vs {len(self.labels)}"

        # Precompute soft labels
        lengths = np.array([l["output_length"] for l in self.labels])
        self.soft_labels = generate_soft_labels_batch(
            lengths, binner, soft_label_temperature
        )
        self.true_lengths = torch.tensor(lengths, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "features": self.features[idx],
            "soft_labels": self.soft_labels[idx],
            "true_length": self.true_lengths[idx],
            "bin_index": torch.tensor(
                self.binner.length_to_bin(int(self.true_lengths[idx].item())),
                dtype=torch.long
            )
        }


class APIEncoderDataset(Dataset):
    """
    Dataset for API encoder training.

    Includes sampling parameters as additional features.
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        binner: LengthBinner,
        max_length: int = 512,
        soft_label_temperature: float = 1.0
    ):
        """
        Initialize the API encoder dataset.

        Args:
            data_path: Path to data file
            tokenizer: Tokenizer (e.g., DistilBERT tokenizer)
            binner: LengthBinner for discretization
            max_length: Maximum sequence length
            soft_label_temperature: Temperature for soft labels
        """
        self.tokenizer = tokenizer
        self.binner = binner
        self.max_length = max_length
        self.soft_label_temperature = soft_label_temperature

        # Load data
        self.data = self._load_data(data_path)

        # Precompute soft labels
        lengths = np.array([d["output_length"] for d in self.data])
        self.soft_labels = generate_soft_labels_batch(
            lengths, binner, soft_label_temperature
        )

    def _load_data(self, data_path: Union[str, Path]) -> List[Dict]:
        """Load data from file."""
        data_path = Path(data_path)

        if data_path.suffix == ".jsonl":
            data = []
            with open(data_path, "r") as f:
                for line in f:
                    data.append(json.loads(line))
        else:
            with open(data_path, "r") as f:
                data = json.load(f)

        return data

    def _discretize_temperature(self, temp: float, num_bins: int = 10) -> int:
        """Convert temperature to bin index."""
        return min(int(temp * (num_bins - 1) / 2.0), num_bins - 1)

    def _discretize_top_k(self, top_k: Optional[int]) -> int:
        """Convert top_k to index."""
        if top_k is None or top_k <= 0:
            return 10
        return min(top_k // 10, 9)

    def _discretize_top_p(self, top_p: Optional[float]) -> int:
        """Convert top_p to index."""
        if top_p is None or top_p >= 1.0:
            return 10
        return int(top_p * 10)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]

        # Tokenize
        encoded = self.tokenizer(
            item["prompt"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        # Get sampling parameters
        temperature = item.get("temperature", 1.0)
        top_k = item.get("top_k", None)
        top_p = item.get("top_p", None)

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "temperature": torch.tensor(
                self._discretize_temperature(temperature),
                dtype=torch.long
            ),
            "top_k": torch.tensor(
                self._discretize_top_k(top_k),
                dtype=torch.long
            ),
            "top_p": torch.tensor(
                self._discretize_top_p(top_p),
                dtype=torch.long
            ),
            "soft_labels": self.soft_labels[idx],
            "true_length": torch.tensor(item["output_length"], dtype=torch.float32),
            "bin_index": torch.tensor(
                self.binner.length_to_bin(item["output_length"]),
                dtype=torch.long
            )
        }


class InMemoryDataset(Dataset):
    """
    In-memory dataset for quick experimentation.
    """

    def __init__(
        self,
        prompts: List[str],
        output_lengths: List[int],
        tokenizer: PreTrainedTokenizer,
        binner: LengthBinner,
        max_length: int = 8192,
        soft_label_temperature: float = 1.0
    ):
        """
        Initialize with in-memory data.

        Args:
            prompts: List of prompt strings
            output_lengths: List of output lengths
            tokenizer: Tokenizer for encoding
            binner: LengthBinner for discretization
            max_length: Maximum sequence length
            soft_label_temperature: Temperature for soft labels
        """
        self.prompts = prompts
        self.output_lengths = output_lengths
        self.tokenizer = tokenizer
        self.binner = binner
        self.max_length = max_length

        assert len(prompts) == len(output_lengths)

        # Precompute soft labels
        lengths = np.array(output_lengths)
        self.soft_labels = generate_soft_labels_batch(
            lengths, binner, soft_label_temperature
        )

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.prompts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "soft_labels": self.soft_labels[idx],
            "true_length": torch.tensor(
                self.output_lengths[idx],
                dtype=torch.float32
            ),
            "bin_index": torch.tensor(
                self.binner.length_to_bin(self.output_lengths[idx]),
                dtype=torch.long
            )
        }


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """
    Create a DataLoader with common settings.

    Args:
        dataset: PyTorch dataset
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory for GPU transfer

    Returns:
        Configured DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )


def collate_variable_length(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate function for variable-length sequences.

    Pads sequences to max length in batch.
    """
    # Find max length in batch
    max_len = max(item["input_ids"].size(0) for item in batch)

    # Pad sequences
    input_ids = []
    attention_masks = []

    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_len = max_len - seq_len

        if pad_len > 0:
            input_ids.append(
                torch.cat([
                    item["input_ids"],
                    torch.zeros(pad_len, dtype=torch.long)
                ])
            )
            attention_masks.append(
                torch.cat([
                    item["attention_mask"],
                    torch.zeros(pad_len, dtype=torch.long)
                ])
            )
        else:
            input_ids.append(item["input_ids"])
            attention_masks.append(item["attention_mask"])

    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_masks),
        "soft_labels": torch.stack([item["soft_labels"] for item in batch]),
        "true_length": torch.stack([item["true_length"] for item in batch]),
        "bin_index": torch.stack([item["bin_index"] for item in batch])
    }

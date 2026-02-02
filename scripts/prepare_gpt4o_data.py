#!/usr/bin/env python3
"""
Prepare GPT-4o training data from ShareGPT-X dataset.

Downloads ShareGPT-X dataset and computes token counts using tiktoken.

Usage:
    python scripts/prepare_gpt4o_data.py --output data/gpt4o_train.jsonl --max-samples 50000
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_sharegpt_x_dataset(streaming: bool = True):
    """
    Load ShareGPT-X dataset from HuggingFace.
    Contains ~108K GPT-4o conversations.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets: pip install datasets")
        sys.exit(1)

    print("Loading ShareGPT-X dataset from HuggingFace...")
    print("This contains ~108K GPT-4o conversations...")

    dataset = load_dataset(
        "DSULT-Core/ShareGPT-X",
        "Simple-ShareGPT",  # Use ShareGPT format
        split="full",  # Use full split (not train)
        streaming=streaming
    )

    return dataset


def count_tokens_tiktoken(text: str, model: str = "gpt-4o") -> int:
    """Count tokens using tiktoken (OpenAI's tokenizer)."""
    try:
        import tiktoken
    except ImportError:
        print("Please install tiktoken: pip install tiktoken")
        sys.exit(1)

    try:
        # GPT-4o uses cl100k_base encoding (same as GPT-4)
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        # Fallback to cl100k_base
        enc = tiktoken.get_encoding("cl100k_base")

    return len(enc.encode(text))


def process_sharegpt_x_sample(
    sample: Dict[str, Any],
    model_filter: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Process a single ShareGPT-X sample.

    Args:
        sample: Raw sample from dataset
        model_filter: Optional model name filter (e.g., "gpt-4o")

    Returns:
        Processed sample or None if filtered out
    """
    # Check model filter
    model_id = sample.get("$modelId", sample.get("modelId", "unknown"))

    if model_filter:
        if model_filter.lower() not in str(model_id).lower():
            return None

    # Get conversations
    conversations = sample.get("conversations", [])
    if not conversations or len(conversations) < 2:
        return None

    # Find first user message and assistant response
    prompt = None
    response = None

    for conv in conversations:
        # Handle different field names
        role = conv.get("from", conv.get("role", ""))
        content = conv.get("value", conv.get("content", ""))

        # Handle nested content
        if isinstance(content, dict):
            content = content.get("content", str(content))
        if isinstance(content, list):
            content = " ".join(str(c) for c in content)

        if role in ["human", "user"] and prompt is None:
            prompt = str(content)
        elif role in ["gpt", "assistant"] and prompt is not None and response is None:
            response = str(content)
            break

    if not prompt or not response:
        return None

    # Skip very short or very long prompts
    if len(prompt) < 10 or len(prompt) > 15000:
        return None

    # Skip very short responses
    if len(response) < 5:
        return None

    # Count output tokens using tiktoken
    output_length = count_tokens_tiktoken(response, "gpt-4o")

    # Skip extreme lengths
    if output_length < 1 or output_length > 16384:  # GPT-4o max output
        return None

    return {
        "prompt": prompt,
        "output_length": output_length,
        "model": str(model_id),
        "temperature": 1.0,  # Default
        "top_k": None,
        "top_p": None
    }


def prepare_data(
    output_path: str,
    max_samples: int = 50000,
    model_filter: str = "gpt-4o",
    val_split: float = 0.1
):
    """
    Prepare GPT-4o training data.

    Args:
        output_path: Path to save output JSONL file
        max_samples: Maximum number of samples to collect
        model_filter: Filter for specific model
        val_split: Fraction of data for validation
    """
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = []

    print(f"\nProcessing ShareGPT-X dataset (target: {max_samples} GPT-4o samples)...")
    print(f"Model filter: {model_filter}")

    dataset = load_sharegpt_x_dataset(streaming=True)

    pbar = tqdm(total=max_samples, desc="GPT-4o samples")
    skipped = 0

    for sample in dataset:
        if len(samples) >= max_samples:
            break

        processed = process_sharegpt_x_sample(sample, model_filter)
        if processed:
            samples.append(processed)
            pbar.update(1)
        else:
            skipped += 1

    pbar.close()

    print(f"\nCollected {len(samples)} samples (skipped {skipped})")

    if not samples:
        print("No samples collected! Check your filters.")
        return

    # Shuffle samples
    import random
    random.seed(42)
    random.shuffle(samples)

    # Split into train/val
    val_size = int(len(samples) * val_split)
    train_samples = samples[val_size:]
    val_samples = samples[:val_size]

    # Save training data
    train_path = output_path
    with open(train_path, "w") as f:
        for sample in train_samples:
            f.write(json.dumps(sample) + "\n")
    print(f"Saved {len(train_samples)} training samples to {train_path}")

    # Save validation data
    val_path = output_path.parent / output_path.name.replace(".jsonl", "_val.jsonl")
    with open(val_path, "w") as f:
        for sample in val_samples:
            f.write(json.dumps(sample) + "\n")
    print(f"Saved {len(val_samples)} validation samples to {val_path}")

    # Print statistics
    print("\n" + "=" * 50)
    print("Dataset Statistics (GPT-4o)")
    print("=" * 50)

    lengths = [s["output_length"] for s in samples]
    lengths = np.array(lengths)

    print(f"Total samples: {len(samples)}")
    print(f"Output length stats:")
    print(f"  Min: {lengths.min()}")
    print(f"  Max: {lengths.max()}")
    print(f"  Mean: {lengths.mean():.1f}")
    print(f"  Median: {np.median(lengths):.1f}")
    print(f"  Std: {lengths.std():.1f}")

    # Model distribution
    models = {}
    for s in samples:
        model = s["model"]
        models[model] = models.get(model, 0) + 1

    print(f"\nModel distribution:")
    for model, count in sorted(models.items(), key=lambda x: -x[1])[:10]:
        print(f"  {model}: {count} ({100*count/len(samples):.1f}%)")

    # Length distribution by bins
    print(f"\nLength distribution (log bins):")
    bins = [1, 10, 50, 100, 200, 500, 1000, 2000, 4000, 8000, 16384]
    for i in range(len(bins) - 1):
        count = np.sum((lengths >= bins[i]) & (lengths < bins[i+1]))
        print(f"  {bins[i]:5d}-{bins[i+1]:5d}: {count:6d} ({100*count/len(samples):5.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare GPT-4o training data from ShareGPT-X"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/gpt4o_train.jsonl",
        help="Output JSONL file path"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=50000,
        help="Maximum number of samples to collect"
    )
    parser.add_argument(
        "--model-filter",
        type=str,
        default="gpt-4o",
        help="Filter for specific model (e.g., 'gpt-4o')"
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of data for validation"
    )

    args = parser.parse_args()

    # Install tiktoken if needed
    try:
        import tiktoken
    except ImportError:
        print("Installing tiktoken...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tiktoken", "-q"])

    prepare_data(
        output_path=args.output,
        max_samples=args.max_samples,
        model_filter=args.model_filter,
        val_split=args.val_split
    )


if __name__ == "__main__":
    main()

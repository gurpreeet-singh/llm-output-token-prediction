#!/usr/bin/env python3
"""
Prepare training data for DistilBERT API encoder from public datasets.

Downloads and processes WildChat dataset (GPT-3.5/GPT-4 conversations)
to create training data for the API length predictor.

Usage:
    python scripts/prepare_api_data.py --output data/api_train.jsonl --max-samples 50000
    python scripts/prepare_api_data.py --output data/api_train.jsonl --model gpt-4 --max-samples 100000
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def load_wildchat_dataset(
    max_samples: Optional[int] = None,
    model_filter: Optional[str] = None,
    streaming: bool = True
):
    """
    Load WildChat dataset from HuggingFace.

    Args:
        max_samples: Maximum number of samples to load
        model_filter: Filter for specific model (e.g., "gpt-4", "gpt-3.5")
        streaming: Use streaming to avoid loading entire dataset

    Returns:
        Dataset iterator
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets: pip install datasets")
        sys.exit(1)

    print("Loading WildChat dataset from HuggingFace...")
    print("This may take a moment for the first download...")

    # Try WildChat-1M first (smaller, easier to work with)
    try:
        dataset = load_dataset(
            "allenai/WildChat-1M",
            split="train",
            streaming=streaming
        )
    except Exception as e:
        print(f"Failed to load WildChat-1M: {e}")
        print("Trying alternative dataset...")
        # Fallback to chatbot arena conversations
        dataset = load_dataset(
            "lmsys/chatbot_arena_conversations",
            split="train",
            streaming=streaming
        )

    return dataset


def load_lmsys_dataset(streaming: bool = True):
    """
    Load LMSYS Chatbot Arena conversations dataset.

    This dataset contains conversations with multiple models including GPT-4 and Claude.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Please install datasets: pip install datasets")
        sys.exit(1)

    print("Loading LMSYS Chatbot Arena dataset...")

    dataset = load_dataset(
        "lmsys/chatbot_arena_conversations",
        split="train",
        streaming=streaming
    )

    return dataset


def count_tokens(text: str, tokenizer) -> int:
    """Count tokens in text using the tokenizer."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def process_wildchat_sample(
    sample: Dict[str, Any],
    tokenizer,
    model_filter: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Process a single WildChat sample.

    Args:
        sample: Raw sample from dataset
        tokenizer: Tokenizer for counting tokens
        model_filter: Optional model name filter

    Returns:
        Processed sample or None if filtered out
    """
    # Check model filter
    model_name = sample.get("model", "unknown")
    if model_filter:
        if model_filter.lower() not in model_name.lower():
            return None

    # Get conversation
    conversation = sample.get("conversation", [])
    if not conversation or len(conversation) < 2:
        return None

    # Find first user message and assistant response
    prompt = None
    response = None

    for msg in conversation:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "user" and prompt is None:
            prompt = content
        elif role == "assistant" and prompt is not None and response is None:
            response = content
            break

    if not prompt or not response:
        return None

    # Skip very short or very long prompts
    if len(prompt) < 10 or len(prompt) > 10000:
        return None

    # Skip very short responses (likely errors)
    if len(response) < 5:
        return None

    # Count output tokens
    output_length = count_tokens(response, tokenizer)

    # Skip extreme lengths
    if output_length < 1 or output_length > 8192:
        return None

    return {
        "prompt": prompt,
        "output_length": output_length,
        "model": model_name,
        "temperature": 1.0,  # Default, not always available
        "top_k": None,
        "top_p": None
    }


def process_lmsys_sample(
    sample: Dict[str, Any],
    tokenizer,
    model_filter: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Process a single LMSYS sample.

    LMSYS format has two model outputs for comparison, so we can get 2 samples.

    Returns:
        List of processed samples (0-2 samples)
    """
    results = []

    # Get conversation (OpenAI format)
    conversation_a = sample.get("conversation_a", [])
    conversation_b = sample.get("conversation_b", [])
    model_a = sample.get("model_a", "unknown")
    model_b = sample.get("model_b", "unknown")

    for conv, model_name in [(conversation_a, model_a), (conversation_b, model_b)]:
        # Check model filter
        if model_filter and model_filter.lower() not in model_name.lower():
            continue

        if not conv or len(conv) < 2:
            continue

        # Find user prompt and assistant response
        prompt = None
        response = None

        for msg in conv:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "user" and prompt is None:
                prompt = content
            elif role == "assistant" and prompt is not None:
                response = content
                break

        if not prompt or not response:
            continue

        # Skip very short or long
        if len(prompt) < 10 or len(prompt) > 10000:
            continue
        if len(response) < 5:
            continue

        output_length = count_tokens(response, tokenizer)

        if output_length < 1 or output_length > 8192:
            continue

        results.append({
            "prompt": prompt,
            "output_length": output_length,
            "model": model_name,
            "temperature": 1.0,
            "top_k": None,
            "top_p": None
        })

    return results


def prepare_data(
    output_path: str,
    max_samples: int = 50000,
    model_filter: Optional[str] = None,
    dataset_source: str = "wildchat",
    val_split: float = 0.1
):
    """
    Prepare training data from public datasets.

    Args:
        output_path: Path to save output JSONL file
        max_samples: Maximum number of samples to collect
        model_filter: Filter for specific model
        dataset_source: "wildchat" or "lmsys" or "both"
        val_split: Fraction of data for validation
    """
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("Please install transformers: pip install transformers")
        sys.exit(1)

    # Use GPT-2 tokenizer as approximation (similar to GPT-3.5/GPT-4)
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = []

    # Process WildChat
    if dataset_source in ["wildchat", "both"]:
        print(f"\nProcessing WildChat dataset (target: {max_samples} samples)...")

        try:
            dataset = load_wildchat_dataset(streaming=True)

            pbar = tqdm(total=max_samples, desc="WildChat")
            for sample in dataset:
                if len(samples) >= max_samples:
                    break

                processed = process_wildchat_sample(sample, tokenizer, model_filter)
                if processed:
                    samples.append(processed)
                    pbar.update(1)

            pbar.close()
        except Exception as e:
            print(f"Error processing WildChat: {e}")

    # Process LMSYS if needed
    if dataset_source in ["lmsys", "both"] and len(samples) < max_samples:
        remaining = max_samples - len(samples)
        print(f"\nProcessing LMSYS dataset (need {remaining} more samples)...")

        try:
            dataset = load_lmsys_dataset(streaming=True)

            pbar = tqdm(total=remaining, desc="LMSYS")
            for sample in dataset:
                if len(samples) >= max_samples:
                    break

                processed_list = process_lmsys_sample(sample, tokenizer, model_filter)
                for processed in processed_list:
                    if len(samples) >= max_samples:
                        break
                    samples.append(processed)
                    pbar.update(1)

            pbar.close()
        except Exception as e:
            print(f"Error processing LMSYS: {e}")

    if not samples:
        print("No samples collected! Check your filters and dataset access.")
        return

    print(f"\nCollected {len(samples)} samples")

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
    print("Dataset Statistics:")
    print("=" * 50)

    lengths = [s["output_length"] for s in samples]
    import numpy as np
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
    bins = [1, 10, 50, 100, 200, 500, 1000, 2000, 4000, 8192]
    for i in range(len(bins) - 1):
        count = np.sum((lengths >= bins[i]) & (lengths < bins[i+1]))
        print(f"  {bins[i]:4d}-{bins[i+1]:4d}: {count:6d} ({100*count/len(samples):5.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare training data for DistilBERT API encoder"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/api_train.jsonl",
        help="Output JSONL file path"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=50000,
        help="Maximum number of samples to collect"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Filter for specific model (e.g., 'gpt-4', 'gpt-3.5', 'claude')"
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["wildchat", "lmsys", "both"],
        default="wildchat",
        help="Dataset source to use"
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of data for validation"
    )

    args = parser.parse_args()

    prepare_data(
        output_path=args.output,
        max_samples=args.max_samples,
        model_filter=args.model,
        dataset_source=args.source,
        val_split=args.val_split
    )


if __name__ == "__main__":
    main()

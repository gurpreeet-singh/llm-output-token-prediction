#!/usr/bin/env python3
"""
Data collection script for generating training data from LLMs.

Usage:
    # Collect from open-source model
    python scripts/collect_data.py --model qwen --prompts prompts.txt --output data/train.jsonl

    # Collect from API model (requires API keys)
    python scripts/collect_data.py --model gpt-4 --prompts prompts.txt --output data/train.jsonl
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional
import torch
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))


def load_prompts(path: str) -> List[str]:
    """Load prompts from a text file."""
    with open(path, 'r') as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts


def generate_with_hf_model(
    model_name: str,
    prompts: List[str],
    temperature: float = 1.0,
    max_new_tokens: int = 2048,
    device: str = "cuda"
) -> List[dict]:
    """
    Generate responses using a HuggingFace model.

    Args:
        model_name: Model identifier
        prompts: List of prompts
        temperature: Sampling temperature
        max_new_tokens: Maximum new tokens to generate
        device: Device to use

    Returns:
        List of data samples
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map=device
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = []

    for prompt in tqdm(prompts, desc="Generating"):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id
            )

        # Calculate output length (excluding input)
        input_length = inputs["input_ids"].size(1)
        output_length = outputs.size(1) - input_length

        samples.append({
            "prompt": prompt,
            "output_length": output_length,
            "model": model_name,
            "temperature": temperature
        })

    return samples


def generate_with_openai(
    prompts: List[str],
    model: str = "gpt-4",
    temperature: float = 1.0
) -> List[dict]:
    """
    Generate responses using OpenAI API.

    Args:
        prompts: List of prompts
        model: Model name
        temperature: Sampling temperature

    Returns:
        List of data samples
    """
    try:
        import openai
    except ImportError:
        logger.error("openai package not installed. Run: pip install openai")
        return []

    client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    samples = []

    for prompt in tqdm(prompts, desc=f"Generating with {model}"):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature
            )

            output_tokens = response.usage.completion_tokens

            samples.append({
                "prompt": prompt,
                "output_length": output_tokens,
                "model": model,
                "temperature": temperature
            })
        except Exception as e:
            logger.warning(f"Error generating response: {e}")
            continue

    return samples


def generate_with_anthropic(
    prompts: List[str],
    model: str = "claude-3-sonnet-20240229",
    temperature: float = 1.0
) -> List[dict]:
    """
    Generate responses using Anthropic API.

    Args:
        prompts: List of prompts
        model: Model name
        temperature: Sampling temperature

    Returns:
        List of data samples
    """
    try:
        import anthropic
    except ImportError:
        logger.error("anthropic package not installed. Run: pip install anthropic")
        return []

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    samples = []

    for prompt in tqdm(prompts, desc=f"Generating with {model}"):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=2048,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}]
            )

            output_tokens = response.usage.output_tokens

            samples.append({
                "prompt": prompt,
                "output_length": output_tokens,
                "model": model,
                "temperature": temperature
            })
        except Exception as e:
            logger.warning(f"Error generating response: {e}")
            continue

    return samples


def main():
    parser = argparse.ArgumentParser(description="Collect training data from LLMs")

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model to use (e.g., qwen, llama, gpt-4, claude-3)"
    )
    parser.add_argument(
        "--prompts",
        type=str,
        required=True,
        help="Path to prompts file (one per line)"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for collected data"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for local models"
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing output file"
    )

    args = parser.parse_args()

    # Setup logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    # Load prompts
    prompts = load_prompts(args.prompts)
    logger.info(f"Loaded {len(prompts)} prompts")

    # Generate based on model type
    model_lower = args.model.lower()

    if "gpt" in model_lower:
        samples = generate_with_openai(
            prompts=prompts,
            model=args.model,
            temperature=args.temperature
        )
    elif "claude" in model_lower:
        samples = generate_with_anthropic(
            prompts=prompts,
            model=args.model,
            temperature=args.temperature
        )
    else:
        # Assume HuggingFace model
        model_mapping = {
            "qwen": "Qwen/Qwen2.5-7B-Instruct",
            "llama": "meta-llama/Meta-Llama-3-8B-Instruct",
        }
        model_name = model_mapping.get(model_lower, args.model)

        samples = generate_with_hf_model(
            model_name=model_name,
            prompts=prompts,
            temperature=args.temperature,
            max_new_tokens=args.max_tokens,
            device=args.device
        )

    logger.info(f"Collected {len(samples)} samples")

    # Save to output file
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mode = 'a' if args.append else 'w'
    with open(output_path, mode) as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')

    logger.info(f"Saved to {output_path}")


if __name__ == "__main__":
    main()

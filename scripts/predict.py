#!/usr/bin/env python3
"""
GPT-4o Output Token Prediction - Inference Script

Usage:
    python scripts/predict.py "Your prompt here"
    python scripts/predict.py --interactive
    python scripts/predict.py -i
    echo "Your prompt" | python scripts/predict.py --stdin
"""

import argparse
import sys
import os
import warnings
from pathlib import Path

# Suppress warnings and verbose output
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

# Suppress transformers logging
import logging
logging.getLogger('transformers').setLevel(logging.ERROR)
logging.getLogger('safetensors').setLevel(logging.ERROR)

from transformers import AutoTokenizer
from src.models.encoders.api_encoder import APILengthPredictor


class TokenPredictor:
    """GPT-4o output token length predictor."""

    def __init__(self, checkpoint_path: str, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.config = checkpoint['config']

        # Suppress output during model loading
        import io
        from contextlib import redirect_stderr

        with redirect_stderr(io.StringIO()):
            # Create model
            self.model = APILengthPredictor(
                encoder_model=self.config['encoder'],
                num_bins=self.config['num_bins'],
                hidden_dims=[512, 256],
                include_sampling_params=self.config.get('include_sampling_params', False),
                device=self.device
            )

            # Load weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.model.to(self.device)

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.config['encoder'])

        # Calculate bin edges for predictions
        num_bins = self.config['num_bins']
        self.bin_edges = np.exp(np.linspace(np.log(1), np.log(16384), num_bins + 1))
        self.bin_centers = [(self.bin_edges[i] + self.bin_edges[i+1]) / 2 for i in range(num_bins)]

    def predict(self, prompt: str) -> dict:
        """Predict output tokens for a prompt."""
        with torch.no_grad():
            # Tokenize
            inputs = self.tokenizer(
                prompt,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=self.config.get('max_length', 512)
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Forward pass
            logits = self.model(inputs['input_ids'], inputs['attention_mask'])
            probs = torch.softmax(logits, dim=-1)

            # Get predictions
            pred_bin = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_bin].item()

            # Expected value (weighted average)
            expected_tokens = sum(p * c for p, c in zip(probs[0].tolist(), self.bin_centers))

            # Get bin range
            bin_low = int(self.bin_edges[pred_bin])
            bin_high = int(self.bin_edges[pred_bin + 1])

            return {
                "predicted_tokens": int(expected_tokens),
                "confidence": confidence,
                "confidence_pct": f"{confidence * 100:.1f}%",
                "likely_range": f"{bin_low}-{bin_high}",
                "top_bin": pred_bin
            }


def main():
    parser = argparse.ArgumentParser(
        description="GPT-4o Output Token Predictor"
    )

    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="Prompt to predict output length for"
    )
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        default="checkpoints/gpt4o_encoder/best_model.pt",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Interactive mode - enter prompts one by one"
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read prompt from stdin"
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use"
    )
    parser.add_argument(
        "--json", "-j",
        action="store_true",
        help="Output as JSON"
    )

    args = parser.parse_args()

    # Check if model exists
    if not Path(args.checkpoint).exists():
        print(f"Error: Model not found at {args.checkpoint}")
        print("Train a model first or specify correct path with --checkpoint")
        sys.exit(1)

    # Load model
    print(f"Loading model from {args.checkpoint}...", end=" ", flush=True)
    predictor = TokenPredictor(args.checkpoint, args.device)
    print("Done!")
    print(f"Device: {predictor.device}\n")

    if args.interactive or (not args.prompt and not args.stdin):
        # Interactive mode
        print("=" * 55)
        print("  GPT-4o Output Token Predictor - Interactive Mode")
        print("=" * 55)
        print("Enter prompts to predict output tokens.")
        print("Type 'quit' or 'exit' to stop.\n")

        while True:
            try:
                prompt = input("Prompt> ").strip()
                if not prompt:
                    continue

                if prompt.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break

                result = predictor.predict(prompt)

                print()
                print(f"  Predicted Tokens: {result['predicted_tokens']}")
                print(f"  Confidence:       {result['confidence_pct']}")
                print(f"  Token Range:      {result['likely_range']}")
                print()

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")

    elif args.stdin:
        # Read from stdin
        prompt = sys.stdin.read().strip()
        if prompt:
            result = predictor.predict(prompt)
            if args.json:
                import json
                print(json.dumps({
                    'prompt': prompt[:200],
                    'predicted_tokens': result['predicted_tokens'],
                    'confidence': result['confidence'],
                    'token_range': result['likely_range']
                }))
            else:
                print(f"Predicted Tokens: {result['predicted_tokens']}")
                print(f"Confidence: {result['confidence_pct']}")
                print(f"Token Range: {result['likely_range']}")

    elif args.prompt:
        # Single prompt from command line
        result = predictor.predict(args.prompt)

        if args.json:
            import json
            print(json.dumps({
                'prompt': args.prompt[:200],
                'predicted_tokens': result['predicted_tokens'],
                'confidence': result['confidence'],
                'token_range': result['likely_range']
            }))
        else:
            print()
            print("=" * 55)
            print("  GPT-4o Output Token Prediction")
            print("=" * 55)
            print(f"Prompt: {args.prompt[:80]}{'...' if len(args.prompt) > 80 else ''}")
            print("-" * 55)
            print(f"Predicted Tokens: {result['predicted_tokens']}")
            print(f"Confidence:       {result['confidence_pct']}")
            print(f"Token Range:      {result['likely_range']}")
            print("=" * 55)
            print()


if __name__ == "__main__":
    main()

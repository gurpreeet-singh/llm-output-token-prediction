#!/usr/bin/env python3
"""
Evaluation script for length prediction models.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --data data/test.jsonl
"""

import argparse
import json
import sys
from pathlib import Path
import torch
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.bin_utils import LengthBinner
from src.data.dataset import LengthPredictionDataset, APIEncoderDataset, create_dataloader
from src.inference.predictor import load_predictor
from src.training.metrics import PredictionMetrics, compute_calibration_error
from transformers import AutoTokenizer


def evaluate(
    predictor,
    dataloader,
    binner: LengthBinner,
    device: str = "cuda"
) -> dict:
    """
    Run evaluation on a dataset.

    Args:
        predictor: LengthPredictor instance
        dataloader: DataLoader with test data
        binner: LengthBinner for metrics
        device: Device to use

    Returns:
        Dictionary of metrics
    """
    metrics = PredictionMetrics(binner)

    all_true = []
    all_pred = []
    all_probs = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        true_lengths = batch["true_length"]

        # Get predictions
        with torch.no_grad():
            if hasattr(predictor.model, "forward"):
                logits = predictor.model(input_ids, attention_mask)
                probs = torch.softmax(logits, dim=-1)
            else:
                result = predictor.predict(
                    texts=[predictor.model.encoder.text_encoder.tokenizer.decode(ids)
                           for ids in input_ids],
                    return_distribution=True
                )
                probs = result["bin_distribution"]
                logits = torch.log(probs + 1e-10)

        # Update metrics
        metrics.update(logits.cpu(), true_lengths)

        all_true.extend(true_lengths.tolist())
        all_pred.extend(metrics.predictions[-len(true_lengths):])
        all_probs.append(probs.cpu())

    # Compute final metrics
    results = metrics.compute()

    # Compute calibration error
    all_probs = torch.cat(all_probs, dim=0)
    all_true_tensor = torch.tensor(all_true)
    ece = compute_calibration_error(all_probs, all_true_tensor, binner)
    results["ece"] = ece

    # Compute metrics by length range
    range_metrics = metrics.compute_by_length_range()
    results["by_range"] = range_metrics

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate length prediction model")

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to test data"
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["api", "egtp"],
        default="api",
        help="Model type"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for results"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use"
    )

    args = parser.parse_args()

    # Setup logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    # Load predictor
    logger.info(f"Loading model from {args.checkpoint}")
    predictor = load_predictor(args.checkpoint, device=args.device)

    # Get tokenizer
    if args.model_type == "api":
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        max_length = 512
    else:
        tokenizer = predictor.model.tokenizer
        max_length = 8192

    # Create binner
    binner = predictor.binner

    # Create dataset
    logger.info(f"Loading test data from {args.data}")
    if args.model_type == "api":
        dataset = APIEncoderDataset(
            data_path=args.data,
            tokenizer=tokenizer,
            binner=binner,
            max_length=max_length
        )
    else:
        dataset = LengthPredictionDataset(
            data_path=args.data,
            tokenizer=tokenizer,
            binner=binner,
            max_length=max_length
        )

    dataloader = create_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    logger.info(f"Test set size: {len(dataset)}")

    # Run evaluation
    results = evaluate(predictor, dataloader, binner, args.device)

    # Print results
    logger.info("\n" + "=" * 50)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(f"MAE: {results['mae']:.2f} tokens")
    logger.info(f"RMSE: {results['rmse']:.2f} tokens")
    logger.info(f"MAPE: {results['mape']:.2f}%")
    logger.info(f"Bin Accuracy: {results['bin_accuracy']*100:.2f}%")
    logger.info(f"Bin Accuracy (±1): {results['bin_accuracy_within_1']*100:.2f}%")
    logger.info(f"ECE: {results['ece']:.4f}")
    logger.info(f"Mean Bias: {results['mean_bias']:.2f} tokens")

    if "by_range" in results:
        logger.info("\nMetrics by Length Range:")
        for range_name, range_metrics in results["by_range"].items():
            logger.info(f"  {range_name}: MAE={range_metrics['mae']:.2f}, "
                       f"RMSE={range_metrics['rmse']:.2f}, "
                       f"n={range_metrics['count']}")

    # Save results
    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()

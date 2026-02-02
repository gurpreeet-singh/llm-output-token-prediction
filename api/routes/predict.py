"""
Prediction endpoints for the API.
"""

from fastapi import APIRouter, HTTPException, Depends
from typing import Dict, Any
import torch
import torch.nn.functional as F

from api.schemas.request import (
    PredictRequest,
    BatchPredictRequest,
    CostEstimateRequest
)
from api.schemas.response import (
    PredictResponse,
    BatchPredictResponse,
    CostEstimateResponse,
    CostBreakdown,
    ModelInfoResponse,
    BinInfo
)

router = APIRouter(prefix="/predict", tags=["prediction"])


# Global state - will be initialized by main.py
_predictor = None
_binner = None
_tokenizer = None
_pricing = None


def get_predictor():
    """Dependency to get the predictor."""
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Predictor not initialized"
        )
    return _predictor


def get_binner():
    """Dependency to get the binner."""
    if _binner is None:
        raise HTTPException(
            status_code=503,
            detail="Binner not initialized"
        )
    return _binner


def get_tokenizer():
    """Dependency to get the tokenizer."""
    if _tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Tokenizer not initialized"
        )
    return _tokenizer


def get_pricing():
    """Dependency to get pricing config."""
    if _pricing is None:
        return {}
    return _pricing


def init_dependencies(predictor, binner, tokenizer, pricing: Dict[str, Dict[str, float]]):
    """Initialize global dependencies."""
    global _predictor, _binner, _tokenizer, _pricing
    _predictor = predictor
    _binner = binner
    _tokenizer = tokenizer
    _pricing = pricing


@router.post("/single", response_model=PredictResponse)
async def predict_single(
    request: PredictRequest,
    predictor=Depends(get_predictor),
    binner=Depends(get_binner)
):
    """
    Predict output token count for a single prompt.
    """
    try:
        # Run prediction
        with torch.no_grad():
            result = predictor.predict(
                texts=request.prompt,
                binner=binner,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p
            )

        # Extract values
        predicted_tokens = int(result["predicted_tokens"].item())
        confidence = float(result["confidence"].item())

        # Prepare bin distribution if requested
        bin_distribution = None
        if request.return_distribution:
            bin_distribution = result["bin_distribution"].squeeze().tolist()

        return PredictResponse(
            predicted_tokens=predicted_tokens,
            confidence=confidence,
            bin_distribution=bin_distribution,
            model=request.model,
            prediction_method=request.prediction_method
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch", response_model=BatchPredictResponse)
async def predict_batch(
    request: BatchPredictRequest,
    predictor=Depends(get_predictor),
    binner=Depends(get_binner)
):
    """
    Predict output token counts for multiple prompts.
    """
    try:
        with torch.no_grad():
            result = predictor.predict(
                texts=request.prompts,
                binner=binner,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p
            )

        predictions = []
        for i in range(len(request.prompts)):
            pred_tokens = int(result["predicted_tokens"][i].item())
            conf = float(result["confidence"][i].item())

            bin_dist = None
            if request.return_distribution:
                bin_dist = result["bin_distribution"][i].tolist()

            predictions.append(PredictResponse(
                predicted_tokens=pred_tokens,
                confidence=conf,
                bin_distribution=bin_dist,
                model=request.model,
                prediction_method="expected"
            ))

        total_tokens = sum(p.predicted_tokens for p in predictions)
        avg_confidence = sum(p.confidence for p in predictions) / len(predictions)

        return BatchPredictResponse(
            predictions=predictions,
            total_predicted_tokens=total_tokens,
            avg_confidence=avg_confidence
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/cost-estimate", response_model=CostEstimateResponse)
async def estimate_cost(
    request: CostEstimateRequest,
    predictor=Depends(get_predictor),
    binner=Depends(get_binner),
    tokenizer=Depends(get_tokenizer),
    pricing=Depends(get_pricing)
):
    """
    Estimate cost for a prompt based on predicted output length.
    """
    try:
        # Get prediction
        with torch.no_grad():
            result = predictor.predict(
                texts=request.prompt,
                binner=binner,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p
            )

        predicted_tokens = int(result["predicted_tokens"].item())
        confidence = float(result["confidence"].item())

        # Count input tokens
        input_tokens = len(tokenizer.encode(request.prompt))

        # Get pricing for model
        model_pricing = pricing.get(request.model, {"input": 0.0, "output": 0.0})
        input_price_per_1k = model_pricing.get("input", 0.0)
        output_price_per_1k = model_pricing.get("output", 0.0)

        # Calculate costs
        input_cost = (input_tokens / 1000) * input_price_per_1k
        output_cost = (predicted_tokens / 1000) * output_price_per_1k
        total_cost = input_cost + output_cost

        cost_breakdown = CostBreakdown(
            input_tokens=input_tokens,
            predicted_output_tokens=predicted_tokens,
            input_cost=round(input_cost, 6),
            output_cost=round(output_cost, 6),
            total_cost=round(total_cost, 6)
        )

        # Calculate cost range if requested
        cost_range = None
        if request.include_confidence_interval:
            from src.data.bin_utils import get_confidence_interval

            probs = result["bin_distribution"]
            lower, upper = get_confidence_interval(
                probs, binner, request.confidence_level
            )

            lower_tokens = int(lower.item())
            upper_tokens = int(upper.item())

            lower_cost = input_cost + (lower_tokens / 1000) * output_price_per_1k
            upper_cost = input_cost + (upper_tokens / 1000) * output_price_per_1k

            cost_range = {
                "min_tokens": lower_tokens,
                "max_tokens": upper_tokens,
                "min_cost": round(lower_cost, 6),
                "max_cost": round(upper_cost, 6)
            }

        return CostEstimateResponse(
            predicted_tokens=predicted_tokens,
            confidence=confidence,
            estimated_cost=round(total_cost, 6),
            cost_breakdown=cost_breakdown,
            cost_range=cost_range,
            model=request.model,
            pricing_per_1k_tokens={
                "input": input_price_per_1k,
                "output": output_price_per_1k
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models", response_model=ModelInfoResponse)
async def get_model_info(binner=Depends(get_binner)):
    """
    Get information about available models and configuration.
    """
    available_models = [
        "qwen2.5-7b-instruct",
        "qwen2.5-3b-instruct",
        "llama-3-8b-instruct",
        "gpt-4",
        "gpt-4-turbo",
        "gpt-3.5-turbo",
        "claude-3-opus",
        "claude-3-sonnet",
        "claude-3-haiku"
    ]

    loaded_models = []
    if _predictor is not None:
        loaded_models = ["api-encoder"]  # Will be updated based on actual loaded models

    bin_info = BinInfo(
        num_bins=binner.num_bins,
        bin_edges=binner.bin_edges.tolist(),
        bin_centers=binner.bin_centers.tolist(),
        scale=binner.scale
    )

    return ModelInfoResponse(
        available_models=available_models,
        loaded_models=loaded_models,
        bin_info=bin_info,
        supported_features={
            "egtp": True,
            "plp": False,  # Not yet implemented
            "api_encoder": True,
            "sampling_params": True
        }
    )

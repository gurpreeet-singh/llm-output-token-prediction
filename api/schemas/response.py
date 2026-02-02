"""
Pydantic response models for the prediction API.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class PredictResponse(BaseModel):
    """Response model for single prediction."""

    predicted_tokens: int = Field(
        ...,
        description="Predicted number of output tokens"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for the prediction"
    )
    bin_distribution: Optional[List[float]] = Field(
        default=None,
        description="Probability distribution over length bins"
    )
    model: str = Field(
        ...,
        description="Model used for prediction"
    )
    prediction_method: str = Field(
        default="expected",
        description="Method used for point prediction"
    )


class BatchPredictResponse(BaseModel):
    """Response model for batch predictions."""

    predictions: List[PredictResponse] = Field(
        ...,
        description="List of predictions"
    )
    total_predicted_tokens: int = Field(
        ...,
        description="Sum of all predicted tokens"
    )
    avg_confidence: float = Field(
        ...,
        description="Average confidence across predictions"
    )


class CostBreakdown(BaseModel):
    """Detailed cost breakdown."""

    input_tokens: int = Field(
        ...,
        description="Number of input tokens"
    )
    predicted_output_tokens: int = Field(
        ...,
        description="Predicted number of output tokens"
    )
    input_cost: float = Field(
        ...,
        description="Cost for input tokens in USD"
    )
    output_cost: float = Field(
        ...,
        description="Cost for output tokens in USD"
    )
    total_cost: float = Field(
        ...,
        description="Total estimated cost in USD"
    )


class CostEstimateResponse(BaseModel):
    """Response model for cost estimation."""

    predicted_tokens: int = Field(
        ...,
        description="Predicted number of output tokens"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Prediction confidence"
    )
    estimated_cost: float = Field(
        ...,
        description="Estimated total cost in USD"
    )
    cost_breakdown: CostBreakdown = Field(
        ...,
        description="Detailed cost breakdown"
    )
    cost_range: Optional[Dict[str, float]] = Field(
        default=None,
        description="Cost range based on confidence interval (min, max)"
    )
    model: str = Field(
        ...,
        description="Target model for cost estimation"
    )
    pricing_per_1k_tokens: Dict[str, float] = Field(
        ...,
        description="Pricing used for estimation (input/output per 1K tokens)"
    )


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str = Field(
        default="healthy",
        description="Service status"
    )
    version: str = Field(
        ...,
        description="API version"
    )
    gpu_available: bool = Field(
        ...,
        description="Whether GPU is available"
    )
    gpu_info: Optional[Dict[str, Any]] = Field(
        default=None,
        description="GPU information if requested"
    )
    model_info: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Loaded model information if requested"
    )
    loaded_models: List[str] = Field(
        default=[],
        description="List of currently loaded models"
    )


class ErrorResponse(BaseModel):
    """Response model for errors."""

    error: str = Field(
        ...,
        description="Error type"
    )
    message: str = Field(
        ...,
        description="Error message"
    )
    details: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional error details"
    )


class BinInfo(BaseModel):
    """Information about prediction bins."""

    num_bins: int = Field(
        ...,
        description="Number of bins"
    )
    bin_edges: List[float] = Field(
        ...,
        description="Bin edge values"
    )
    bin_centers: List[float] = Field(
        ...,
        description="Bin center values"
    )
    scale: str = Field(
        ...,
        description="Binning scale (linear or log)"
    )


class ModelInfoResponse(BaseModel):
    """Response model for model information."""

    available_models: List[str] = Field(
        ...,
        description="List of available model names"
    )
    loaded_models: List[str] = Field(
        ...,
        description="Currently loaded models"
    )
    bin_info: BinInfo = Field(
        ...,
        description="Binning configuration"
    )
    supported_features: Dict[str, bool] = Field(
        ...,
        description="Supported features for each model type"
    )

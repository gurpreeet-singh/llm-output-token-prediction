"""
Pydantic request models for the prediction API.
"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Literal


class PredictRequest(BaseModel):
    """Request model for single prediction."""

    prompt: str = Field(
        ...,
        description="The input prompt to predict output length for",
        min_length=1,
        max_length=100000
    )
    model: str = Field(
        default="qwen2.5-7b-instruct",
        description="Target model for prediction"
    )
    temperature: float = Field(
        default=1.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature"
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Top-k sampling parameter"
    )
    top_p: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Top-p (nucleus) sampling parameter"
    )
    return_distribution: bool = Field(
        default=False,
        description="Whether to return the full bin distribution"
    )
    prediction_method: Literal["expected", "argmax"] = Field(
        default="expected",
        description="Method for converting distribution to point prediction"
    )

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        """Normalize model name."""
        return v.lower().replace(" ", "-")


class BatchPredictRequest(BaseModel):
    """Request model for batch predictions."""

    prompts: List[str] = Field(
        ...,
        description="List of prompts to predict",
        min_length=1,
        max_length=100
    )
    model: str = Field(
        default="qwen2.5-7b-instruct",
        description="Target model for prediction"
    )
    temperature: float = Field(
        default=1.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature"
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Top-k sampling parameter"
    )
    top_p: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Top-p sampling parameter"
    )
    return_distribution: bool = Field(
        default=False,
        description="Whether to return bin distributions"
    )


class CostEstimateRequest(BaseModel):
    """Request model for cost estimation."""

    prompt: str = Field(
        ...,
        description="Input prompt",
        min_length=1
    )
    model: str = Field(
        ...,
        description="Target model for cost estimation"
    )
    temperature: float = Field(
        default=1.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature"
    )
    top_k: Optional[int] = Field(
        default=None,
        description="Top-k sampling parameter"
    )
    top_p: Optional[float] = Field(
        default=None,
        description="Top-p sampling parameter"
    )
    include_confidence_interval: bool = Field(
        default=True,
        description="Include cost range based on prediction confidence"
    )
    confidence_level: float = Field(
        default=0.9,
        ge=0.5,
        le=0.99,
        description="Confidence level for interval estimation"
    )


class HealthCheckRequest(BaseModel):
    """Optional request parameters for health check."""

    include_gpu_info: bool = Field(
        default=False,
        description="Include GPU memory information"
    )
    include_model_info: bool = Field(
        default=False,
        description="Include loaded model information"
    )

"""
FastAPI application for LLM output token prediction.

Uses EGTP (Entropy-Guided Token Pooling) with Llama-3-8B-Instruct by default.

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8000

With auto-reload for development:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

import torch
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.routes import predict
from api.schemas.response import HealthResponse, ErrorResponse
from src.data.bin_utils import LengthBinner
from src.models.egtp import create_egtp_model, DEFAULT_MODEL, ALTERNATIVE_MODEL

# Global state
app_state = {
    "predictor": None,
    "binner": None,
    "tokenizer": None,
    "pricing": None,
    "config": None,
    "model_name": None
}


def setup_gpu():
    """Configure GPU settings for L4 GPU."""
    if torch.cuda.is_available():
        # Enable TF32 for Ada Lovelace architecture
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    else:
        logger.warning("CUDA not available, running on CPU")


def load_config() -> dict:
    """Load inference configuration."""
    config_path = Path(__file__).parent.parent / "configs" / "inference_config.yaml"

    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    # Default config for EGTP with Llama
    return {
        "model": {
            "name": DEFAULT_MODEL,
            "type": "egtp"
        },
        "bins": {"num_bins": 20, "min_length": 1, "max_length": 8192, "scale": "log"},
        "pricing": {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
            "claude-3-opus": {"input": 0.015, "output": 0.075},
            "claude-3-sonnet": {"input": 0.003, "output": 0.015},
            "claude-3-haiku": {"input": 0.00025, "output": 0.00125},
            "llama-3-8b": {"input": 0.0, "output": 0.0},
            "qwen2.5-7b": {"input": 0.0, "output": 0.0}
        }
    }


def load_model(config: dict, device: str = "cuda"):
    """Load the EGTP prediction model."""
    checkpoint_path = config.get("model", {}).get("checkpoint_path")
    model_name = config.get("model", {}).get("name", DEFAULT_MODEL)

    # Create binner
    bins_config = config.get("bins", {})
    binner = LengthBinner(
        num_bins=bins_config.get("num_bins", 20),
        min_length=bins_config.get("min_length", 1),
        max_length=bins_config.get("max_length", 8192),
        scale=bins_config.get("scale", "log")
    )

    logger.info(f"Loading EGTP model: {model_name}")

    # Create EGTP predictor
    predictor = create_egtp_model(
        model_name=model_name,
        num_bins=bins_config.get("num_bins", 20),
        device=device if torch.cuda.is_available() else "cpu",
        compile_model=config.get("gpu", {}).get("compile_model", True),
        hidden_dims=[512, 256],
        dropout=0.1
    )

    # Load checkpoint if available
    if checkpoint_path and Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if "model_state_dict" in checkpoint:
            predictor.prediction_head.load_state_dict(checkpoint["model_state_dict"])
        else:
            predictor.prediction_head.load_state_dict(checkpoint)
        logger.info(f"Loaded checkpoint from {checkpoint_path}")

    predictor.eval()

    return predictor, binner, model_name


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting LLM Output Token Prediction API (EGTP Mode)...")

    setup_gpu()

    # Load config
    config = load_config()
    app_state["config"] = config
    app_state["pricing"] = config.get("pricing", {})

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Load model
    try:
        predictor, binner, model_name = load_model(config, device)
        app_state["predictor"] = predictor
        app_state["binner"] = binner
        app_state["tokenizer"] = predictor.tokenizer
        app_state["model_name"] = model_name

        # Initialize route dependencies
        predict.init_dependencies(
            predictor=predictor,
            binner=binner,
            tokenizer=app_state["tokenizer"],
            pricing=app_state["pricing"]
        )

        logger.info(f"Model loaded successfully: {model_name}")

    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        # Continue without model - health check will show unavailable

    yield

    # Shutdown
    logger.info("Shutting down...")
    if app_state["predictor"] is not None:
        del app_state["predictor"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Create FastAPI app
app = FastAPI(
    title="LLM Output Token Prediction API",
    description="""
    Predict LLM output token counts using EGTP (Entropy-Guided Token Pooling).

    Based on the ICLR 2026 paper "Predicting LLM Output Length via Entropy-Guided Representations".

    **Default Model:** Llama-3-8B-Instruct
    **Alternative:** Qwen2.5-7B-Instruct

    Supports:
    - Single and batch predictions
    - Cost estimation for various LLM providers
    - Confidence intervals
    """,
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(predict.router)


@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information."""
    return {
        "name": "LLM Output Token Prediction API",
        "version": "1.0.0",
        "mode": "EGTP",
        "model": app_state.get("model_name", "not loaded"),
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check(include_gpu_info: bool = False, include_model_info: bool = False):
    """Health check endpoint."""
    gpu_available = torch.cuda.is_available()

    gpu_info = None
    if include_gpu_info and gpu_available:
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "memory_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
            "memory_allocated_gb": torch.cuda.memory_allocated(0) / 1e9,
            "memory_cached_gb": torch.cuda.memory_reserved(0) / 1e9
        }

    model_info = None
    if include_model_info and app_state["predictor"] is not None:
        model_info = {
            "model": app_state["model_name"],
            "type": "EGTP",
            "num_bins": app_state["binner"].num_bins if app_state["binner"] else 20,
            "device": str(next(app_state["predictor"].parameters()).device),
            "hidden_size": app_state["predictor"].llm.config.hidden_size
        }

    loaded_models = []
    if app_state["predictor"] is not None:
        loaded_models.append(app_state["model_name"])

    status = "healthy" if app_state["predictor"] is not None else "degraded"

    return HealthResponse(
        status=status,
        version="1.0.0",
        gpu_available=gpu_available,
        gpu_info=gpu_info,
        model_info=model_info,
        loaded_models=loaded_models
    )


@app.get("/pricing")
async def get_pricing():
    """Get current pricing configuration."""
    return app_state.get("pricing", {})


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return ErrorResponse(
        error=exc.detail if isinstance(exc.detail, str) else "Error",
        message=str(exc.detail),
        details={"status_code": exc.status_code}
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8000))

    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        reload=False,
        workers=1
    )

"""
GPU utilities and optimizations for L4 GPU.
"""

import torch
import gc
from typing import Optional, Dict, Any
from loguru import logger


def setup_gpu_optimizations(
    use_tf32: bool = True,
    enable_cudnn_benchmark: bool = True
):
    """
    Configure GPU optimizations for L4 (Ada Lovelace architecture).

    Args:
        use_tf32: Enable TF32 for faster matrix operations
        enable_cudnn_benchmark: Enable cuDNN autotuning
    """
    if not torch.cuda.is_available():
        logger.warning("CUDA not available, skipping GPU optimizations")
        return

    # TF32 - supported on Ada Lovelace (L4)
    if use_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logger.info("TF32 enabled for matrix operations")

    # cuDNN benchmark mode
    if enable_cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
        logger.info("cuDNN benchmark mode enabled")

    # Set memory allocator settings for better efficiency
    if hasattr(torch.cuda, 'memory'):
        # Enable memory efficient attention if available
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)


def get_gpu_info() -> Dict[str, Any]:
    """
    Get GPU information.

    Returns:
        Dictionary with GPU details
    """
    if not torch.cuda.is_available():
        return {"available": False}

    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)

    return {
        "available": True,
        "device_id": device,
        "name": props.name,
        "total_memory_gb": props.total_memory / 1e9,
        "major": props.major,
        "minor": props.minor,
        "multi_processor_count": props.multi_processor_count,
        "memory_allocated_gb": torch.cuda.memory_allocated(device) / 1e9,
        "memory_reserved_gb": torch.cuda.memory_reserved(device) / 1e9
    }


def get_optimal_batch_size(
    model_memory_gb: float,
    sample_memory_gb: float,
    max_batch_size: int = 64,
    safety_margin: float = 0.8
) -> int:
    """
    Calculate optimal batch size based on available GPU memory.

    Args:
        model_memory_gb: Estimated model memory in GB
        sample_memory_gb: Estimated memory per sample in GB
        max_batch_size: Maximum allowed batch size
        safety_margin: Fraction of available memory to use

    Returns:
        Recommended batch size
    """
    if not torch.cuda.is_available():
        return 1

    info = get_gpu_info()
    total_memory = info["total_memory_gb"]
    available = (total_memory - model_memory_gb) * safety_margin

    batch_size = int(available / sample_memory_gb)
    return max(1, min(batch_size, max_batch_size))


def clear_gpu_memory():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def log_gpu_memory(prefix: str = ""):
    """Log current GPU memory usage."""
    if not torch.cuda.is_available():
        return

    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    max_allocated = torch.cuda.max_memory_allocated() / 1e9

    logger.debug(
        f"{prefix}GPU Memory: "
        f"allocated={allocated:.2f}GB, "
        f"reserved={reserved:.2f}GB, "
        f"max_allocated={max_allocated:.2f}GB"
    )


class GPUMemoryTracker:
    """Context manager for tracking GPU memory usage."""

    def __init__(self, label: str = ""):
        self.label = label
        self.start_allocated = 0
        self.start_reserved = 0

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.start_allocated = torch.cuda.memory_allocated()
            self.start_reserved = torch.cuda.memory_reserved()
        return self

    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            end_allocated = torch.cuda.memory_allocated()
            end_reserved = torch.cuda.memory_reserved()

            delta_allocated = (end_allocated - self.start_allocated) / 1e6
            delta_reserved = (end_reserved - self.start_reserved) / 1e6

            logger.debug(
                f"[{self.label}] Memory delta: "
                f"allocated={delta_allocated:+.2f}MB, "
                f"reserved={delta_reserved:+.2f}MB"
            )


def compile_model_for_inference(
    model: torch.nn.Module,
    mode: str = "reduce-overhead"
) -> torch.nn.Module:
    """
    Compile model with torch.compile for faster inference.

    Args:
        model: PyTorch model
        mode: Compilation mode ("default", "reduce-overhead", "max-autotune")

    Returns:
        Compiled model
    """
    if not hasattr(torch, 'compile'):
        logger.warning("torch.compile not available, returning original model")
        return model

    try:
        compiled = torch.compile(model, mode=mode)
        logger.info(f"Model compiled with mode={mode}")
        return compiled
    except Exception as e:
        logger.warning(f"Failed to compile model: {e}")
        return model


def get_recommended_dtype() -> torch.dtype:
    """
    Get recommended dtype for current GPU.

    Returns:
        Recommended torch dtype
    """
    if not torch.cuda.is_available():
        return torch.float32

    # L4 supports FP16 and BF16 well
    capability = torch.cuda.get_device_capability()

    if capability >= (8, 0):  # Ampere or newer (L4 is Ada Lovelace = 8.9)
        # BF16 is generally preferred on modern GPUs
        return torch.bfloat16
    elif capability >= (7, 0):  # Volta or newer
        return torch.float16
    else:
        return torch.float32


class AutocastContext:
    """Automatic mixed precision context with fallback."""

    def __init__(
        self,
        enabled: bool = True,
        dtype: Optional[torch.dtype] = None
    ):
        self.enabled = enabled and torch.cuda.is_available()
        self.dtype = dtype or get_recommended_dtype()

    def __enter__(self):
        if self.enabled:
            self._autocast = torch.cuda.amp.autocast(dtype=self.dtype)
            return self._autocast.__enter__()
        return self

    def __exit__(self, *args):
        if self.enabled:
            return self._autocast.__exit__(*args)


# Memory estimates for common models (in GB)
MODEL_MEMORY_ESTIMATES = {
    "qwen2.5-7b": 14.0,
    "qwen2.5-3b": 7.0,
    "llama-3-8b": 16.0,
    "distilbert": 0.3,
}


def estimate_model_memory(model_name: str) -> float:
    """
    Estimate GPU memory needed for a model.

    Args:
        model_name: Model identifier

    Returns:
        Estimated memory in GB
    """
    model_name_lower = model_name.lower()

    for key, memory in MODEL_MEMORY_ESTIMATES.items():
        if key in model_name_lower:
            return memory

    # Default estimate based on parameter count heuristic
    # Assume 2 bytes per parameter for FP16
    if "7b" in model_name_lower:
        return 14.0
    elif "13b" in model_name_lower:
        return 26.0
    elif "3b" in model_name_lower:
        return 6.0
    else:
        return 1.0  # Conservative default

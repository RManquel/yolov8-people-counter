"""
gpu_utils.py
GPU/CUDA utilities optimized for NVIDIA Jetson Orin NX + JetPack 5.1.1
"""

import logging
import torch

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU with warning."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        prop = torch.cuda.get_device_properties(device)
        logger.info(
            f"[GPU] Using CUDA device: {prop.name} | "
            f"Total memory: {prop.total_memory / 1e9:.2f} GB | "
            f"Compute capability: {prop.major}.{prop.minor}"
        )
        return device
    else:
        logger.warning("[GPU] CUDA not available. Running on CPU (degraded performance).")
        return torch.device("cpu")


def check_fp16_support(device: torch.device) -> bool:
    """
    Check if the device supports FP16 (half precision).
    Jetson Orin NX has Ampere architecture - full FP16 support.
    """
    if device.type != "cuda":
        return False
    prop = torch.cuda.get_device_properties(device)
    supported = prop.major >= 6  # Pascal and newer support FP16
    logger.info(f"[GPU] FP16 support: {supported}")
    return supported


def set_cuda_optimizations():
    """
    Apply CUDA optimizations best suited for Jetson edge deployment.
    Enables TF32 for matmuls and reduces memory fragmentation.
    """
    if not torch.cuda.is_available():
        return
    # Allow TF32 on Ampere (Orin) for matmul speed
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Deterministic=False for maximum throughput
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    logger.info("[GPU] CUDA optimizations applied (TF32, cuDNN benchmark).")


def log_memory_usage():
    """Log current GPU memory allocated/reserved - useful for profiling."""
    if not torch.cuda.is_available():
        return
    allocated = torch.cuda.memory_allocated() / 1e6
    reserved = torch.cuda.memory_reserved() / 1e6
    logger.debug(f"[GPU] Memory allocated: {allocated:.1f} MB | Reserved: {reserved:.1f} MB")


def clear_cuda_cache():
    """Release unused GPU memory back to allocator."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.debug("[GPU] CUDA cache cleared.")

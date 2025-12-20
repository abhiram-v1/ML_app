"""GPU detection and utility functions for ML training."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Try to import GPU libraries
try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False
    pynvml = None  # type: ignore[assignment, unused-ignore]

try:
    import cuml
    import cudf
    CUML_AVAILABLE = True
except ImportError:
    CUML_AVAILABLE = False
    cuml = None  # type: ignore[assignment, unused-ignore]
    cudf = None  # type: ignore[assignment, unused-ignore]


def detect_gpu() -> Tuple[bool, Optional[str]]:
    """
    Detect if an NVIDIA GPU is available.
    
    Returns:
        Tuple of (is_available, gpu_name_or_error_message)
    """
    if not PYNVML_AVAILABLE:
        return False, "pynvml not installed (pip install pynvml)"
    
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        
        if device_count == 0:
            return False, "No NVIDIA GPU detected"
        
        # Get first GPU info
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name = pynvml.nvmlDeviceGetName(handle).decode('utf-8')
        
        # Check compute capability (cuML requires compute capability >= 5.0)
        compute_cap = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        major, minor = compute_cap
        
        if major < 5:
            return False, f"GPU {gpu_name} has compute capability {major}.{minor}, requires >= 5.0"
        
        return True, gpu_name
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Error detecting GPU: {e}")
        return False, f"Error detecting GPU: {str(e)}"
    finally:
        try:
            if PYNVML_AVAILABLE:
                pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def is_cuml_available() -> bool:
    """Check if cuML is available for GPU training."""
    return CUML_AVAILABLE


def get_gpu_info() -> dict:
    """
    Get detailed GPU information.
    
    Returns:
        Dictionary with GPU information or error message
    """
    is_available, info = detect_gpu()
    cuml_available = is_cuml_available()
    
    result = {
        "gpu_available": is_available,
        "gpu_info": info if is_available else info,  # info is error message if not available
        "cuml_available": cuml_available,
        "can_use_gpu": is_available and cuml_available
    }
    
    if is_available and PYNVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            
            # Get memory info
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            result["memory_total_gb"] = mem_info.total / (1024**3)
            result["memory_free_gb"] = mem_info.free / (1024**3)
            result["memory_used_gb"] = mem_info.used / (1024**3)
            
            # Get compute capability
            compute_cap = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            result["compute_capability"] = f"{compute_cap[0]}.{compute_cap[1]}"
            
            pynvml.nvmlShutdown()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Error getting GPU details: {e}")
            result["error"] = str(e)
    
    return result


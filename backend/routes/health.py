"""
API Health Check and System Diagnostics Router.
"""

import os
import shutil
import logging
import torch
from fastapi import APIRouter
from pydantic import BaseModel, Field

logger = logging.getLogger("Backend.Health")
router = APIRouter(prefix="/health", tags=["System Health"])


class SystemHealthResponse(BaseModel):
    status: str = Field(..., description="Overall status of the API services.")
    pytorch_version: str = Field(..., description="Currently loaded PyTorch framework version.")
    gpu_available: bool = Field(..., description="Indicates whether CUDA-capable acceleration is available.")
    device_name: str = Field(..., description="The name of the physical execution device allocated.")
    storage_capacity: dict = Field(..., description="Free and total disk storage capacity of the host container in GB.")


@router.get("", response_model=SystemHealthResponse, summary="Query system health diagnostics")
async def check_health():
    """
    Returns general system metrics, storage diagnostics, and hardware/CUDA accelerator availability.
    """
    # Check GPU capabilities
    gpu_ok = torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0) if gpu_ok else "CPU (Host Processor)"
    
    # Check storage status
    try:
        total, used, free = shutil.disk_usage("/")
        gb = 1024 * 1024 * 1024
        storage_info = {
            "total_gb": round(total / gb, 2),
            "used_gb": round(used / gb, 2),
            "free_gb": round(free / gb, 2),
            "utilization_pct": round((used / total) * 100, 1)
        }
    except Exception as se:
        logger.warning(f"Failed to query disk capacity: {str(se)}")
        storage_info = {"total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0, "utilization_pct": 0.0}

    return SystemHealthResponse(
        status="healthy",
        pytorch_version=torch.__version__,
        gpu_available=gpu_ok,
        device_name=dev_name,
        storage_capacity=storage_info
    )

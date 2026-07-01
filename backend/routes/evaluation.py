"""
API Router for Qualitative and Quantitative Evaluation.
Generates metrics comparing restored scenes to reference target baselines.
"""

import os
import logging
from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
import numpy as np
import rasterio

from backend.config import settings
from backend.services.job_manager import job_manager

logger = logging.getLogger("Backend.Evaluation")
router = APIRouter(prefix="/evaluation", tags=["Metrics & Evaluation"])


class EvaluationMetrics(BaseModel):
    rmse: Optional[float] = Field(None, description="Root Mean Squared Error (RMSE) over reconstructed regions against temporal reference.")
    psnr: Optional[float] = Field(None, description="Peak Signal-to-Noise Ratio (PSNR) in decibels (dB) over reconstructed regions.")
    mae: Optional[float] = Field(None, description="Mean Absolute Error (MAE) over reconstructed regions.")
    cloud_pixels_restored: int = Field(..., description="Total number of pixels that were cloud/shadow covered and reconstructed.")
    restored_ratio: float = Field(..., description="Percentage of the scene reconstructed (0.0 to 100.0).")
    data_integrity: Dict[str, Any] = Field(..., description="Diagnostic data integrity summary.")


class EvaluationResponse(BaseModel):
    job_id: str = Field(..., description="The unique UUID of the job.")
    model_type: str = Field(..., description="Model architecture evaluated.")
    evaluation_basis: str = Field(..., description="Basis of evaluation (e.g. 'Self-integrity only' or 'Temporal reference matching').")
    metrics: EvaluationMetrics = Field(..., description="Calculated structural and numeric performance indices.")


@router.get("/{job_id}", response_model=EvaluationResponse, summary="Retrieve evaluation metrics")
async def get_evaluation_metrics(job_id: str):
    """
    Computes and retrieves comprehensive spatial evaluation metrics for a completed job.
    If a temporal reference image was provided, runs a cell-by-cell numerical comparison.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job ID '{job_id}' not found."
        )
        
    if job["status"] != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Evaluation metrics not ready. Job is in '{job['status']}' state."
        )
        
    results = job["results"]
    output_paths = results.get("output_paths", {})
    
    reconstructed_path = output_paths.get("reconstructed_image")
    mask_path = output_paths.get("cloud_mask")
    temporal_path = job["params"].get("temporal_path")
    
    if not reconstructed_path or not os.path.exists(reconstructed_path):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Reconstructed image file is missing from job outputs."
        )
        
    if not mask_path or not os.path.exists(mask_path):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Cloud mask file is missing from job outputs."
        )
        
    # Read reconstructed image and cloud mask
    try:
        with rasterio.open(reconstructed_path) as recon_src:
            recon_data = recon_src.read()
            
        with rasterio.open(mask_path) as mask_src:
            mask_data = mask_src.read(1) # cloud mask is 1-channel
            
    except Exception as e:
        logger.error(f"Failed to read output files for evaluation of job {job_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load output rasters for validation: {str(e)}"
        )
        
    # Calculate reconstructed pixel stats
    cloud_pixels = int(np.sum(mask_data > 0))
    total_pixels = mask_data.size
    restored_ratio = float((cloud_pixels / total_pixels) * 100.0) if total_pixels > 0 else 0.0
    
    rmse_val = None
    psnr_val = None
    mae_val = None
    basis_str = "Self-integrity only (No temporal reference provided)"
    
    # If temporal reference is available, calculate reference comparison metrics over cloud mask region
    if temporal_path and os.path.exists(temporal_path):
        try:
            basis_str = "Temporal reference cross-sensor matching"
            with rasterio.open(temporal_path) as temp_src:
                # Read reference, but check if we need to align dimensions
                if temp_src.shape == recon_src.shape[1:]:
                    temp_data = temp_src.read()
                else:
                    # Sample/crop to fit or fallback to resampled read
                    temp_data = temp_src.read(out_shape=recon_data.shape, resampling=rasterio.enums.Resampling.bilinear)
            
            # Mask to reconstructed pixels only
            # recon_data shape (3, H, W), temp_data shape (3, H, W)
            # mask_data shape (H, W)
            mask_idx = mask_data > 0
            
            if np.any(mask_idx):
                # Calculate metrics over the 3 bands
                diffs = []
                for b in range(recon_data.shape[0]):
                    r_slice = recon_data[b, mask_idx].astype(np.float32)
                    t_slice = temp_data[b, mask_idx].astype(np.float32)
                    diffs.append(r_slice - t_slice)
                    
                all_diffs = np.concatenate(diffs)
                
                # RMSE
                mse = float(np.mean(all_diffs ** 2))
                rmse_val = float(np.sqrt(mse))
                
                # MAE
                mae_val = float(np.mean(np.abs(all_diffs)))
                
                # PSNR (Assumes 16-bit max value of 10000 or 65535, lets inspect the dtype)
                max_signal = 10000.0
                if recon_src.dtypes[0] == "uint8":
                    max_signal = 255.0
                elif recon_src.dtypes[0] == "uint16":
                    # LISS-IV physical limit is around 1023 or 10000
                    max_signal = float(np.max(temp_data)) if np.max(temp_data) > 0 else 10000.0
                
                if mse > 0:
                    psnr_val = float(20 * np.log10(max_signal / rmse_val))
                else:
                    psnr_val = 99.0 # perfect match
            else:
                basis_str = "Self-integrity (No cloud pixels detected)"
                
        except Exception as eval_err:
            logger.warning(f"Failed to calculate temporal comparison metrics: {str(eval_err)}")
            basis_str = f"Self-integrity only (Temporal comparison failed: {str(eval_err)})"

    return EvaluationResponse(
        job_id=job_id,
        model_type=results["model_type"],
        evaluation_basis=basis_str,
        metrics=EvaluationMetrics(
            rmse=rmse_val,
            psnr=psnr_val,
            mae=mae_val,
            cloud_pixels_restored=cloud_pixels,
            restored_ratio=restored_ratio,
            data_integrity=results["integrity_diagnostics"]
        )
    )

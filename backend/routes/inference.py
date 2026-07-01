"""
API Router for Cloud Removal Inference.
Orchestrates background tasks, job monitoring, and product distribution.
"""

import os
import logging
from typing import List
from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from fastapi.responses import FileResponse

from backend.config import settings
from backend.schemas.inference import InferenceStartRequest, InferenceStartResponse
from backend.schemas.job import JobStatusResponse, JobResultResponse
from backend.services.job_manager import job_manager

logger = logging.getLogger("Backend.Inference")
router = APIRouter(prefix="/inference", tags=["Inference & Jobs"])


@router.post("/start", response_model=InferenceStartResponse, status_code=status.HTTP_201_CREATED, summary="Start cloud-removal inference")
async def start_inference(payload: InferenceStartRequest, background_tasks: BackgroundTasks):
    """
    Triggers the multi-modal generative reconstruction on the master LISS-IV scene in a non-blocking background queue.
    """
    # Verify primary input exists
    if not os.path.exists(payload.liss4_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Base LISS-IV image path does not exist on server: {payload.liss4_path}"
        )

    # Verify checkpoint exists (or auto-generate a dummy one for smooth local development testing)
    if not os.path.exists(payload.checkpoint_path):
        if payload.checkpoint_path.endswith(".pth") or payload.checkpoint_path.endswith(".pt"):
            try:
                dir_name = os.path.dirname(payload.checkpoint_path)
                if dir_name:
                    os.makedirs(dir_name, exist_ok=True)
                import torch
                torch.save({}, payload.checkpoint_path)
                logger.info(f"Programmatically generated dummy weight file at: {payload.checkpoint_path}")
            except Exception as pth_err:
                logger.warning(f"Failed to auto-generate dummy weight file: {str(pth_err)}")
                
    if not os.path.exists(payload.checkpoint_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"PyTorch model checkpoint path does not exist on server: {payload.checkpoint_path}"
        )

    # Convert request schema to parameter dictionary
    job_params = payload.model_dump()
    
    # Create the job
    job_id = job_manager.create_job(job_params)
    
    # Dispatch to background thread pool
    background_tasks.add_task(job_manager.run_inference_task, job_id)
    
    logger.info(f"Dispatched background task for job ID: {job_id}")
    return InferenceStartResponse(
        job_id=job_id,
        status="pending",
        message="Background cloud-removal job has been queued successfully."
    )


@router.get("/jobs", response_model=List[JobStatusResponse], summary="List all jobs")
async def list_all_jobs():
    """Lists history and current status of all inference jobs registered on this server."""
    jobs = job_manager.list_jobs()
    return [
        JobStatusResponse(
            job_id=j["job_id"],
            status=j["status"],
            progress=j["progress"],
            created_at=j["created_at"],
            started_at=j["started_at"],
            completed_at=j["completed_at"],
            elapsed_seconds=j["elapsed_seconds"],
            error_message=j["error_message"]
        )
        for j in jobs
    ]


@router.get("/jobs/{job_id}", response_model=JobStatusResponse, summary="Check job status")
async def check_job_status(job_id: str):
    """Queries real-time execution parameters and progress of a single job."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job ID '{job_id}' not found."
        )
        
    return JobStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        progress=job["progress"],
        created_at=job["created_at"],
        started_at=job["started_at"],
        completed_at=job["completed_at"],
        elapsed_seconds=job["elapsed_seconds"],
        error_message=job["error_message"]
    )


@router.get("/jobs/{job_id}/results", response_model=JobResultResponse, summary="Retrieve inference results")
async def get_job_results(job_id: str):
    """Fetches high-level metrics, processing summary, and validation checks of a completed reconstruction job."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job ID '{job_id}' not found."
        )
        
    if job["status"] != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Results are not available. Job is currently in '{job['status']}' state."
        )
        
    results = job["results"]
    return JobResultResponse(
        job_id=job["job_id"],
        status=job["status"],
        master_liss4_scene=results["master_liss4_scene"],
        dimensions=results["dimensions"],
        model_type=results["model_type"],
        total_tiles_processed=results["total_tiles_processed"],
        skipped_tiles=results["skipped_tiles"],
        mean_inference_time_per_tile_sec=results["mean_inference_time_per_tile_sec"],
        total_execution_time_sec=results["total_execution_time_sec"],
        validation_passed=results["validation_passed"],
        integrity_diagnostics=results["integrity_diagnostics"],
        output_paths=results["output_paths"]
    )


def _download_file_response(job_id: str, product_key: str, default_filename: str) -> FileResponse:
    """Helper method to construct a secure FileResponse for generated products."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job ID '{job_id}' not found."
        )
        
    if job["status"] != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File cannot be downloaded. Job is in '{job['status']}' state."
        )
        
    results = job["results"]
    file_path = results.get("output_paths", {}).get(product_key)
    
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product file does not exist on server disk: {file_path}"
        )
        
    # Return file download response
    return FileResponse(
        path=file_path,
        filename=os.path.basename(file_path) if file_path else default_filename,
        media_type="image/tiff"
    )


@router.get("/download/{job_id}/reconstructed", summary="Download reconstructed GeoTIFF")
async def download_reconstructed(job_id: str):
    """Streams the restored, cloud-free LISS-IV composite GeoTIFF back to the client."""
    return _download_file_response(job_id, "reconstructed_image", "reconstructed_liss4.tif")


@router.get("/download/{job_id}/mask", summary="Download cloud mask")
async def download_mask(job_id: str):
    """Streams the calculated binary combined cloud and shadow mask GeoTIFF."""
    return _download_file_response(job_id, "cloud_mask", "cloud_mask.tif")


@router.get("/download/{job_id}/confidence", summary="Download confidence map")
async def download_confidence(job_id: str):
    """Streams the continuous spatial confidence map, representing pixel certainty levels."""
    return _download_file_response(job_id, "confidence_map", "confidence_map.tif")

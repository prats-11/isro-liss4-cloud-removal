"""
Pydantic Schemas for Job tracking and status responses.
Provides human-readable metrics, timing, and direct output links.
"""

from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field


class JobStatusResponse(BaseModel):
    job_id: str = Field(..., description="The unique UUID of the job.")
    status: str = Field(..., description="Current status of the task: pending, running, completed, failed.")
    progress: float = Field(..., description="Progress percentage from 0.0 to 100.0.")
    created_at: float = Field(..., description="Unix timestamp of when the job was registered.")
    started_at: Optional[float] = Field(None, description="Unix timestamp of when execution began.")
    completed_at: Optional[float] = Field(None, description="Unix timestamp of when the job finished.")
    elapsed_seconds: Optional[float] = Field(None, description="Total run-time of the task in seconds.")
    error_message: Optional[str] = Field(None, description="Error details if the status is 'failed'.")


class JobResultResponse(BaseModel):
    job_id: str = Field(..., description="The unique UUID of the job.")
    status: str = Field(..., description="Final status of the task.")
    master_liss4_scene: str = Field(..., description="Path to original input LISS-IV scene.")
    dimensions: str = Field(..., description="Output resolution (WxH).")
    model_type: str = Field(..., description="The model architecture used.")
    total_tiles_processed: int = Field(..., description="Number of sub-tiles predicted successfully.")
    skipped_tiles: int = Field(..., description="Number of empty or out-of-bounds tiles skipped.")
    mean_inference_time_per_tile_sec: float = Field(..., description="Average inference duration per single window tile.")
    total_execution_time_sec: float = Field(..., description="Total execution time including pre- and post-processing.")
    validation_passed: bool = Field(..., description="Whether the final GeoTIFF passed standard metadata checks.")
    integrity_diagnostics: Dict[str, Any] = Field(..., description="Integrity statistics of reconstructed data.")
    output_paths: Dict[str, Optional[str]] = Field(..., description="Paths to saved output files.")

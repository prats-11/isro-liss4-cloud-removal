"""
Pydantic Schemas for Inference Requests.
Provides robust data-type validation for starting cloud-removal processes.
"""

from typing import Optional, Literal
from pydantic import BaseModel, Field


class InferenceStartRequest(BaseModel):
    model_type: Literal["gan", "diffusion", "transformer", "mae"] = Field(
        ..., 
        description="The target model architecture to use for spatial reconstruction."
    )
    checkpoint_path: str = Field(
        ..., 
        description="Path to the saved PyTorch .pth checkpoint file."
    )
    liss4_path: str = Field(
        ..., 
        description="File path to the master input LISS-IV GeoTIFF image."
    )
    sentinel1_path: Optional[str] = Field(
        None, 
        description="Optional file path to co-registered Sentinel-1 SAR imagery."
    )
    sentinel2_path: Optional[str] = Field(
        None, 
        description="Optional file path to co-registered Sentinel-2 multi-spectral optical bands."
    )
    dem_path: Optional[str] = Field(
        None, 
        description="Optional file path to co-registered Digital Elevation Model."
    )
    temporal_path: Optional[str] = Field(
        None, 
        description="Optional file path to a historical clean cloud-free temporal reference LISS-IV scene."
    )
    solar_azimuth: Optional[float] = Field(
        None, 
        description="Solar azimuth angle for shadow projections. If omitted, computed automatically if metadata exists."
    )
    solar_elevation: Optional[float] = Field(
        None, 
        description="Solar elevation angle. If omitted, computed automatically."
    )
    tile_size: int = Field(
        512, 
        ge=128, 
        le=2048, 
        description="Pixel height and width for sliding window tiling."
    )
    stride: int = Field(
        256, 
        ge=64, 
        le=1024, 
        description="Stride interval for sliding window overlapping. Stride < tile_size enables feather-blending."
    )
    diffusion_steps: int = Field(
        10, 
        ge=1, 
        le=1000, 
        description="Number of reverse diffusion denoising steps (applicable only for 'diffusion' models)."
    )
    save_confidence: bool = Field(
        True, 
        description="Whether to generate and save a spatial confidence uncertainty map."
    )


class InferenceStartResponse(BaseModel):
    job_id: str = Field(..., description="The unique UUID generated for the background task.")
    status: str = Field(..., description="Initial task status (typically 'pending' or 'running').")
    message: str = Field(..., description="High-level description of job creation status.")

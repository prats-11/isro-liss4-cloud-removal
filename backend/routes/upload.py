"""
API Router for File Uploads.
Enables uploading of high-resolution LISS-IV, Sentinel-1, Sentinel-2, DEM, and Temporal imagery.
Validates spatial properties and returns georeferenced metadata.
"""

import os
import shutil
import uuid
import logging
from typing import Dict, Any, Optional
from fastapi import APIRouter, File, UploadFile, HTTPException, status
from pydantic import BaseModel, Field

import rasterio
from backend.config import settings

logger = logging.getLogger("Backend.Upload")
router = APIRouter(prefix="/upload", tags=["Uploads"])


class UploadMetadata(BaseModel):
    width: int = Field(..., description="Raster width in pixels.")
    height: int = Field(..., description="Raster height in pixels.")
    bands: int = Field(..., description="Number of channels/bands.")
    crs: str = Field(..., description="Coordinate Reference System string representation.")
    bounds: Dict[str, float] = Field(..., description="Bounding box extents (left, bottom, right, top).")
    data_type: str = Field(..., description="Pixel numeric precision and formatting.")
    resolution: tuple = Field(..., description="Spatial resolution (X-pixel size, Y-pixel size).")


class UploadResponse(BaseModel):
    file_path: str = Field(..., description="The fully resolved local file path on the server.")
    filename: str = Field(..., description="Sanitized original filename.")
    file_size_bytes: int = Field(..., description="Size of the uploaded file on disk.")
    spatial_metadata: Optional[UploadMetadata] = Field(None, description="Extracted geographic metadata if the file is a GeoTIFF.")


def _save_and_validate_raster(upload_file: UploadFile, subfolder_name: str) -> UploadResponse:
    """Saves upload stream to disk, validates structure via rasterio, and reads geospatial metadata."""
    os.makedirs(os.path.join(settings.UPLOAD_DIR, subfolder_name), exist_ok=True)
    
    unique_prefix = uuid.uuid4().hex[:10]
    sanitized_filename = f"{unique_prefix}_{upload_file.filename}"
    dest_path = os.path.join(settings.UPLOAD_DIR, subfolder_name, sanitized_filename)
    
    # Write file stream to disk
    try:
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(upload_file.file, buffer)
    except Exception as e:
        logger.error(f"Failed writing upload file stream: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to write file to disk: {str(e)}"
        )
        
    file_size = os.path.getsize(dest_path)
    spatial_meta = None
    
    # Verify spatial properties with rasterio
    try:
        with rasterio.open(dest_path) as src:
            bounds_dict = {
                "left": float(src.bounds.left),
                "bottom": float(src.bounds.bottom),
                "right": float(src.bounds.right),
                "top": float(src.bounds.top)
            }
            crs_str = src.crs.to_string() if src.crs else "Unknown / Local Grid"
            dtype_str = src.dtypes[0] if src.dtypes else "Unknown"
            
            spatial_meta = UploadMetadata(
                width=src.width,
                height=src.height,
                bands=src.count,
                crs=crs_str,
                bounds=bounds_dict,
                data_type=dtype_str,
                resolution=src.res
            )
    except Exception as raster_err:
        # Cleanup invalid raster files
        if os.path.exists(dest_path):
            os.remove(dest_path)
        logger.warning(f"File upload discarded because raster validation failed: {str(raster_err)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Raster validation failed. Please upload a valid georeferenced GeoTIFF image. Details: {str(raster_err)}"
        )
        
    return UploadResponse(
        file_path=dest_path,
        filename=upload_file.filename,
        file_size_bytes=file_size,
        spatial_metadata=spatial_meta
    )


@router.post("/liss4", response_model=UploadResponse, summary="Upload master LISS-IV scene")
async def upload_liss4(file: UploadFile = File(..., description="Primary LISS-IV 3-band GeoTIFF image (Green, Red, NIR)")):
    """Uploads and validates the core LISS-IV cloudy satellite imagery."""
    logger.info(f"Received LISS-IV upload request: '{file.filename}'")
    return _save_and_validate_raster(file, "liss4")


@router.post("/sentinel1", response_model=UploadResponse, summary="Upload optional Sentinel-1 SAR")
async def upload_sentinel1(file: UploadFile = File(..., description="Optional SAR (VV, VH) co-registered imagery")):
    """Uploads and validates auxiliary Sentinel-1 dual-polarized SAR raster data."""
    logger.info(f"Received Sentinel-1 upload request: '{file.filename}'")
    return _save_and_validate_raster(file, "sentinel1")


@router.post("/sentinel2", response_model=UploadResponse, summary="Upload optional Sentinel-2 Optical")
async def upload_sentinel2(file: UploadFile = File(..., description="Optional multi-spectral co-registered optical bands")):
    """Uploads and validates Sentinel-2 optical multi-spectral reference imagery."""
    logger.info(f"Received Sentinel-2 upload request: '{file.filename}'")
    return _save_and_validate_raster(file, "sentinel2")


@router.post("/dem", response_model=UploadResponse, summary="Upload co-registered DEM")
async def upload_dem(file: UploadFile = File(..., description="Optional Digital Elevation Model raster mapping terrain elevation")):
    """Uploads and validates a Digital Elevation Model for geographic topography inputs."""
    logger.info(f"Received DEM upload request: '{file.filename}'")
    return _save_and_validate_raster(file, "dem")


@router.post("/temporal", response_model=UploadResponse, summary="Upload temporal reference LISS-IV")
async def upload_temporal(file: UploadFile = File(..., description="Optional historical clear-sky cloud-free reference image")):
    """Uploads and validates a clean, cloud-free historical temporal reference scene."""
    logger.info(f"Received temporal reference upload request: '{file.filename}'")
    return _save_and_validate_raster(file, "temporal")

"""
API Router for Demo Workspace Setup.
Generates fully valid, georeferenced, synthetic GeoTIFF files on the server disk
so users can test the entire ML reconstruction and evaluation pipeline immediately.
"""

import os
import logging
import numpy as np
import rasterio
from rasterio.transform import from_origin
from fastapi import APIRouter, status, HTTPException
from pydantic import BaseModel, Field

from backend.config import settings
from backend.routes.upload import UploadResponse, UploadMetadata

logger = logging.getLogger("Backend.Demo")
router = APIRouter(prefix="/demo", tags=["Demo Sandbox Setup"])


class DemoSetupResponse(BaseModel):
    message: str = Field(..., description="Success message.")
    liss4: UploadResponse = Field(..., description="Auto-generated LISS-IV GeoTIFF metadata.")
    dem: UploadResponse = Field(..., description="Auto-generated DEM GeoTIFF metadata.")
    temporal: UploadResponse = Field(..., description="Auto-generated Temporal Reference GeoTIFF metadata.")


def _create_synthetic_geotiff(
    filename: str,
    subfolder: str,
    num_bands: int,
    base_val: float,
    pattern_type: str,
    crs_proj: str = "+proj=latlong"
) -> UploadResponse:
    """Generates a synthetic, georeferenced GeoTIFF image on disk."""
    out_dir = os.path.join(settings.UPLOAD_DIR, subfolder)
    os.makedirs(out_dir, exist_ok=True)
    
    file_path = os.path.join(out_dir, f"demo_{filename}")
    
    # Grid dimensions (128x128 for speed)
    width = 256
    height = 256
    
    # Hyderabad, India coordinates (ISRO NRSC hub)
    lon_origin = 78.47
    lat_origin = 17.38
    pixel_size = 0.00005 # ~5.5m resolution matching LISS-IV physical properties
    
    transform = from_origin(lon_origin, lat_origin, pixel_size, pixel_size)
    
    try:
        with rasterio.open(
            file_path,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=num_bands,
            dtype='uint16',
            crs=crs_proj,
            transform=transform,
        ) as dst:
            
            # Generate highly detailed terrain-like patterns
            y_indices, x_indices = np.meshgrid(np.linspace(0, 12, width), np.linspace(0, 12, height))
            
            for b in range(1, num_bands + 1):
                # Structural base (sin/cos valleys)
                if pattern_type == "terrain":
                    # Elevational model with valley curves
                    data = (np.sin(y_indices) * np.cos(x_indices) + 1.2) * 400 + 100
                elif pattern_type == "temporal":
                    # Historical clear surface
                    data = (np.cos(y_indices / 2) * np.sin(x_indices / 2) + 1.0) * 1500 + 800
                else:
                    # Cloudy scene (base landscape same as temporal, cloud noise will be added during inference)
                    data = (np.cos(y_indices / 2) * np.sin(x_indices / 2) + 1.0) * 1500 + 800
                    # Brighten NIR band to mimic strong vegetation reflection
                    if b == 3:
                        data = data * 1.4
                
                # Write band slice
                dst.write(data.astype('uint16'), b)
                
    except Exception as e:
        logger.error(f"Failed to create synthetic GeoTIFF {filename}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate synthetic GeoTIFF: {str(e)}"
        )
        
    file_size = os.path.getsize(file_path)
    
    # Retrieve written metadata using standard rasterio read back
    with rasterio.open(file_path) as src:
        bounds_dict = {
            "left": float(src.bounds.left),
            "bottom": float(src.bounds.bottom),
            "right": float(src.bounds.right),
            "top": float(src.bounds.top)
        }
        crs_str = src.crs.to_string() if src.crs else "EPSG:4326"
        dtype_str = src.dtypes[0]
        
        spatial_meta = UploadMetadata(
            width=src.width,
            height=src.height,
            bands=src.count,
            crs=crs_str,
            bounds=bounds_dict,
            data_type=dtype_str,
            resolution=src.res
        )
        
    return UploadResponse(
        file_path=file_path,
        filename=f"demo_{filename}",
        file_size_bytes=file_size,
        spatial_metadata=spatial_meta
    )


@router.post("/setup", response_model=DemoSetupResponse, summary="Configure a mock GIS workspace instantly")
async def setup_demo_files():
    """
    Programmatically populates the server UPLOAD folder with three coordinate-aligned GeoTIFFs:
    1. Base LISS-IV satellite scene (3 bands: Green, Red, NIR)
    2. Digital Elevation Model (1 band terrain grid)
    3. Historical clear-sky temporal reference scene (3 bands)
    
    Enables fully functional testing with real calculations.
    """
    logger.info("Initializing demo spatial files...")
    
    # Generate 3-band Master LISS-IV (Cloudy base)
    liss4_res = _create_synthetic_geotiff(
        filename="liss4_cloudy.tif",
        subfolder="liss4",
        num_bands=3,
        base_val=2000.0,
        pattern_type="cloudy"
    )
    
    # Generate 1-band DEM
    dem_res = _create_synthetic_geotiff(
        filename="dem_elev.tif",
        subfolder="dem",
        num_bands=1,
        base_val=350.0,
        pattern_type="terrain"
    )
    
    # Generate 3-band Temporal Reference
    temporal_res = _create_synthetic_geotiff(
        filename="liss4_clear_reference.tif",
        subfolder="temporal",
        num_bands=3,
        base_val=1800.0,
        pattern_type="temporal"
    )
    
    logger.info("Demo GIS workspace configuration complete.")
    return DemoSetupResponse(
        message="Demo GIS workspace has been successfully initialized on server disk with coordinate-aligned files.",
        liss4=liss4_res,
        dem=dem_res,
        temporal=temporal_res
    )

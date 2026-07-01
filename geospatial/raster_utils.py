"""
Geospatial Raster Loading, Writing, and Co-registration Utilities.
Designed to handle multi-modal satellite data (LISS-IV, Sentinel-1, Sentinel-2, DEM)
using Rasterio and NumPy under production conditions.
"""

import os
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject

def read_raster(
    file_path: str, 
    bands: Optional[List[int]] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Reads a geospatial raster file and returns its data array and profile.

    Args:
        file_path (str): Path to the raster file (GeoTIFF).
        bands (Optional[List[int]]): List of band indices to read (1-indexed).
                                     If None, reads all bands.

    Returns:
        Tuple[np.ndarray, Dict[str, Any]]: 
            - np.ndarray: Data array of shape (C, H, W) or (H, W) if single band.
            - dict: Raster profile containing CRS, transform, dimensions, dtype, etc.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Raster file not found: {file_path}")

    with rasterio.open(file_path) as src:
        profile = src.profile.copy()
        if bands is None:
            data = src.read()
        else:
            data = src.read(bands)
        
        # If single band, squeeze the channel dimension but preserve metadata
        if data.shape[0] == 1:
            data = np.squeeze(data, axis=0)

        return data, profile


def write_raster(
    file_path: str,
    data: np.ndarray,
    profile: Dict[str, Any],
    nodata: Optional[float] = None
) -> None:
    """
    Writes a NumPy array to a georeferenced GeoTIFF file.

    Args:
        file_path (str): Target output file path.
        data (np.ndarray): NumPy data array to write. Shape can be (C, H, W) or (H, W).
        profile (Dict[str, Any]): Base rasterio profile containing spatial metadata.
        nodata (Optional[float]): Custom no-data value to write into the metadata.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # Clean up dimensions
    if len(data.shape) == 2:
        count = 1
        height, width = data.shape
        data = np.expand_dims(data, axis=0)
    elif len(data.shape) == 3:
        count, height, width = data.shape
    else:
        raise ValueError(f"Unsupported data array shape for writing: {data.shape}")

    # Update profile to match current data characteristics
    out_profile = profile.copy()
    out_profile.update({
        "driver": "GTiff",
        "dtype": data.dtype,
        "count": count,
        "height": height,
        "width": width
    })

    if nodata is not None:
        out_profile["nodata"] = nodata

    with rasterio.open(file_path, "w", **out_profile) as dst:
        dst.write(data)


def align_raster_to_grid(
    source_path: str,
    target_profile: Dict[str, Any],
    resampling: Resampling = Resampling.bilinear
) -> np.ndarray:
    """
    Reprojects and resamples an auxiliary raster (e.g., Sentinel-1 SAR or Sentinel-2)
    to perfectly match the spatial grid (CRS, Resolution, Transform, Shape) of a
    target raster (e.g., LISS-IV).

    Args:
        source_path (str): Path to the source raster to be reprojected/resampled.
        target_profile (Dict[str, Any]): Profile of the target raster (defines the grid).
        resampling (Resampling): Rasterio resampling algorithm (bilinear, nearest, etc.).

    Returns:
        np.ndarray: Reprojected data array matching target spatial dimensions (C, H, W).
    """
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Source raster file not found: {source_path}")

    with rasterio.open(source_path) as src:
        # Determine number of bands
        src_count = src.count
        src_dtype = src.dtypes[0]

        # Allocate destination array with target shape
        dst_bands = src_count
        dst_height = target_profile["height"]
        dst_width = target_profile["width"]
        dst_data = np.zeros((dst_bands, dst_height, dst_width), dtype=src_dtype)

        # Reproject source bands to target grid
        reproject(
            source=rasterio.band(src, list(range(1, src_count + 1))),
            destination=dst_data,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=target_profile["transform"],
            dst_crs=target_profile["crs"],
            resampling=resampling,
            dst_nodata=target_profile.get("nodata", None)
        )

        if dst_bands == 1:
            dst_data = np.squeeze(dst_data, axis=0)

        return dst_data


def get_raster_extent(profile: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """
    Computes bounding coordinates (left, bottom, right, top) from a raster profile.

    Args:
        profile (Dict[str, Any]): Raster profile dictionary.

    Returns:
        Tuple[float, float, float, float]: (left, bottom, right, top) coordinates in the native CRS.
    """
    transform = profile["transform"]
    width = profile["width"]
    height = profile["height"]

    left, top = transform * (0, 0)
    right, bottom = transform * (width, height)
    return left, bottom, right, top

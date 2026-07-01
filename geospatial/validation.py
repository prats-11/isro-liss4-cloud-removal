"""
Dataset and Geospatial Validation Utilities.
Verifies data integrity, spatial alignment, coordinate system matching,
and identifies corrupt or invalid rasters.
"""

import os
from typing import Dict, Any, List, Tuple
import numpy as np
import rasterio

class GeospatialValidator:
    """
    Validates geospatial files, metadata arrays, and alignments to guarantee
    robust upstream model training and multi-sensor inference.
    """
    def __init__(
        self,
        max_nodata_ratio: float = 0.25,
        min_valid_pixel: float = 0.0,
        max_valid_pixel: float = 10000.0
    ):
        self.max_nodata_ratio = max_nodata_ratio
        self.min_valid_pixel = min_valid_pixel
        self.max_valid_pixel = max_valid_pixel

    def validate_file_exists(self, file_path: str) -> bool:
        """Checks if file exists and is a file."""
        return os.path.exists(file_path) and os.path.isfile(file_path)

    def validate_raster_profile(self, file_path: str) -> Tuple[bool, List[str]]:
        """
        Validates that a raster is uncorrupted, can be opened by Rasterio, 
        and has correct spatial georeferencing coordinates.

        Returns:
            Tuple[bool, List[str]]: (is_valid, list of warning/error messages)
        """
        messages = []
        if not self.validate_file_exists(file_path):
            return False, [f"File does not exist: {file_path}"]

        try:
            with rasterio.open(file_path) as src:
                # Check for basic dimensions
                if src.width <= 0 or src.height <= 0:
                    messages.append("Raster dimensions are non-positive.")
                
                # Check for spatial reference system
                if src.crs is None:
                    messages.append("Geospatial CRS (Coordinate Reference System) is missing.")
                
                # Check for geometric transform
                if src.transform.is_identity:
                    messages.append("Geospatial transform is identity (unreferenced grid).")

                # Check for band count
                if src.count <= 0:
                    messages.append("Raster has no bands.")

        except Exception as e:
            return False, [f"Failed to open raster via Rasterio: {str(e)}"]

        is_valid = len(messages) == 0
        return is_valid, messages

    def validate_crs_alignment(self, base_path: str, auxiliary_paths: List[str]) -> Tuple[bool, List[str]]:
        """
        Checks whether auxiliary rasters share the exact same Coordinate Reference System (CRS)
        as the base LISS-IV raster. If not, alerts the pipeline that alignment/reprojection is required.

        Returns:
            Tuple[bool, List[str]]: (aligned_crs, list of statuses/warnings)
        """
        statuses = []
        all_aligned = True

        if not self.validate_file_exists(base_path):
            return False, [f"Base file does not exist: {base_path}"]

        with rasterio.open(base_path) as base_src:
            base_crs = base_src.crs

        for path in auxiliary_paths:
            if not self.validate_file_exists(path):
                statuses.append(f"Auxiliary file missing: {path}")
                all_aligned = False
                continue

            with rasterio.open(path) as aux_src:
                if aux_src.crs != base_crs:
                    statuses.append(f"CRS Mismatch: Base CRS is {base_crs}, but auxiliary file ({os.path.basename(path)}) has CRS: {aux_src.crs}")
                    all_aligned = False
                else:
                    statuses.append(f"CRS Aligned: {os.path.basename(path)}")

        return all_aligned, statuses

    def validate_data_integrity(self, data: np.ndarray, nodata_val: Optional[float] = None) -> Tuple[bool, Dict[str, Any]]:
        """
        Analyzes numerical values in a NumPy array to detect NaN values, infinities,
        no-data ratio overflows, and valid numeric range violations.

        Args:
            data (np.ndarray): Data array to check.
            nodata_val (Optional[float]): Specific value indicating no-data.

        Returns:
            Tuple[bool, Dict[str, Any]]:
                - bool: True if the array passes data integrity metrics.
                - dict: Diagnostic measurements (nan_count, inf_count, nodata_ratio, etc.).
        """
        # Count NaNs and infinities
        nan_count = int(np.isnan(data).sum())
        inf_count = int(np.isinf(data).sum())

        # Calculate nodata ratio
        if nodata_val is not None:
            nodata_count = int(np.sum(data == nodata_val))
        else:
            nodata_count = int(np.sum(data == 0.0))  # fallback to 0 as nodata

        total_pixels = data.size
        nodata_ratio = nodata_count / total_pixels if total_pixels > 0 else 1.0

        # Max/min physical bounds check (excluding nodata)
        if nodata_val is not None:
            valid_pixels = data[data != nodata_val]
        else:
            valid_pixels = data[data != 0.0]

        min_val = float(valid_pixels.min()) if valid_pixels.size > 0 else 0.0
        max_val = float(valid_pixels.max()) if valid_pixels.size > 0 else 0.0

        diagnostics = {
            "nan_count": nan_count,
            "inf_count": inf_count,
            "nodata_ratio": nodata_ratio,
            "min_pixel_value": min_val,
            "max_pixel_value": max_val,
            "total_pixels": total_pixels
        }

        # Operational failure conditions
        has_nans = nan_count > 0
        has_infs = inf_count > 0
        too_much_nodata = nodata_ratio > self.max_nodata_ratio
        out_of_bounds = (min_val < self.min_valid_pixel) or (max_val > self.max_valid_pixel)

        is_valid = not (has_nans or has_infs or too_much_nodata or out_of_bounds)

        return is_valid, diagnostics

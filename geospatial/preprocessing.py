"""
Geospatial Preprocessing Pipeline Orchestrator.
Combines raster utilities, cloud masking, and validation into a unified co-registration,
normalization, masking, and multi-modal stacking execution pipeline.
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import yaml

from geospatial.raster_utils import read_raster, write_raster, align_raster_to_grid
from geospatial.cloud_mask import CloudShadowMasker
from geospatial.validation import GeospatialValidator

class GeospatialPipeline:
    """
    Orchestration pipeline that takes raw heterogeneous multi-sensor datasets,
    aligns them to the target grid, runs masking algorithms, and outputs 
    structured, clean multi-channel rasters.
    """
    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.validator = GeospatialValidator(
            max_nodata_ratio=self.config["validation"]["max_nodata_ratio"],
            min_valid_pixel=self.config["validation"]["min_valid_pixel_value"],
            max_valid_pixel=self.config["validation"]["max_valid_pixel_value"]
        )

        cm_cfg = self.config["cloud_masking"]
        self.masker = CloudShadowMasker(
            brightness_threshold=cm_cfg["brightness_threshold"],
            thin_cloud_threshold=cm_cfg["thin_cloud_threshold"],
            nir_shadow_threshold=cm_cfg["nir_shadow_threshold"],
            shadow_dilation_pixels=cm_cfg["shadow_dilation_pixels"],
            cloud_dilation_pixels=cm_cfg["cloud_dilation_pixels"]
        )

    def normalize_band(
        self, 
        data: np.ndarray, 
        min_val: float = 0.0, 
        max_val: float = 10000.0
    ) -> np.ndarray:
        """
        Scales/normalizes raw digital numbers (DN) to a physical float range of [0.0, 1.0].
        """
        clipped = np.clip(data, min_val, max_val)
        return (clipped - min_val) / (max_val - min_val + 1e-6)

    def process_scene(
        self,
        liss4_path: str,
        sentinel1_path: Optional[str] = None,
        sentinel2_path: Optional[str] = None,
        dem_path: Optional[str] = None,
        temporal_path: Optional[str] = None,
        solar_azimuth: Optional[float] = None,
        solar_elevation: Optional[float] = None,
        output_prefix: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Runs complete co-registration, masking, and stacking of a multi-modal scene.

        Args:
            liss4_path (str): Path to LISS-IV GeoTIFF (3 channels: Green, Red, NIR).
            sentinel1_path (Optional[str]): Path to raw Sentinel-1 SAR GeoTIFF (VV, VH bands).
            sentinel2_path (Optional[str]): Path to raw Sentinel-2 GeoTIFF.
            dem_path (Optional[str]): Path to Digital Elevation Model GeoTIFF.
            temporal_path (Optional[str]): Path to cloud-free historical LISS-IV GeoTIFF.
            solar_azimuth (Optional[float]): Solar azimuth angle in degrees for shadow projection.
            solar_elevation (Optional[float]): Solar elevation angle in degrees for shadow projection.
            output_prefix (Optional[str]): If provided, files will be saved in processed directories.

        Returns:
            Dict[str, Any]: Preprocessed and stacked data maps and geospatial metadata.
        """
        print(f"[Pipeline] Processing LISS-IV master scene: {os.path.basename(liss4_path)}")

        # 1. Validate raw files
        is_valid_file, errors = self.validator.validate_raster_profile(liss4_path)
        if not is_valid_file:
            raise ValueError(f"LISS-IV file validation failed: {errors}")

        # 2. Load LISS-IV base image and profile
        liss4_data, liss4_profile = read_raster(liss4_path)
        if lISS4_data_shape_len := len(liss4_data.shape) == 2:
            raise ValueError("LISS-IV expects multi-channel Green, Red, NIR bands.")
        
        # Scale/Normalize LISS-IV to [0, 1] range
        liss4_norm = self.normalize_band(
            liss4_data.astype(np.float32), 
            min_val=self.config["validation"]["min_valid_pixel_value"],
            max_val=self.config["validation"]["max_valid_pixel_value"]
        )

        # 3. Generate Cloud and Shadow masks
        print("[Pipeline] Generating automated cloud and shadow masks...")
        cloud_mask, shadow_mask = self.masker.generate_liss4_masks(
            liss4_data=liss4_norm,
            solar_azimuth=solar_azimuth,
            solar_elevation=solar_elevation,
            pixel_resolution=self.config["spatial"]["target_resolution"]
        )

        # Combine cloud and shadow into a single categorical or multi-channel mask
        # 0 = clear, 1 = cloud, 2 = shadow
        label_mask = np.zeros_like(cloud_mask, dtype=np.uint8)
        label_mask[cloud_mask] = 1
        label_mask[shadow_mask] = 2

        outputs = {
            "liss4_normalized": liss4_norm,
            "cloud_mask": cloud_mask,
            "shadow_mask": shadow_mask,
            "label_mask": label_mask,
            "profile": liss4_profile
        }

        # 4. Multi-modal Auxiliary Alignment
        # Align Sentinel-1 SAR if available
        if sentinel1_path:
            print("[Pipeline] Aligning and co-registering Sentinel-1 SAR...")
            s1_aligned = align_raster_to_grid(sentinel1_path, liss4_profile)
            # Normalize SAR using standard dB scaling boundaries (e.g., -30 to 0)
            s1_norm = np.clip((s1_aligned + 30.0) / 30.0, 0.0, 1.0)
            outputs["sentinel1"] = s1_norm

        # Align Sentinel-2 if available
        if sentinel2_path:
            print("[Pipeline] Aligning and co-registering Sentinel-2 Optical...")
            s2_aligned = align_raster_to_grid(sentinel2_path, liss4_profile)
            # S2 bands are usually scaled 0-10000 similar to LISS-IV
            s2_norm = self.normalize_band(s2_aligned.astype(np.float32), min_val=0.0, max_val=10000.0)
            outputs["sentinel2"] = s2_norm

        # Align DEM if available
        if dem_path:
            print("[Pipeline] Aligning and co-registering Digital Elevation Model (DEM)...")
            dem_aligned = align_raster_to_grid(dem_path, liss4_profile)
            # Normalize DEM using local min-max scaling
            dem_min, dem_max = dem_aligned.min(), dem_aligned.max()
            dem_norm = (dem_aligned - dem_min) / (dem_max - dem_min + 1e-6)
            outputs["dem"] = dem_norm

        # Align temporal reference if available
        if temporal_path:
            print("[Pipeline] Aligning and co-registering Temporal Reference LISS-IV scene...")
            temp_aligned = align_raster_to_grid(temporal_path, liss4_profile)
            temp_norm = self.normalize_band(temp_aligned.astype(np.float32), min_val=0.0, max_val=10000.0)
            outputs["temporal"] = temp_norm

        # 5. Output persistent files if requested
        if output_prefix:
            print(f"[Pipeline] Saving preprocessed outputs with prefix: {output_prefix}...")
            # Save normalized LISS-IV
            write_raster(
                file_path=os.path.join(self.config["directories"]["processed"], f"{output_prefix}_liss4.tif"),
                data=liss4_norm,
                profile=liss4_profile
            )
            # Save Cloud Mask
            write_raster(
                file_path=os.path.join(self.config["directories"]["masks"], f"{output_prefix}_cloud_mask.tif"),
                data=cloud_mask.astype(np.uint8),
                profile=liss4_profile,
                nodata=0
            )
            # Save Shadow Mask
            write_raster(
                file_path=os.path.join(self.config["directories"]["masks"], f"{output_prefix}_shadow_mask.tif"),
                data=shadow_mask.astype(np.uint8),
                profile=liss4_profile,
                nodata=0
            )

            # Save auxiliary if they exist
            for aux_key in ["sentinel1", "sentinel2", "dem", "temporal"]:
                if aux_key in outputs:
                    write_raster(
                        file_path=os.path.join(self.config["directories"][aux_key], f"{output_prefix}_{aux_key}.tif"),
                        data=outputs[aux_key],
                        profile=liss4_profile
                    )

        print("[Pipeline] Preprocessing completed successfully.")
        return outputs

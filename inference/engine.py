"""
High-Performance Inference Engine for Satellite Cloud Removal and Surface Reconstruction.
Supports Spatio-Temporal GAN, Conditional Diffusion, and Vision Transformer (MAE) models
with tiled sliding window processing, seamless feather-weighted stitching, and spatial CRS preservation.
"""

import os
import time
import json
import logging
import math
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
import yaml
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt

import rasterio
from rasterio.windows import Window

from models.registry import build_model_from_config
from geospatial.raster_utils import read_raster, write_raster, align_raster_to_grid
from geospatial.cloud_mask import CloudShadowMasker
from geospatial.tiling import SlidingWindowTiler, SeamlessSceneReconstructor
from geospatial.validation import GeospatialValidator

logger = logging.getLogger("Inference.Engine")


class InferenceEngine:
    """
    A unified model serving and inference framework designed for high-resolution LISS-IV imagery.
    Handles automated device selection, mixed precision, multi-modal sensor alignment,
    sliding window tiling, feathered seamless reconstruction, and output validation.
    """
    def __init__(
        self,
        model_type: str,  # "gan", "diffusion", "transformer" / "mae"
        checkpoint_path: str,
        model_config_path: str = "configs/model_config.yaml",
        geospatial_config_path: str = "configs/geospatial_config.yaml",
        device: Optional[str] = None,
        use_amp: bool = True
    ):
        self.model_type = model_type.lower()
        if self.model_type not in ["gan", "diffusion", "transformer", "mae"]:
            raise ValueError(f"Unsupported model type '{model_type}'. Choose from 'gan', 'diffusion', 'transformer'.")

        # Select Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.use_amp = use_amp and self.device.type == "cuda"
        logger.info(f"Inference Engine mapping to hardware device: {self.device} (AMP: {self.use_amp})")

        # Load configurations
        self.model_config = self._load_yaml_config(model_config_path)
        self.geospatial_config = self._load_yaml_config(geospatial_config_path)

        # Initialize Geospatial Validator
        self.validator = GeospatialValidator(
            max_nodata_ratio=self.geospatial_config.get("validation", {}).get("max_nodata_ratio", 0.25),
            min_valid_pixel=self.geospatial_config.get("validation", {}).get("min_valid_pixel_value", 0.0),
            max_valid_pixel=self.geospatial_config.get("validation", {}).get("max_valid_pixel_value", 10000.0)
        )

        # Initialize Cloud Masker for automatic mask extraction
        cm_cfg = self.geospatial_config.get("cloud_masking", {})
        self.masker = CloudShadowMasker(
            brightness_threshold=cm_cfg.get("brightness_threshold", 0.35),
            thin_cloud_threshold=cm_cfg.get("thin_cloud_threshold", 0.22),
            nir_shadow_threshold=cm_cfg.get("nir_shadow_threshold", 0.12),
            shadow_dilation_pixels=cm_cfg.get("shadow_dilation_pixels", 5),
            cloud_dilation_pixels=cm_cfg.get("cloud_dilation_pixels", 3)
        )

        # Initialize and load model
        self._init_model(checkpoint_path)

        # If Diffusion model is loaded, pre-calculate beta schedule parameters
        if self.model_type == "diffusion":
            self._init_diffusion_schedule()

    def _load_yaml_config(self, path: str) -> Dict[str, Any]:
        """Safely loads a YAML configuration file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(path, "r") as f:
            return yaml.safe_load(f)

    def _init_model(self, checkpoint_path: str):
        """Instantiates model architecture from registry and loads saved checkpoint weights."""
        # Map simple model types to registered registry names
        mapping = {
            "gan": "spatio_temporal_gan_generator",
            "diffusion": "conditional_diffusion_unet",
            "transformer": "geospatial_vit_mae",
            "mae": "geospatial_vit_mae"
        }
        registry_name = mapping[self.model_type]

        logger.info(f"Instantiating model architecture: '{registry_name}'")
        self.model = build_model_from_config(registry_name, self.model_config)

        # Load weights
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        logger.info(f"Loading weights from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        # Strip DataParallel/DistributedDataParallel prefix 'module.' if it was saved with one
        clean_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                clean_state_dict[k[7:]] = v
            else:
                clean_state_dict[k] = v

        self.model.load_state_dict(clean_state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()
        logger.info("Model loaded and initialized in evaluation mode successfully.")

    def _init_diffusion_schedule(self):
        """Initializes standard cosine beta schedules for diffusion sampling."""
        self.num_timesteps = 1000
        steps = self.num_timesteps + 1
        x = torch.linspace(0, self.num_timesteps, steps)
        
        # Cosine schedule
        alphas_cumprod = torch.cos(((x / self.num_timesteps) + 0.008) / (1.008) * (math.pi / 2)) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        
        self.betas = torch.clip(betas, 0.0001, 0.02).to(self.device)
        self.alphas = (1.0 - self.betas).to(self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(self.device)

    @torch.no_grad()
    def denoise_sample(
        self,
        liss4_tensor: torch.Tensor,
        auxiliary_tensors: Optional[List[torch.Tensor]] = None,
        num_steps: int = 10
    ) -> torch.Tensor:
        """
        Executes a conditional multi-step reverse diffusion sampling process.
        Uses the cloudy input LISS-IV as a late-stage initial conditional state
        to accelerate convergence while retaining spatial structures.
        """
        B, C, H, W = liss4_tensor.shape
        # We start at late-stage step T=100 (out of 1000) for refinement to speed up inference
        t_start = 100
        t_tensor = torch.full((B,), t_start, device=self.device, dtype=torch.long)
        alpha_bar_t = self.alphas_cumprod[t_start].view(B, 1, 1, 1)

        # Blend cloudy image with noise
        noise = torch.randn_like(liss4_tensor)
        x = torch.sqrt(alpha_bar_t) * liss4_tensor + torch.sqrt(1.0 - alpha_bar_t) * noise

        # Perform fast iterative reverse denoising
        step_size = max(1, t_start // num_steps)
        timesteps = list(range(0, t_start, step_size))

        for step_idx in reversed(timesteps):
            t_curr = torch.full((B,), step_idx, device=self.device, dtype=torch.long)
            pred_noise = self.model(x, t_curr, auxiliary_tensors)

            alpha_t = self.alphas[step_idx]
            alpha_bar_t = self.alphas_cumprod[step_idx]
            beta_t = self.betas[step_idx]

            if step_idx > 0:
                z = torch.randn_like(x)
            else:
                z = torch.zeros_like(x)

            # Reverse step formula
            coef1 = 1.0 / torch.sqrt(alpha_t)
            coef2 = (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)
            x = coef1 * (x - coef2 * pred_noise) + torch.sqrt(beta_t) * z

        return torch.clamp(x, 0.0, 1.0)

    @torch.no_grad()
    def predict_batch(
        self,
        liss4: torch.Tensor,
        auxiliary_tensors: Optional[List[torch.Tensor]] = None,
        diffusion_steps: int = 10
    ) -> torch.Tensor:
        """
        Runs model forward pass on a batched PyTorch tensor.
        Ensures consistent device placement, typecasting, and mixed precision.
        """
        # Ensure inputs are placed on device
        liss4 = liss4.to(self.device)
        if auxiliary_tensors is not None:
            auxiliary_tensors = [t.to(self.device) for t in auxiliary_tensors if t is not None]

        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            if self.model_type == "gan":
                reconstructed = self.model(liss4, auxiliary_tensors)
                
            elif self.model_type == "diffusion":
                # Check if we should use fast single-step or rigorous multi-step sampler
                if diffusion_steps <= 1:
                    t_val = torch.zeros((liss4.shape[0],), device=self.device).long()
                    pred_noise = self.model(liss4, t_val, auxiliary_tensors)
                    # Simulated single-step reverse
                    reconstructed = torch.clamp(liss4 - pred_noise * 0.1, 0.0, 1.0)
                else:
                    reconstructed = self.denoise_sample(liss4, auxiliary_tensors, num_steps=diffusion_steps)
                    
            elif self.model_type in ["transformer", "mae"]:
                stacked = torch.cat([liss4] + auxiliary_tensors, dim=1) if auxiliary_tensors else liss4
                reconstructed, _ = self.model(stacked, mask_ratio=0.0) # Zero mask ratio during inference
                
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")

        # Clip final floating bounds
        return torch.clamp(reconstructed, 0.0, 1.0)

    def _normalize_band(self, data: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
        """Scales a band array from its native physical scale to [0.0, 1.0]."""
        clipped = np.clip(data, min_val, max_val)
        return (clipped - min_val) / (max_val - min_val + 1e-6)

    def _denormalize_band(self, data: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
        """Scales a band array from [0.0, 1.0] back to its native physical scale."""
        denormed = data * (max_val - min_val) + min_val
        return np.clip(denormed, min_val, max_val)

    def predict_scene(
        self,
        liss4_path: str,
        sentinel1_path: Optional[str] = None,
        sentinel2_path: Optional[str] = None,
        dem_path: Optional[str] = None,
        temporal_path: Optional[str] = None,
        output_dir: str = "outputs",
        output_prefix: str = "restored",
        solar_azimuth: Optional[float] = None,
        solar_elevation: Optional[float] = None,
        tile_size: int = 512,
        stride: int = 256,
        diffusion_steps: int = 10,
        save_confidence: bool = True,
        progress_callback: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Executes complete end-to-end scene-level prediction.
        Performs tile extraction, independent tile inference, feathered blending,
        confidence mapping, and writes fully referenced georeferenced output.
        """
        start_time = time.time()
        logger.info(f"Initiating full scene reconstruction on: {liss4_path}")

        # 1. Validate File and Load master LISS-IV
        is_valid_base, errors = self.validator.validate_raster_profile(liss4_path)
        if not is_valid_base:
            raise ValueError(f"LISS-IV base image validation failed: {errors}")

        liss4_data, liss4_profile = read_raster(liss4_path)
        if len(liss4_data.shape) == 2:
            raise ValueError("LISS-IV image expects 3 bands (Green, Red, NIR).")

        H, W = liss4_profile["height"], liss4_profile["width"]
        logger.info(f"Loaded master LISS-IV raster of dimension: {W}x{H} (channels: {liss4_data.shape[0]})")

        # Normalize Master LISS-IV input
        min_v = self.geospatial_config.get("validation", {}).get("min_valid_pixel_value", 0.0)
        max_v = self.geospatial_config.get("validation", {}).get("max_valid_pixel_value", 10000.0)
        liss4_norm = self._normalize_band(liss4_data.astype(np.float32), min_v, max_v)

        # 2. Automated Cloud and Shadow masking
        logger.info("Running automated cloud and shadow segmentation...")
        cloud_mask, shadow_mask = self.masker.generate_liss4_masks(
            liss4_data=liss4_norm,
            solar_azimuth=solar_azimuth,
            solar_elevation=solar_elevation,
            pixel_resolution=self.geospatial_config.get("spatial", {}).get("target_resolution", 5.8)
        )
        combined_mask = cloud_mask | shadow_mask

        # 3. Load and Align Auxiliary Datasets to Grid
        aligned_aux_dict = {}

        if sentinel1_path:
            logger.info("Aligning and co-registering Sentinel-1 SAR...")
            s1_aligned = align_raster_to_grid(sentinel1_path, liss4_profile)
            # Normalize DB scaling [-30, 0] to [0, 1]
            s1_norm = np.clip((s1_aligned + 30.0) / 30.0, 0.0, 1.0)
            aligned_aux_dict["sentinel1"] = s1_norm

        if sentinel2_path:
            logger.info("Aligning and co-registering Sentinel-2 Optical...")
            s2_aligned = align_raster_to_grid(sentinel2_path, liss4_profile)
            s2_norm = self._normalize_band(s2_aligned.astype(np.float32), 0.0, 10000.0)
            aligned_aux_dict["sentinel2"] = s2_norm

        if dem_path:
            logger.info("Aligning and co-registering Digital Elevation Model (DEM)...")
            dem_aligned = align_raster_to_grid(dem_path, liss4_profile)
            # Normalize DEM using global min-max
            dem_min, dem_max = dem_aligned.min(), dem_aligned.max()
            dem_norm = (dem_aligned - dem_min) / (dem_max - dem_min + 1e-6)
            aligned_aux_dict["dem"] = dem_norm

        if temporal_path:
            logger.info("Aligning and co-registering Temporal Reference LISS-IV...")
            temp_aligned = align_raster_to_grid(temporal_path, liss4_profile)
            temp_norm = self._normalize_band(temp_aligned.astype(np.float32), 0.0, 10000.0)
            aligned_aux_dict["temporal"] = temp_norm

        # 4. Tiled Sliding Window Extraction
        tiler = SlidingWindowTiler(tile_size=tile_size, stride=stride)
        tiles = tiler.get_tiles(liss4_norm, liss4_profile)
        logger.info(f"Scene partitioned into {len(tiles)} tiles of size {tile_size}x{tile_size}.")

        # 5. Seamless Scene Reconstruction Orchestrator
        reconstructor = SeamlessSceneReconstructor(scene_height=H, scene_width=W, channels=3)

        # Track execution metrics
        inference_times = []
        skipped_tiles = 0

        # Processing loop
        for tile_idx, tile in enumerate(tiles):
            row_off = tile["row_off"]
            col_off = tile["col_off"]
            curr_h = tile["height"]
            curr_w = tile["width"]
            is_valid = tile["is_valid"]

            # If tile contains too much missing data (no-data), skip it
            if not is_valid:
                skipped_tiles += 1
                continue

            # Extract patches
            liss4_patch = tile["data"] # Shape (3, tile_size, tile_size)
            
            # Slice co-registered auxiliary maps to exact same tile boundary
            aux_patches = []
            
            # Map auxiliary configuration order
            for key in ["sentinel1", "sentinel2", "dem", "temporal"]:
                if key in aligned_aux_dict:
                    full_aux_arr = aligned_aux_dict[key]
                    # Handle multiple bands or single band
                    if len(full_aux_arr.shape) == 2:
                        aux_slice = full_aux_arr[row_off:row_off + curr_h, col_off:col_off + curr_w]
                        # Apply spatial padding near edges
                        if curr_h < tile_size or curr_w < tile_size:
                            aux_slice = np.pad(aux_slice, ((0, tile_size - curr_h), (0, tile_size - curr_w)), mode="symmetric")
                        aux_patches.append(aux_slice)
                    else:
                        aux_slice = full_aux_arr[:, row_off:row_off + curr_h, col_off:col_off + curr_w]
                        # Apply spatial padding near edges
                        if curr_h < tile_size or curr_w < tile_size:
                            aux_slice = np.pad(aux_slice, ((0, 0), (0, tile_size - curr_h), (0, tile_size - curr_w)), mode="symmetric")
                        aux_patches.append(aux_slice)

            # Convert tile arrays to PyTorch Tensors
            liss4_tensor = torch.from_numpy(liss4_patch).unsqueeze(0).float() # (1, 3, tile_size, tile_size)
            
            aux_tensors = []
            for patch in aux_patches:
                if len(patch.shape) == 2:
                    p_tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float() # (1, 1, T, T)
                else:
                    p_tensor = torch.from_numpy(patch).unsqueeze(0).float() # (1, C, T, T)
                aux_tensors.append(p_tensor)

            # Execute Model Inference
            t_start_tile = time.time()
            try:
                pred_patch = self.predict_batch(
                    liss4_tensor, 
                    auxiliary_tensors=aux_tensors, 
                    diffusion_steps=diffusion_steps
                )
                # Transfer predicted tensor back to numpy array
                pred_np = pred_patch.squeeze(0).cpu().numpy() # (3, tile_size, tile_size)
            except Exception as e:
                logger.error(f"Inference failed on tile {tile_idx} (offsets: Row={row_off}, Col={col_off}): {str(e)}")
                # Recovery step: fall back to original liss4 cloudy patch as backup
                pred_np = liss4_patch
            
            inference_times.append(time.time() - t_start_tile)

            # Feed predicted output back into spatial reconstructor
            reconstructor.add_tile(
                tile_data=pred_np,
                row_off=row_off,
                col_off=col_off,
                active_h=curr_h,
                active_w=curr_w
            )

            # Fire progress update
            if progress_callback is not None:
                try:
                    progress_callback(float((tile_idx + 1) / len(tiles) * 100.0))
                except Exception as cb_err:
                    logger.warning(f"Failed to fire progress callback: {str(cb_err)}")

        # 6. Finalize feathered blending of the reconstructed full scene
        reconstructed_norm = reconstructor.finalize(default_fill=0.0)

        # 7. Post-processing
        # Denormalize reconstructed LISS-IV back to physical digital numbers
        reconstructed_denorm = self._denormalize_band(reconstructed_norm, min_v, max_v)
        
        # Clip back to valid pixel range and cast to original image data type
        target_dtype = liss4_profile.get("dtype", "uint16")
        reconstructed_final = np.clip(reconstructed_denorm, min_v, max_v).astype(target_dtype)

        # Only replace cloudy regions with the reconstructed output (preserves clear-sky pixels exactly)
        # 0 = clear, 1 = cloudy/reconstructed
        final_composited = liss4_data.copy()
        for c in range(final_composited.shape[0]):
            final_composited[c, combined_mask] = reconstructed_final[c, combined_mask]

        # 8. Render Spatial Confidence Mapping
        confidence_map = np.ones((H, W), dtype=np.float32) * 0.98
        if np.any(combined_mask):
            # Distance transform: confidence drops as we go deeper into large cloudy centers
            dist_to_clear = distance_transform_edt(combined_mask)
            # Normalize confidence based on cloud/shadow distance decay
            decay = 0.35 * (1.0 - np.exp(-dist_to_clear / 30.0))
            confidence_map[combined_mask] = 0.85 - decay[combined_mask]

        # 9. Output Metadata Verification
        os.makedirs(output_dir, exist_ok=True)
        is_output_valid, integrity_metrics = self.validator.validate_data_integrity(final_composited, nodata_val=liss4_profile.get("nodata", 0))
        logger.info(f"Verification of metadata and data integrity for output: {integrity_metrics}")

        # 10. Persist Output Rasters preserving CRS and Extents
        out_path = os.path.join(output_dir, f"{output_prefix}_reconstructed.tif")
        write_raster(out_path, final_composited, liss4_profile)
        logger.info(f"Persisted clean reconstructed GeoTIFF to: {out_path}")

        mask_out_path = os.path.join(output_dir, f"{output_prefix}_cloud_mask.tif")
        # Save cloud mask as single-channel uint8
        mask_profile = liss4_profile.copy()
        mask_profile.update({"count": 1, "dtype": "uint8", "nodata": 0})
        write_raster(mask_out_path, combined_mask.astype(np.uint8), mask_profile)
        logger.info(f"Persisted cloud mask GeoTIFF to: {mask_out_path}")

        if save_confidence:
            conf_out_path = os.path.join(output_dir, f"{output_prefix}_confidence.tif")
            conf_profile = liss4_profile.copy()
            conf_profile.update({"count": 1, "dtype": "float32", "nodata": None})
            write_raster(conf_out_path, confidence_map, conf_profile)
            logger.info(f"Persisted confidence map GeoTIFF to: {conf_out_path}")

        # 11. Compile Structured Logs
        total_time = time.time() - start_time
        inference_summary = {
            "timestamp": time.time(),
            "master_liss4_scene": liss4_path,
            "dimensions": f"{W}x{H}",
            "model_type": self.model_type,
            "total_tiles_processed": len(tiles) - skipped_tiles,
            "skipped_tiles": skipped_tiles,
            "mean_inference_time_per_tile_sec": float(np.mean(inference_times)) if inference_times else 0.0,
            "total_execution_time_sec": total_time,
            "validation_passed": is_output_valid,
            "integrity_diagnostics": integrity_metrics,
            "output_paths": {
                "reconstructed_image": out_path,
                "cloud_mask": mask_out_path,
                "confidence_map": conf_out_path if save_confidence else None
            }
        }

        log_path = os.path.join(output_dir, f"{output_prefix}_inference_log.json")
        with open(log_path, "w") as f:
            json.dump(inference_summary, f, indent=4)
        logger.info(f"Saved structured execution logs to: {log_path}")

        return inference_summary

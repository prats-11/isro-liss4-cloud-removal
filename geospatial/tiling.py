"""
Image Tiling and Reconstruction Utilities.
Provides sliding window patch extraction with geographic tracking and seamless
weight-blended reconstruction for large-scale satellite scenes.
"""

from typing import Dict, Any, List, Tuple, Generator, Optional
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine

class SlidingWindowTiler:
    """
    A robust sliding window patch extractor that handles padding, nodata constraints,
    and calculates georeferenced metadata for each tile.
    """
    def __init__(
        self, 
        tile_size: int = 512, 
        stride: int = 256, 
        nodata_threshold: float = 0.1
    ):
        self.tile_size = tile_size
        self.stride = stride
        self.nodata_threshold = nodata_threshold

    def get_tiles(
        self, 
        data: np.ndarray, 
        profile: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Extracts non-overlapping or overlapping patches from the input scene data,
        tracking each tile's localized affine transform, pixel coordinates, and spatial metadata.

        Args:
            data (np.ndarray): Geospatial band data array of shape (C, H, W) or (H, W).
            profile (Dict[str, Any]): Master profile of the source raster.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries representing individual tiles:
                - "data": np.ndarray tile patch.
                - "window": rasterio.windows.Window representing the pixel slice.
                - "transform": local Affine transform for the tile.
                - "row_off": starting pixel row offset in full scene.
                - "col_off": starting pixel column offset in full scene.
                - "is_valid": bool, whether the tile passes the nodata threshold check.
        """
        if len(data.shape) == 2:
            channels = 1
            height, width = data.shape
            data_3d = np.expand_dims(data, axis=0)
        else:
            channels, height, width = data.shape
            data_3d = data

        base_transform = profile["transform"]
        tiles = []

        # Iterate in grid with stride
        for r in range(0, height, self.stride):
            for c in range(0, width, self.stride):
                # Calculate actual tile boundaries (clip to image dimensions)
                r_end = min(r + self.tile_size, height)
                c_end = min(c + self.tile_size, width)
                
                # Determine slice dimensions
                curr_h = r_end - r
                curr_w = c_end - c

                # Skip tiny edge fragments if not padding, or if size is too small
                if curr_h < self.tile_size // 4 or curr_w < self.tile_size // 4:
                    continue

                # Slice window data
                tile_slice = data_3d[:, r:r_end, c:c_end]

                # Apply padding if the window is smaller than tile_size
                if curr_h < self.tile_size or curr_w < self.tile_size:
                    pad_h = self.tile_size - curr_h
                    pad_w = self.tile_size - curr_w
                    tile_slice = np.pad(
                        tile_slice,
                        ((0, 0), (0, pad_h), (0, pad_w)),
                        mode="symmetric"
                    )

                # Localized spatial transform for this window
                # Shift origin of the bounding transform using rasterio helper
                tile_transform = rasterio.transform.from_bounds(
                    *rasterio.windows.bounds(
                        Window(c, r, curr_w, curr_h), base_transform
                    ),
                    width=self.tile_size,
                    height=self.tile_size
                )

                # Nodata check (assume 0 or profile's nodata value represents missing data)
                nodata_val = profile.get("nodata", 0)
                if nodata_val is None:
                    nodata_val = 0
                
                missing_mask = (tile_slice == nodata_val)
                nodata_ratio = np.sum(missing_mask) / tile_slice.size
                is_valid = nodata_ratio <= self.nodata_threshold

                tiles.append({
                    "data": tile_slice if channels > 1 else np.squeeze(tile_slice, axis=0),
                    "window": Window(c, r, curr_w, curr_h),
                    "transform": tile_transform,
                    "row_off": r,
                    "col_off": c,
                    "height": curr_h,
                    "width": curr_w,
                    "is_valid": is_valid
                })

        return tiles


class SeamlessSceneReconstructor:
    """
    Reconstructs full-size satellite scenes from localized patch predictions.
    Utilizes a linear or cosine feathered weighting window to eliminate edge and seam line mismatches.
    """
    def __init__(self, scene_height: int, scene_width: int, channels: int = 3):
        self.height = scene_height
        self.width = scene_width
        self.channels = channels
        
        # Grid accumulator arrays for pixel values and blend weights
        self.data_accumulator = np.zeros((channels, scene_height, scene_width), dtype=np.float32)
        self.weight_accumulator = np.zeros((scene_height, scene_width), dtype=np.float32)

    def _get_feather_weight(self, h: int, w: int) -> np.ndarray:
        """
        Generates a 2D distance-to-edge weight map using a 1D cosine-bell feathering window.
        """
        # Create 1D weight functions
        y = np.sin(np.linspace(0, np.pi, h)) ** 2
        x = np.sin(np.linspace(0, np.pi, w)) ** 2
        # Outer product to create 2D weight matrix
        return np.outer(y, x).astype(np.float32)

    def add_tile(self, tile_data: np.ndarray, row_off: int, col_off: int, active_h: int, active_w: int) -> None:
        """
        Accumulates a predicted tile into the master coordinate grid.

        Args:
            tile_data (np.ndarray): Reconstructed model prediction, shape (C, H, W) or (H, W).
            row_off (int): Row offset of the tile inside the original scene.
            col_off (int): Column offset of the tile inside the original scene.
            active_h (int): The unpadded height dimension of the actual window slice.
            active_w (int): The unpadded width dimension of the actual window slice.
        """
        if len(tile_data.shape) == 2:
            tile_data_3d = np.expand_dims(tile_data, axis=0)
        else:
            tile_data_3d = tile_data

        # Slice to the active, unpadded region
        cropped_data = tile_data_3d[:, :active_h, :active_w]
        
        # Calculate localized feathering weights for active region
        weight_map = self._get_feather_weight(active_h, active_w)

        # Accumulate weighted values
        self.data_accumulator[:, row_off:row_off + active_h, col_off:col_off + active_w] += (
            cropped_data * weight_map
        )
        self.weight_accumulator[row_off:row_off + active_h, col_off:col_off + active_w] += weight_map

    def finalize(self, default_fill: float = 0.0) -> np.ndarray:
        """
        Divides accumulated pixel metrics by total weights to compute average blended predictions.

        Returns:
            np.ndarray: Reconstructed seamless image scene of shape (C, H, W).
        """
        # Avoid division by zero on unvisited edge pixels
        valid_mask = self.weight_accumulator > 1e-5
        
        reconstructed = np.full_like(self.data_accumulator, default_fill)
        
        # Dynamic broadcast of 2D weight mask to channels
        for c in range(self.channels):
            reconstructed[c, valid_mask] = (
                self.data_accumulator[c, valid_mask] / self.weight_accumulator[valid_mask]
            )

        if self.channels == 1:
            reconstructed = np.squeeze(reconstructed, axis=0)

        return reconstructed

"""
PyTorch Dataset and Augmentation Pipeline for Cloud Removal.
Implements multi-modal inputs, aligned geospatial augmentation,
optional in-memory caching, and PyTorch DataLoader generation.
"""

import os
from typing import Dict, Any, List, Tuple, Optional, Union
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from geospatial.raster_utils import read_raster
from geospatial.tiling import SlidingWindowTiler

def get_augmentation_pipeline(
    patch_size: int,
    config: Dict[str, Any]
) -> A.Compose:
    """
    Constructs a coordinate-synchronized spatial and spectral augmentation pipeline
    using Albumentations. All spatial operations (flips, rotations, elastic warping)
    are applied identically across multiple aligned input bands/sensors and cloud masks.

    Args:
        patch_size (int): Size of the square patch to crop/resize.
        config (Dict[str, Any]): Augmentation config hyperparameters.

    Returns:
        A.Compose: The configured Albumentations augmentation pipeline.
    """
    aug_cfg = config.get("augmentations", {})
    
    transforms = []

    # Spatial augmentations - coordinate preserving
    if aug_cfg.get("horizontal_flip_prob", 0.0) > 0:
        transforms.append(A.HorizontalFlip(p=aug_cfg["horizontal_flip_prob"]))
        
    if aug_cfg.get("vertical_flip_prob", 0.0) > 0:
        transforms.append(A.VerticalFlip(p=aug_cfg["vertical_flip_prob"]))
        
    if aug_cfg.get("random_rotate_90_prob", 0.0) > 0:
        transforms.append(A.RandomRotate90(p=aug_cfg["random_rotate_90_prob"]))

    if aug_cfg.get("elastic_transform_prob", 0.0) > 0:
        transforms.append(A.ElasticTransform(
            alpha=1, 
            sigma=50, 
            alpha_affine=50, 
            p=aug_cfg["elastic_transform_prob"]
        ))

    # Add final resizing / cropping to exact target size
    transforms.append(A.RandomCrop(height=patch_size, width=patch_size, always_apply=True))
    
    # Convert to PyTorch Tensor structure
    transforms.append(ToTensorV2())

    # Create joint composition specifying targets for secondary sensors
    return A.Compose(
        transforms,
        additional_targets={
            "mask": "mask",
            "sentinel1": "image",
            "sentinel2": "image",
            "dem": "image",
            "temporal": "image"
        }
    )


class CloudRemovalDataset(Dataset):
    """
    Custom PyTorch Dataset representing multi-modal satellite grids.
    Extracts, coordinates, augments, and batches patches of:
    - Cloudy LISS-IV (Input)
    - Cloud and Shadow Masks (Target mask region)
    - Ground-truth (Clean targets / temporal alignments)
    - Sentinel-1 (Radar structure, optional)
    - Sentinel-2 (Coarser spectral reference, optional)
    - DEM (Topographic boundaries, optional)
    """
    def __init__(
        self,
        scene_list: List[Dict[str, Any]],
        patch_size: int = 512,
        stride: int = 256,
        transform: Optional[A.Compose] = None,
        cache_in_memory: bool = False,
        config: Optional[Dict[str, Any]] = None
    ):
        self.scenes = scene_list
        self.patch_size = patch_size
        self.stride = stride
        self.transform = transform
        self.cache_in_memory = cache_in_memory
        self.config = config or {}

        self.tiler = SlidingWindowTiler(
            tile_size=self.patch_size,
            stride=self.stride,
            nodata_threshold=0.1
        )

        # Pre-cache tile catalogs to build flat patch indexing
        self.patches: List[Dict[str, Any]] = []
        self._build_patch_catalog()

        # In-memory memory cache structure
        self.cache: Dict[int, Dict[str, torch.Tensor]] = {}

    def _build_patch_catalog(self) -> None:
        """
        Parses all large scenes in scene_list, slices them into sliding windows,
        and saves indices so __getitem__ is direct and constant-time (O(1)).
        """
        print("[Dataset] Indexing and tiling large scenes into patch catalogs...")
        for scene in self.scenes:
            # Open LISS-IV to extract shape and grid specifications
            try:
                # Load normalized LISS-IV and profile
                liss4_data, profile = read_raster(scene["liss4"])
                
                # Get window locations from SlidingWindowTiler
                tile_meta = self.tiler.get_tiles(liss4_data, profile)

                for tile in tile_meta:
                    # Ignore invalid, mostly nodata tiles
                    if not tile["is_valid"]:
                        continue

                    patch_descriptor = {
                        "scene_id": scene["scene_id"],
                        "window": tile["window"],
                        "row_off": tile["row_off"],
                        "col_off": tile["col_off"],
                        "height": tile["height"],
                        "width": tile["width"],
                        # Save absolute paths to read slices from
                        "liss4_path": scene["liss4"],
                        "cloud_mask_path": scene["cloud_mask"],
                        "shadow_mask_path": scene["shadow_mask"],
                        "sentinel1_path": scene.get("sentinel1", ""),
                        "sentinel2_path": scene.get("sentinel2", ""),
                        "dem_path": scene.get("dem", ""),
                        "temporal_path": scene.get("temporal", "")
                    }
                    self.patches.append(patch_descriptor)
            except Exception as e:
                print(f"[Dataset] Failed to index scene {scene['scene_id']}: {str(e)}")

        print(f"[Dataset] Registered a total of {len(self.patches)} valid {self.patch_size}x{self.patch_size} patches.")

    def __len__(self) -> int:
        return len(self.patches)

    def _load_patch_data(self, idx: int) -> Dict[str, np.ndarray]:
        """Loads a slice of the raster files corresponding to a tile's spatial window."""
        patch = self.patches[idx]
        window = patch["window"]

        # Read LISS-IV slice
        with rasterio.open(patch["liss4_path"]) as src:
            liss4_slice = src.read(window=window)
            # Standardize channels: should be (H, W, C) for Albumentations
            # If (C, H, W), transpose to (H, W, C)
            if len(liss4_slice.shape) == 3:
                liss4_slice = np.transpose(liss4_slice, (1, 2, 0))

        # Read Cloud Mask slice
        with rasterio.open(patch["cloud_mask_path"]) as src:
            cloud_mask_slice = src.read(1, window=window).astype(np.float32)

        # Read Shadow Mask slice (optional)
        shadow_mask_slice = None
        if patch["shadow_mask_path"]:
            with rasterio.open(patch["shadow_mask_path"]) as src:
                shadow_mask_slice = src.read(1, window=window).astype(np.float32)

        data_dict = {
            "image": liss4_slice,
            "mask": cloud_mask_slice
        }

        if shadow_mask_slice is not None:
            data_dict["shadow_mask"] = shadow_mask_slice

        # Load auxiliary sensors if present
        for key in ["sentinel1", "sentinel2", "dem", "temporal"]:
            path_key = f"{key}_path"
            if patch.get(path_key):
                with rasterio.open(patch[path_key]) as src:
                    slice_data = src.read(window=window)
                    if len(slice_data.shape) == 3:
                        slice_data = np.transpose(slice_data, (1, 2, 0))
                    else:
                        slice_data = np.expand_dims(slice_data, axis=-1)
                    data_dict[key] = slice_data.astype(np.float32)

        return data_dict

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Return from cache if available
        if self.cache_in_memory and idx in self.cache:
            return self.cache[idx]

        raw_data = self._load_patch_data(idx)

        # Prepare arguments for Albumentations Compose
        # All extra targets should be provided explicitly
        alb_args = {
            "image": raw_data["image"],
            "mask": raw_data["mask"]
        }

        # Dynamically append auxiliary targets if present
        for key in ["sentinel1", "sentinel2", "dem", "temporal"]:
            if key in raw_data:
                alb_args[key] = raw_data[key]

        # Apply spatial/spectral transforms
        if self.transform:
            transformed = self.transform(**alb_args)
        else:
            # Default fallback: transpose to channel-first PyTorch tensors
            transformed = {}
            for k, v in alb_args.items():
                if len(v.shape) == 3:
                    # (H, W, C) -> (C, H, W)
                    transformed[k] = torch.from_numpy(np.transpose(v, (2, 0, 1)))
                else:
                    # (H, W) -> (1, H, W)
                    transformed[k] = torch.from_numpy(np.expand_dims(v, axis=0))

        # Build output record
        out_batch = {
            "image": transformed["image"].float(),   # Normalized LISS-IV
            "mask": transformed["mask"].float()      # Cloud Mask (0 or 1)
        }

        if "shadow_mask" in raw_data:
            # Handle shadow mask transforms manually or convert
            s_mask = raw_data["shadow_mask"]
            if self.transform:
                # Use Albumentations mask transform specifically for shadow mask
                s_transformed = self.transform(image=raw_data["image"], mask=s_mask)
                out_batch["shadow_mask"] = s_transformed["mask"].float()
            else:
                out_batch["shadow_mask"] = torch.from_numpy(np.expand_dims(s_mask, axis=0)).float()

        # Append augmented auxiliary sensors
        for key in ["sentinel1", "sentinel2", "dem", "temporal"]:
            if key in transformed:
                out_batch[key] = transformed[key].float()

        # Meta properties for diagnostic debugging or georeferenced output stitching
        patch_info = self.patches[idx]
        out_batch["row_off"] = torch.tensor(patch_info["row_off"], dtype=torch.long)
        out_batch["col_off"] = torch.tensor(patch_info["col_off"], dtype=torch.long)
        out_batch["height"] = torch.tensor(patch_info["height"], dtype=torch.long)
        out_batch["width"] = torch.tensor(patch_info["width"], dtype=torch.long)

        if self.cache_in_memory:
            self.cache[idx] = out_batch

        return out_batch


def create_dataloader(
    scene_list: List[Dict[str, Any]],
    config: Dict[str, Any],
    is_training: bool = True
) -> DataLoader:
    """
    Generates a production PyTorch DataLoader with optimized multi-processing workers,
    pin memory capabilities, and coordinate-synchronized geographic augmentations.

    Args:
        scene_list (List[Dict[str, Any]]): List of matching scene groups from SceneIndexer.
        config (Dict[str, Any]): Master pipeline configuration dictionary.
        is_training (bool): If True, applies training augmentations and shuffles dataset.

    Returns:
        DataLoader: Fully operational PyTorch DataLoader.
    """
    ds_cfg = config.get("dataset", {})
    dl_cfg = config.get("dataloader", {})

    patch_size = ds_cfg.get("patch_size", 512)
    stride = ds_cfg.get("stride", 256) if is_training else patch_size

    # Build Albumentations transform composition
    transform = None
    if is_training:
        transform = get_augmentation_pipeline(patch_size, config)
    else:
        # Static validation/test transform: no flips/rotations, only center cropping and tensor casting
        transform = A.Compose([
            A.CenterCrop(height=patch_size, width=patch_size, always_apply=True),
            ToTensorV2()
        ], additional_targets={
            "mask": "mask",
            "sentinel1": "image",
            "sentinel2": "image",
            "dem": "image",
            "temporal": "image"
        })

    dataset = CloudRemovalDataset(
        scene_list=scene_list,
        patch_size=patch_size,
        stride=stride,
        transform=transform,
        cache_in_memory=ds_cfg.get("cache_in_memory", False),
        config=config
    )

    dataloader = DataLoader(
        dataset,
        batch_size=dl_cfg.get("batch_size", 4),
        shuffle=is_training and dl_cfg.get("shuffle_train", True),
        num_workers=dl_cfg.get("num_workers", 4),
        pin_memory=dl_cfg.get("pin_memory", True),
        drop_last=is_training and dl_cfg.get("drop_last", True)
    )

    return dataloader

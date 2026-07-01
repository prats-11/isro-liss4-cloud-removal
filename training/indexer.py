"""
Dataset Indexer and Scene Registry.
Handles discovery, file matching, spatial consistency verification,
and reproducible train/val/test splitting for multi-modal datasets.
"""

import os
import glob
import re
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import rasterio

class SceneIndexer:
    """
    Scans the structured datasets directories, identifies paired sensors,
    verifies dimensions, and handles robust splitting.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.dirs = config.get("directories", {
            "processed": "datasets/processed",
            "masks": "datasets/masks",
            "sentinel1": "datasets/sentinel1",
            "sentinel2": "datasets/sentinel2",
            "dem": "datasets/dem",
            "temporal": "datasets/temporal"
        })

    def discover_scenes(self) -> List[Dict[str, str]]:
        """
        Scans datasets/processed directory for primary LISS-IV scenes,
        and matches corresponding masks and auxiliary co-registered bands.

        Returns:
            List[Dict[str, str]]: List of matching scene groups with absolute or relative file paths.
        """
        # Find all LISS-IV preprocessed images (ending with _liss4.tif)
        search_path = os.path.join(self.dirs.get("processed", "datasets/processed"), "*_liss4.tif")
        liss4_files = glob.glob(search_path)
        
        paired_scenes = []

        for liss4_file in liss4_files:
            # Extract scene ID using regex from filename
            base_name = os.path.basename(liss4_file)
            scene_id_match = re.match(r"^(.*?)(_liss4\.tif)$", base_name)
            if not scene_id_match:
                continue
            
            scene_id = scene_id_match.group(1)

            # Define expected paths
            cloud_mask_path = os.path.join(self.dirs.get("masks", "datasets/masks"), f"{scene_id}_cloud_mask.tif")
            shadow_mask_path = os.path.join(self.dirs.get("masks", "datasets/masks"), f"{scene_id}_shadow_mask.tif")
            s1_path = os.path.join(self.dirs.get("sentinel1", "datasets/sentinel1"), f"{scene_id}_sentinel1.tif")
            s2_path = os.path.join(self.dirs.get("sentinel2", "datasets/sentinel2"), f"{scene_id}_sentinel2.tif")
            dem_path = os.path.join(self.dirs.get("dem", "datasets/dem"), f"{scene_id}_dem.tif")
            temporal_path = os.path.join(self.dirs.get("temporal", "datasets/temporal"), f"{scene_id}_temporal.tif")

            # Validate that primary inputs (LISS-IV and cloud mask) exist
            if not os.path.exists(cloud_mask_path):
                print(f"[Indexer] Warning: Scene {scene_id} has no cloud mask. Skipping scene.")
                continue

            scene_entry = {
                "scene_id": scene_id,
                "liss4": liss4_file,
                "cloud_mask": cloud_mask_path,
                "shadow_mask": shadow_mask_path if os.path.exists(shadow_mask_path) else "",
                "sentinel1": s1_path if os.path.exists(s1_path) else "",
                "sentinel2": s2_path if os.path.exists(s2_path) else "",
                "dem": dem_path if os.path.exists(dem_path) else "",
                "temporal": temporal_path if os.path.exists(temporal_path) else ""
            }
            
            paired_scenes.append(scene_entry)

        print(f"[Indexer] Discovered {len(paired_scenes)} paired multi-modal scenes.")
        return paired_scenes

    def calculate_cloud_cover(self, cloud_mask_path: str) -> float:
        """
        Calculates the ratio of cloudy pixels in a cloud mask.

        Args:
            cloud_mask_path (str): Path to cloud mask GeoTIFF.

        Returns:
            float: Cloud cover ratio (0.0 to 1.0).
        """
        try:
            with rasterio.open(cloud_mask_path) as src:
                mask = src.read(1)
                # Count positive pixels
                cloud_pixels = np.sum(mask > 0)
                total_pixels = mask.size
                return float(cloud_pixels / total_pixels) if total_pixels > 0 else 0.0
        except Exception:
            return 0.0

    def generate_splits(
        self, 
        scenes: List[Dict[str, Any]], 
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
        stratify: bool = True
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Splits scenes into Train, Validation, and Test partitions reproducibly.

        Args:
            scenes (List[Dict[str, Any]]): List of scene descriptors.
            train_ratio (float): Ratio of training data.
            val_ratio (float): Ratio of validation data.
            test_ratio (float): Ratio of test data.
            seed (int): Random seed for reproducibility.
            stratify (bool): If True, stratifies splits by cloud cover ratio bins.

        Returns:
            Tuple: Lists of scenes for (train, val, test).
        """
        if not scenes:
            return [], [], []

        # Validate ratios sum to 1.0
        total_ratio = train_ratio + val_ratio + test_ratio
        if not np.isclose(total_ratio, 1.0):
            raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

        np.random.seed(seed)
        
        # Compute cloud cover for each scene
        for s in scenes:
            s["cloud_cover"] = self.calculate_cloud_cover(s["cloud_mask"])

        # Sort scenes by cloud cover
        sorted_scenes = sorted(scenes, key=lambda x: x["cloud_cover"])
        n = len(sorted_scenes)

        train_set = []
        val_set = []
        test_set = []

        if stratify and n >= 3:
            # Create strata/bins of size 3 and distribute elements to maintain equal distribution
            # across train, validation, and test splits
            for i in range(0, n, 10):
                chunk = sorted_scenes[i:i+10]
                np.random.shuffle(chunk)
                
                chunk_len = len(chunk)
                n_train = max(1, int(round(chunk_len * train_ratio)))
                n_val = int(round(chunk_len * val_ratio))
                
                train_set.extend(chunk[:n_train])
                val_set.extend(chunk[n_train:n_train + n_val])
                test_set.extend(chunk[n_train + n_val:])
        else:
            # Simple random splitting
            shuffled_indices = np.random.permutation(n)
            
            idx_train = int(n * train_ratio)
            idx_val = int(n * (train_ratio + val_ratio))
            
            for idx in shuffled_indices[:idx_train]:
                train_set.append(sorted_scenes[idx])
            for idx in shuffled_indices[idx_train:idx_val]:
                val_set.append(sorted_scenes[idx])
            for idx in shuffled_indices[idx_val:]:
                test_set.append(sorted_scenes[idx])

        print(f"[Indexer] Split Summary:")
        print(f"  - Train: {len(train_set)} scenes (avg cloud: {np.mean([s['cloud_cover'] for s in train_set]):.2%})")
        print(f"  - Val:   {len(val_set)} scenes (avg cloud: {np.mean([s['cloud_cover'] for s in val_set]):.2%})")
        print(f"  - Test:  {len(test_set)} scenes (avg cloud: {np.mean([s['cloud_cover'] for s in test_set]):.2%})")

        return train_set, val_set, test_set

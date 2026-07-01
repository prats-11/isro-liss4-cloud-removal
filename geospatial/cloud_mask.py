"""
Cloud and Shadow Mask Generation Module.
Implements robust remote-sensing heuristics to detect thick clouds, thin clouds,
and cloud shadows from LISS-IV bands (Green, Red, NIR) and co-registered Sentinel-2 data.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import cv2
from scipy.ndimage import binary_dilation, binary_erosion

class CloudShadowMasker:
    """
    Automated processor for generating cloud, shadow, and clear-sky masks 
    from LISS-IV and Sentinel-2 satellite inputs.
    """
    def __init__(
        self,
        brightness_threshold: float = 0.35,
        thin_cloud_threshold: float = 0.22,
        nir_shadow_threshold: float = 0.12,
        shadow_dilation_pixels: int = 5,
        cloud_dilation_pixels: int = 3
    ):
        self.brightness_thresh = brightness_threshold
        self.thin_cloud_thresh = thin_cloud_threshold
        self.nir_shadow_thresh = nir_shadow_threshold
        self.shadow_dilation = shadow_dilation_pixels
        self.cloud_dilation = cloud_dilation_pixels

    def compute_spectral_flatness(self, green: np.ndarray, red: np.ndarray) -> np.ndarray:
        """
        Calculates spectral flatness between Green and Red bands.
        Clouds are highly reflective and spectrally flat in visible wavelengths,
        yielding near-equal Green and Red responses.

        Args:
            green (np.ndarray): Green band (normalized 0-1).
            red (np.ndarray): Red band (normalized 0-1).

        Returns:
            np.ndarray: Matrix where values close to 1 indicate high spectral flatness (neutral color).
        """
        # Avoid division by zero
        denom = green + red + 1e-6
        # Normalized Difference Spectral Index representing color saturation
        nd_flat = np.abs(green - red) / denom
        # Invert so 1.0 means perfectly flat (equal reflectance)
        return 1.0 - nd_flat

    def generate_liss4_masks(
        self, 
        liss4_data: np.ndarray, 
        solar_azimuth: Optional[float] = None,
        solar_elevation: Optional[float] = None,
        pixel_resolution: float = 5.8
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates cloud and cloud shadow masks from LISS-IV bands (Green, Red, NIR).

        Args:
            liss4_data (np.ndarray): Array of shape (3, H, W) where:
                                     - Channel 0: Green
                                     - Channel 1: Red
                                     - Channel 2: NIR
                                     Values should be scaled/normalized to [0, 1].
            solar_azimuth (Optional[float]): Solar azimuth angle in degrees (clockwise from North).
            solar_elevation (Optional[float]): Solar elevation angle in degrees above horizon.
            pixel_resolution (float): Pixel size in meters (default 5.8m for LISS-IV).

        Returns:
            Tuple[np.ndarray, np.ndarray]: 
                - cloud_mask: binary mask (1 for cloud, 0 for clear)
                - shadow_mask: binary mask (1 for shadow, 0 for clear)
        """
        if liss4_data.shape[0] != 3:
            raise ValueError(f"Expected LISS-IV data with 3 channels (Green, Red, NIR), got {liss4_data.shape[0]}")

        green = liss4_data[0]
        red = liss4_data[1]
        nir = liss4_data[2]

        # 1. Cloud Identification
        # Clouds are bright in both visible and NIR bands
        mean_vis = (green + red) / 2.0
        spectral_flatness = self.compute_spectral_flatness(green, red)

        # Heuristic rules for thick and thin clouds
        thick_cloud = (mean_vis > self.brightness_thresh) & (nir > 0.3) & (spectral_flatness > 0.85)
        thin_cloud = (mean_vis > self.thin_cloud_thresh) & (nir > 0.22) & (spectral_flatness > 0.90)
        
        raw_cloud_mask = thick_cloud | thin_cloud

        # Clean cloud mask using morphological closing (fill holes) then dilation
        kernel_close = np.ones((3, 3), np.uint8)
        cleaned_cloud_mask = cv2.morphologyEx(raw_cloud_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel_close)
        
        if self.cloud_dilation > 0:
            kernel_dilate = np.ones((self.cloud_dilation, self.cloud_dilation), np.uint8)
            cloud_mask = cv2.dilate(cleaned_cloud_mask, kernel_dilate).astype(bool)
        else:
            cloud_mask = cleaned_cloud_mask.astype(bool)

        # 2. Shadow Identification
        # Shadows are spectrally dark, especially in the NIR band where vegetation is bright.
        raw_shadow = (nir < self.nir_shadow_thresh) & (mean_vis < 0.15)

        # Filter shadow based on geometric projection if solar info is available
        if solar_azimuth is not None and solar_elevation is not None:
            shadow_mask = self._project_shadows_geometrically(
                cloud_mask=cloud_mask,
                raw_shadow=raw_shadow,
                solar_azimuth=solar_azimuth,
                solar_elevation=solar_elevation,
                pixel_resolution=pixel_resolution
            )
        else:
            # Fallback: Spatial proximity buffering
            # Cloud shadows are near clouds, so dilate cloud mask and intersect with raw dark regions
            buffer_kernel = np.ones((15, 15), np.uint8)
            proximity_zone = cv2.dilate(cloud_mask.astype(np.uint8), buffer_kernel).astype(bool)
            shadow_mask = raw_shadow & proximity_zone

        # Apply morphological clean up on shadows
        shadow_mask = cv2.morphologyEx(shadow_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel_close).astype(bool)
        if self.shadow_dilation > 0:
            kernel_s_dilate = np.ones((self.shadow_dilation, self.shadow_dilation), np.uint8)
            shadow_mask = cv2.dilate(shadow_mask.astype(np.uint8), kernel_s_dilate).astype(bool)

        # Ensure clouds and shadows don't overlap (clouds take priority)
        shadow_mask = shadow_mask & (~cloud_mask)

        return cloud_mask, shadow_mask

    def generate_s2_assisted_masks(
        self,
        liss4_data: np.ndarray,
        s2_aligned_data: np.ndarray,
        s2_band_mapping: Dict[str, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates precise cloud and shadow masks using aligned Sentinel-2 auxiliary bands
        such as Blue (for Whiteness) and SWIR (to separate clouds from snow/sand).

        Args:
            liss4_data (np.ndarray): Core LISS-IV array (3, H, W).
            s2_aligned_data (np.ndarray): Aligned Sentinel-2 bands matching LISS-IV grid.
            s2_band_mapping (Dict[str, int]): Mapping of band name to index in s2_aligned_data
                                             (e.g., {"blue": 0, "swir1": 1, "swir2": 2}).

        Returns:
            Tuple[np.ndarray, np.ndarray]: (cloud_mask, shadow_mask)
        """
        # Extract necessary Sentinel-2 bands
        blue_idx = s2_band_mapping["blue"]
        swir1_idx = s2_band_mapping["swir1"]

        blue = s2_aligned_data[blue_idx]
        swir1 = s2_aligned_data[swir1_idx]
        
        green = liss4_data[0]
        red = liss4_data[1]
        nir = liss4_data[2]

        # Whiteness index: clouds should have flat bright visible spectra
        mean_vis = (blue + green + red) / 3.0
        whiteness = np.sum(np.abs([blue - mean_vis, green - mean_vis, red - mean_vis]), axis=0) / mean_vis
        
        # NDSI (Normalized Difference Snow Index): Separates clouds from snow
        # Clouds are highly reflective in SWIR whereas snow is highly absorptive
        ndsi = (green - swir1) / (green + swir1 + 1e-6)

        # Custom S2-LISS4 cloud condition
        cloud_cond = (blue > 0.18) & (swir1 > 0.12) & (whiteness < 0.25) & (ndsi < 0.7)
        
        kernel = np.ones((3, 3), np.uint8)
        cloud_mask = cv2.morphologyEx(cloud_cond.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        
        # Shadows are dark in NIR and dark in S2-SWIR
        shadow_cond = (nir < self.nir_shadow_thresh) & (swir1 < 0.08)
        
        # Mask intersection using proximity dilation
        buffer_kernel = np.ones((20, 20), np.uint8)
        proximity_zone = cv2.dilate(cloud_mask.astype(np.uint8), buffer_kernel).astype(bool)
        shadow_mask = shadow_cond & proximity_zone & (~cloud_mask)

        return cloud_mask, shadow_mask

    def _project_shadows_geometrically(
        self,
        cloud_mask: np.ndarray,
        raw_shadow: np.ndarray,
        solar_azimuth: float,
        solar_elevation: float,
        pixel_resolution: float
    ) -> np.ndarray:
        """
        Estimates the spatial direction and offset of cloud shadows based on the solar position,
        then intersects this geometric projection with raw shadow-like pixels to construct high-accuracy masks.
        """
        # Convert angles to radians
        az_rad = np.radians(solar_azimuth)
        el_rad = np.radians(solar_elevation)

        # Estimating average cloud height (assumed 2000m for cumulus/stratus in typical scenes)
        avg_cloud_height_m = 2000.0
        
        # Distance to cast shadow (meters)
        shadow_distance_m = avg_cloud_height_m / np.tan(el_rad)
        # Shift in pixels
        shadow_distance_px = int(shadow_distance_m / pixel_resolution)

        # Azimuth direction vector (Sun shines FROM solar_azimuth, shadow cast TOWARDS azimuth + 180)
        opposite_az_rad = az_rad + np.pi
        dy = -np.cos(opposite_az_rad) * shadow_distance_px
        dx = np.sin(opposite_az_rad) * shadow_distance_px

        # Create geometric shift kernel (directional line)
        shift_y = int(np.round(dy))
        shift_x = int(np.round(dx))

        # Translate cloud mask to construct projected search space
        height, width = cloud_mask.shape
        translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        projected_shadow_zone = cv2.warpAffine(
            cloud_mask.astype(np.uint8), 
            translation_matrix, 
            (width, height)
        ).astype(bool)

        # Intersect with raw dark pixel constraints
        return raw_shadow & projected_shadow_zone

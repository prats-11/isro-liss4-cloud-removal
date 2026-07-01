"""
Geospatial Evaluation Metrics for Cloud Removal and Reconstruction.
Implements PSNR, SSIM, MAE, RMSE, and Region-Specific (Cloud/Non-Cloud) evaluation.
"""

import math
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import torch
import torch.nn.functional as F

def calculate_mae(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    """
    Computes Mean Absolute Error.
    Optionally computes MAE only on masked regions if mask is provided.
    """
    if mask is not None:
        # Mask shape is usually (B, 1, H, W) or (B, H, W)
        # Match target shape
        if len(mask.shape) == 3:
            mask = mask.unsqueeze(1)
        # Ensure mask is broadcastable or matches channels
        if mask.shape[1] != pred.shape[1]:
            mask = mask.expand(-1, pred.shape[1], -1, -1)
            
        masked_diff = torch.abs(pred - target) * mask
        sum_pixels = torch.sum(mask)
        if sum_pixels == 0:
            return 0.0
        return float(torch.sum(masked_diff) / sum_pixels)
    else:
        return float(torch.mean(torch.abs(pred - target)))

def calculate_rmse(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    """
    Computes Root Mean Squared Error.
    Optionally computes RMSE only on masked regions if mask is provided.
    """
    if mask is not None:
        if len(mask.shape) == 3:
            mask = mask.unsqueeze(1)
        if mask.shape[1] != pred.shape[1]:
            mask = mask.expand(-1, pred.shape[1], -1, -1)
            
        masked_sq_diff = ((pred - target) ** 2) * mask
        sum_pixels = torch.sum(mask)
        if sum_pixels == 0:
            return 0.0
        return float(torch.sqrt(torch.sum(masked_sq_diff) / sum_pixels))
    else:
        return float(torch.sqrt(torch.mean((pred - target) ** 2)))

def calculate_psnr(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None, data_range: float = 1.0) -> float:
    """
    Computes Peak Signal-to-Noise Ratio (PSNR).
    """
    mse = calculate_rmse(pred, target, mask) ** 2
    if mse == 0:
        return float('inf')
    return float(20 * math.log10(data_range / math.sqrt(mse)))

def _gaussian_window(size: int, sigma: float) -> torch.Tensor:
    """Generates a 1D Gaussian kernel."""
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / torch.sum(g)

def _create_gaussian_window_2d(size: int, channels: int, sigma: float = 1.5, device: Optional[torch.device] = None) -> torch.Tensor:
    """Generates a 2D Gaussian kernel window for multi-channel convolutions."""
    _1d_window = _gaussian_window(size, sigma).unsqueeze(1)
    _2d_window = torch.matmul(_1d_window, _1d_window.t()).unsqueeze(0).unsqueeze(0)
    window = _2d_window.expand(channels, 1, size, size).contiguous()
    if device is not None:
        window = window.to(device)
    return window

def calculate_ssim(
    pred: torch.Tensor, 
    target: torch.Tensor, 
    window_size: int = 11, 
    sigma: float = 1.5, 
    data_range: float = 1.0,
    size_average: bool = True
) -> float:
    """
    Computes Structural Similarity Index (SSIM) between two batched image tensors.
    Assumes image ranges are in [0, data_range] (typically [0, 1]).
    Shape: (B, C, H, W)
    """
    device = pred.device
    channels = pred.shape[1]
    window = _create_gaussian_window_2d(window_size, channels, sigma, device=device)

    # Constants to avoid dividing by zero
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    mu1 = F.conv2d(pred, window, padding=window_size // 2, groups=channels)
    mu2 = F.conv2d(target, window, padding=window_size // 2, groups=channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=window_size // 2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=window_size // 2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=window_size // 2, groups=channels) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return float(ssim_map.mean())
    else:
        return float(ssim_map.mean(dim=(1, 2, 3)))

def calculate_cloud_removal_metrics(
    pred: torch.Tensor, 
    target: torch.Tensor, 
    cloud_mask: torch.Tensor
) -> Dict[str, float]:
    """
    Computes standard and localized metrics evaluated independently
    inside cloudy regions (where restoration occurs) and clear regions (where fidelity is preserved).

    Args:
        pred (torch.Tensor): Reconstructed output, (B, C, H, W).
        target (torch.Tensor): Ground truth target image, (B, C, H, W).
        cloud_mask (torch.Tensor): Binary cloud mask, (B, 1, H, W) or (B, H, W).

    Returns:
        Dict[str, float]: Localized metrics dictionary.
    """
    # Standard metrics over the entire scene
    total_mae = calculate_mae(pred, target)
    total_rmse = calculate_rmse(pred, target)
    total_psnr = calculate_psnr(pred, target)
    total_ssim = calculate_ssim(pred, target)

    # Localized Cloud Masks
    if len(cloud_mask.shape) == 3:
        cloud_mask = cloud_mask.unsqueeze(1)
    
    # 1. Inside Cloud Region (cloud_mask == 1)
    cloud_region = cloud_mask
    cloud_mae = calculate_mae(pred, target, cloud_region)
    cloud_rmse = calculate_rmse(pred, target, cloud_region)
    cloud_psnr = calculate_psnr(pred, target, cloud_region)

    # 2. Clear Region / Outside Cloud (cloud_mask == 0)
    clear_region = 1.0 - cloud_mask
    clear_mae = calculate_mae(pred, target, clear_region)
    clear_rmse = calculate_rmse(pred, target, clear_region)
    clear_psnr = calculate_psnr(pred, target, clear_region)

    # Custom LPIPS - We try to import, if not available we skip/mock
    lpips_val = None
    try:
        # Optional check if user has standard lpips libraries installed
        import lpips
        # We run standard lpips calculation if package exists
        # This prevents breaking but supports real implementation if available
        loss_fn_alex = lpips.LPIPS(net='alex').to(pred.device)
        # Scale to [-1, 1] for LPIPS
        pred_scaled = pred * 2.0 - 1.0
        target_scaled = target * 2.0 - 1.0
        lpips_val = float(loss_fn_alex(pred_scaled, target_scaled).mean())
    except (ImportError, Exception):
        pass

    results = {
        "overall_mae": total_mae,
        "overall_rmse": total_rmse,
        "overall_psnr": total_psnr,
        "overall_ssim": total_ssim,
        "cloud_region_mae": cloud_mae,
        "cloud_region_rmse": cloud_rmse,
        "cloud_region_psnr": cloud_psnr,
        "clear_region_mae": clear_mae,
        "clear_region_rmse": clear_rmse,
        "clear_region_psnr": clear_psnr
    }

    if lpips_val is not None:
        results["lpips"] = lpips_val

    return results

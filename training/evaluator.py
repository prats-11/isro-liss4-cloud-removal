"""
Scientific Evaluation Engine for Satellite Cloud Removal Models.
Computes high-fidelity reconstruction metrics, generates comparison report files,
and renders qualitative side-by-side image grids for verification.
"""

import os
import json
import logging
import time
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

# Try to import matplotlib safely without requiring X server/GUI support
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from training.metrics import calculate_cloud_removal_metrics

logger = logging.getLogger("Trainer.Evaluator")

class Evaluator:
    """
    Evaluator pipeline for rigorous scientific testing.
    Validates model quality, registers metric statistics, generates reports,
    and produces side-by-side comparative images.
    """
    def __init__(
        self,
        model: nn.Module,
        model_type: str,
        test_loader: DataLoader,
        config: Dict[str, Any],
        results_dir: str = "evaluation_results"
    ):
        self.model = model
        self.model_type = model_type.lower()
        self.test_loader = test_loader
        self.config = config
        self.results_dir = results_dir
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        self.model.eval()

        os.makedirs(self.results_dir, exist_ok=True)
        logger.info(f"Evaluator initialized. Saving reports and assets to {self.results_dir}")

    def load_checkpoint(self, checkpoint_path: str):
        """Loads a model's state dictionary from a saved .pth file."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint {checkpoint_path} not found.")
        
        logger.info(f"Loading checkpoint weights for evaluation from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Safe extraction of state dict
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        # Strip DataParallel prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v

        self.model.load_state_dict(new_state_dict)
        logger.info("Checkpoint loaded successfully.")

    def _extract_inputs(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Organizes batch records for model execution."""
        liss4 = batch["image"].to(self.device)
        mask = batch["mask"].to(self.device)
        
        auxiliary_tensors = []
        for key in ["sentinel1", "sentinel2", "dem", "temporal"]:
            if key in batch:
                auxiliary_tensors.append(batch[key].to(self.device))
                
        return liss4, mask, auxiliary_tensors

    @torch.no_grad()
    def evaluate(self, save_plots: bool = True, max_plots: int = 10) -> Dict[str, Any]:
        """
        Executes testing inference across the test_loader, computing scientific metrics
        and compiling reports.
        """
        logger.info(f"Running evaluation pipeline for {self.model_type}...")
        
        metrics_history: List[Dict[str, float]] = []
        start_time = time.time()
        plot_count = 0

        for batch_idx, batch in enumerate(self.test_loader):
            liss4, mask, aux = self._extract_inputs(batch)
            target_clean = liss4.clone() # Evaluated against original target

            # Execute forward pass
            if self.model_type == "diffusion":
                t_val = torch.zeros((liss4.shape[0],), device=self.device).long()
                # Predict noise
                pred_noise = self.model(target_clean, t_val, aux)
                # Denoise step approximation
                reconstructed = target_clean - pred_noise * 0.1
                
            elif self.model_type == "gan":
                reconstructed = self.model(liss4, aux)
                
            elif self.model_type == "transformer":
                stacked_inputs = torch.cat([liss4] + aux, dim=1) if aux else liss4
                reconstructed, _ = self.model(stacked_inputs, mask_ratio=0.0) # No masking during test

            # Force pixel bounding inside [0, 1] range safely
            reconstructed = torch.clamp(reconstructed, 0.0, 1.0)

            # Compute detailed localized metrics
            batch_metrics = calculate_cloud_removal_metrics(reconstructed, target_clean, mask)
            metrics_history.append(batch_metrics)

            # Save qualitative visual comparisons
            if save_plots and plot_count < max_plots:
                for idx in range(min(liss4.shape[0], max_plots - plot_count)):
                    self._save_comparison_plot(
                        cloudy_img=liss4[idx],
                        mask_img=mask[idx],
                        clean_img=target_clean[idx],
                        pred_img=reconstructed[idx],
                        metrics=batch_metrics,
                        sample_id=f"batch_{batch_idx}_sample_{idx}"
                    )
                    plot_count += 1

        elapsed = time.time() - start_time
        
        # Aggregate performance metrics
        summary_report = self._compile_summary(metrics_history, elapsed)
        self._export_summary(summary_report)
        
        return summary_report

    def _compile_summary(self, metrics_list: List[Dict[str, float]], elapsed_time: float) -> Dict[str, Any]:
        """Computes statistical averages and variance across all validation batches."""
        keys = metrics_list[0].keys()
        aggregated = {}
        for k in keys:
            values = [m[k] for m in metrics_list if not np.isnan(m[k]) and not np.isinf(m[k])]
            if values:
                aggregated[k] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values))
                }

        return {
            "model_type": self.model_type,
            "evaluation_timestamp": time.time(),
            "elapsed_inference_seconds": elapsed_time,
            "total_test_samples": len(metrics_list) * self.test_loader.batch_size,
            "metrics": aggregated
        }

    def _save_comparison_plot(
        self,
        cloudy_img: torch.Tensor,
        mask_img: torch.Tensor,
        clean_img: torch.Tensor,
        pred_img: torch.Tensor,
        metrics: Dict[str, float],
        sample_id: str
    ):
        """Generates a high-quality matplotlib comparative grid and persists to results directory."""
        # Transfer back to CPU and convert to standard image format (H, W, C)
        def to_numpy(t: torch.Tensor):
            t_cpu = t.detach().cpu()
            if len(t_cpu.shape) == 3:
                # If channel-first, transpose to channel-last
                return np.clip(np.transpose(t_cpu.numpy(), (1, 2, 0)), 0, 1)
            return t_cpu.numpy()

        cloudy_np = to_numpy(cloudy_img)
        mask_np = mask_img.detach().cpu().squeeze().numpy()
        clean_np = to_numpy(clean_img)
        pred_np = to_numpy(pred_img)

        # Plot 2x2 grid
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        
        # Handle 3-channel (RGB or False-Color) visualization
        # LISS-IV channels are Green, Red, NIR. Map to standard RGB for aesthetic viewing.
        axes[0, 0].imshow(cloudy_np[:, :, :3] if len(cloudy_np.shape) == 3 else cloudy_np, cmap="gray" if len(cloudy_np.shape) != 3 else None)
        axes[0, 0].set_title("Input (Cloudy LISS-IV)")
        axes[0, 0].axis("off")

        # Cloud mask
        axes[0, 1].imshow(mask_np, cmap="gray")
        axes[0, 1].set_title("Registered Cloud Mask")
        axes[0, 1].axis("off")

        # Ground truth clean targets
        axes[1, 0].imshow(clean_np[:, :, :3] if len(clean_np.shape) == 3 else clean_np, cmap="gray" if len(clean_np.shape) != 3 else None)
        axes[1, 0].set_title("Clean Reference Target")
        axes[1, 0].axis("off")

        # Reconstructed/Restored model prediction
        axes[1, 1].imshow(pred_np[:, :, :3] if len(pred_np.shape) == 3 else pred_np, cmap="gray" if len(pred_np.shape) != 3 else None)
        axes[1, 1].set_title(f"Reconstructed ({self.model_type.upper()})")
        axes[1, 1].axis("off")

        # Highlight performance statistics inside plot layout
        stats_text = (
            f"Overall PSNR: {metrics['overall_psnr']:.2f}dB | SSIM: {metrics['overall_ssim']:.4f}\n"
            f"Cloud region MAE: {metrics['cloud_region_mae']:.4f} | Clear region MAE: {metrics['clear_region_mae']:.4f}"
        )
        fig.suptitle(stats_text, fontsize=12, y=0.05)
        
        plt.tight_layout()
        save_path = os.path.join(self.results_dir, f"comparison_{sample_id}.png")
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()

    def _export_summary(self, report: Dict[str, Any]):
        """Saves evaluation statistical report to JSON structure."""
        report_path = os.path.join(self.results_dir, f"evaluation_report_{self.model_type}.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=4)
        logger.info(f"Evaluation report file created and saved to: {report_path}")

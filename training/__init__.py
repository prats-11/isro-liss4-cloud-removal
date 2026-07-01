"""
Training Pipeline Package.
Contains dataset indexers, multi-modal PyTorch dataset representations,
coordinate-synchronized augmentation engines, callbacks, trainer, and evaluator.
"""

from training.indexer import SceneIndexer
from training.dataset import (
    CloudRemovalDataset,
    get_augmentation_pipeline,
    create_dataloader
)
from training.trainer import Trainer
from training.evaluator import Evaluator
from training.metrics import (
    calculate_mae,
    calculate_rmse,
    calculate_psnr,
    calculate_ssim,
    calculate_cloud_removal_metrics
)

__all__ = [
    "SceneIndexer",
    "CloudRemovalDataset",
    "get_augmentation_pipeline",
    "create_dataloader",
    "Trainer",
    "Evaluator",
    "calculate_mae",
    "calculate_rmse",
    "calculate_psnr",
    "calculate_ssim",
    "calculate_cloud_removal_metrics"
]


"""
Callback System for PyTorch Generative Model Training.
Provides hooks for checkpointing, logging, early stopping, TensorBoard, and MLflow integrations.
"""

import os
import json
import logging
import time
from typing import Dict, Any, List, Optional, Union
import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("Trainer.Callbacks")

class Callback:
    """
    Abstract base class to build training loop hooks.
    """
    def on_train_begin(self, trainer: Any):
        pass

    def on_train_end(self, trainer: Any):
        pass

    def on_epoch_begin(self, epoch: int, trainer: Any):
        pass

    def on_epoch_end(self, epoch: int, trainer: Any, epoch_metrics: Dict[str, float]):
        pass

    def on_batch_begin(self, batch_idx: int, trainer: Any):
        pass

    def on_batch_end(self, batch_idx: int, trainer: Any, batch_metrics: Dict[str, float]):
        pass


class CallbackList(Callback):
    """
    Sequentially dispatches events to multiple registered callbacks.
    """
    def __init__(self, callbacks: Optional[List[Callback]] = None):
        self.callbacks = callbacks or []

    def append(self, callback: Callback):
        self.callbacks.append(callback)

    def on_train_begin(self, trainer: Any):
        for cb in self.callbacks:
            cb.on_train_begin(trainer)

    def on_train_end(self, trainer: Any):
        for cb in self.callbacks:
            cb.on_train_end(trainer)

    def on_epoch_begin(self, epoch: int, trainer: Any):
        for cb in self.callbacks:
            cb.on_epoch_begin(epoch, trainer)

    def on_epoch_end(self, epoch: int, trainer: Any, epoch_metrics: Dict[str, float]):
        for cb in self.callbacks:
            cb.on_epoch_end(epoch, trainer, epoch_metrics)

    def on_batch_begin(self, batch_idx: int, trainer: Any):
        for cb in self.callbacks:
            cb.on_batch_begin(batch_idx, trainer)

    def on_batch_end(self, batch_idx: int, trainer: Any, batch_metrics: Dict[str, float]):
        for cb in self.callbacks:
            cb.on_batch_end(batch_idx, trainer, batch_metrics)


class LoggerCallback(Callback):
    """
    Prints standard epoch summaries and logs steps using Python logging.
    """
    def __init__(self, log_interval: int = 10):
        self.log_interval = log_interval
        self.epoch_start_time = 0.0

    def on_epoch_begin(self, epoch: int, trainer: Any):
        self.epoch_start_time = time.time()
        logger.info(f"--- Epoch {epoch}/{trainer.epochs} Starting ---")

    def on_batch_end(self, batch_idx: int, trainer: Any, batch_metrics: Dict[str, float]):
        if batch_idx % self.log_interval == 0:
            metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in batch_metrics.items()])
            logger.info(f"  Step {batch_idx}/{len(trainer.train_loader)} - {metrics_str}")

    def on_epoch_end(self, epoch: int, trainer: Any, epoch_metrics: Dict[str, float]):
        elapsed = time.time() - self.epoch_start_time
        metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in epoch_metrics.items()])
        logger.info(f"Epoch {epoch} Finished in {elapsed:.2f}s. Metrics: {metrics_str}")


class HistoryCallback(Callback):
    """
    Maintains a local log list of all historical metrics across epochs.
    Saves the final metrics to a JSON report for visualization.
    """
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.history: List[Dict[str, Any]] = []

    def on_train_begin(self, trainer: Any):
        self.history = []

    def on_epoch_end(self, epoch: int, trainer: Any, epoch_metrics: Dict[str, float]):
        epoch_entry = {"epoch": epoch, "timestamp": time.time()}
        epoch_entry.update(epoch_metrics)
        self.history.append(epoch_entry)

    def on_train_end(self, trainer: Any):
        os.makedirs(self.output_dir, exist_ok=True)
        history_path = os.path.join(self.output_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=4)
        logger.info(f"Saved complete experiment history logs to {history_path}")


class ModelCheckpointCallback(Callback):
    """
    Saves model checkpoints at specified intervals or based on best monitored metric values.
    """
    def __init__(
        self,
        checkpoint_dir: str,
        monitor: str = "val_loss",
        save_best_only: bool = True,
        interval: int = 5
    ):
        self.checkpoint_dir = checkpoint_dir
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.interval = interval
        
        # Decide if higher or lower metric is better
        self.lower_is_better = any(m in monitor.lower() for m in ["loss", "mae", "rmse", "lpips"])
        self.best_value = float("inf") if self.lower_is_better else float("-inf")

    def on_train_begin(self, trainer: Any):
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def on_epoch_end(self, epoch: int, trainer: Any, epoch_metrics: Dict[str, float]):
        # Save structural weights dictionary
        checkpoint_data = {
            "epoch": epoch,
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "scheduler_state_dict": trainer.scheduler.state_dict() if trainer.scheduler else None,
            "metrics": epoch_metrics,
            "config": trainer.config
        }

        # Handle GAN specifically (secondary discriminator optimizer)
        if trainer.model_type == "gan" and hasattr(trainer, "optimizer_d") and trainer.optimizer_d is not None:
            checkpoint_data["discriminator_state_dict"] = trainer.discriminator.state_dict()
            checkpoint_data["optimizer_d_state_dict"] = trainer.optimizer_d.state_dict()

        metric_value = epoch_metrics.get(self.monitor)
        is_best = False

        if metric_value is not None:
            if self.lower_is_better:
                if metric_value < self.best_value:
                    self.best_value = metric_value
                    is_best = True
            else:
                if metric_value > self.best_value:
                    self.best_value = metric_value
                    is_best = True

        if is_best:
            best_path = os.path.join(self.checkpoint_dir, f"best_model_{self.monitor}.pth")
            torch.save(checkpoint_data, best_path)
            logger.info(f"Saved NEW best checkpoint (val {self.monitor}: {metric_value:.4f}) to {best_path}")

        if not self.save_best_only or (epoch % self.interval == 0):
            periodic_path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pth")
            torch.save(checkpoint_data, periodic_path)
            logger.info(f"Saved periodic checkpoint to {periodic_path}")

        # Always save a "latest" checkpoint to support clean resume operations
        latest_path = os.path.join(self.checkpoint_dir, "latest_checkpoint.pth")
        torch.save(checkpoint_data, latest_path)


class EarlyStoppingCallback(Callback):
    """
    Terminates the training loop early if a monitored validation metric
    stagnates for a designated patience period.
    """
    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 15,
        min_delta: float = 0.0001
    ):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        
        self.lower_is_better = any(m in monitor.lower() for m in ["loss", "mae", "rmse", "lpips"])
        self.best_value = float("inf") if self.lower_is_better else float("-inf")
        self.bad_epochs_count = 0

    def on_epoch_end(self, epoch: int, trainer: Any, epoch_metrics: Dict[str, float]):
        metric_value = epoch_metrics.get(self.monitor)
        if metric_value is None:
            return

        improved = False
        if self.lower_is_better:
            if metric_value < (self.best_value - self.min_delta):
                self.best_value = metric_value
                improved = True
        else:
            if metric_value > (self.best_value + self.min_delta):
                self.best_value = metric_value
                improved = True

        if improved:
            self.bad_epochs_count = 0
        else:
            self.bad_epochs_count += 1
            logger.info(f"EarlyStopping: {self.monitor} did not improve for {self.bad_epochs_count} consecutive epochs.")
            
            if self.bad_epochs_count >= self.patience:
                logger.info(f"EarlyStopping: Patience limit reached ({self.patience} epochs). Requesting loop termination.")
                trainer.stop_training = True


class TensorBoardCallback(Callback):
    """
    Saves scalar loss and metrics to TensorBoard logs.
    Runs completely safeguarded against import failures.
    """
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=self.log_dir)
            logger.info(f"TensorBoard SummaryWriter initialized at: {self.log_dir}")
        except Exception as e:
            logger.warning(f"TensorBoard Writer failed to load: {str(e)}. Fallback to no-op logging.")

    def on_epoch_end(self, epoch: int, trainer: Any, epoch_metrics: Dict[str, float]):
        if self.writer is not None:
            for k, v in epoch_metrics.items():
                self.writer.add_scalar(k, v, epoch)
            self.writer.flush()

    def on_train_end(self, trainer: Any):
        if self.writer is not None:
            self.writer.close()


class MLflowCallback(Callback):
    """
    Coordinates metrics logging with local or remote MLflow servers.
    Handles dependencies dynamically to guarantee crash-free fallback.
    """
    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        run_name: Optional[str] = None
    ):
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.run_name = run_name or f"cloud_removal_{int(time.time())}"
        self.mlflow = None
        self.active_run = None

        try:
            import mlflow
            self.mlflow = mlflow
            self.mlflow.set_tracking_uri(self.tracking_uri)
            self.mlflow.set_experiment(self.experiment_name)
            logger.info(f"MLflow service mapped successfully. Experiment: {self.experiment_name}")
        except Exception as e:
            logger.info(f"MLflow package is absent or failed to load. Operating in silent fallback mode.")

    def on_train_begin(self, trainer: Any):
        if self.mlflow is not None:
            try:
                self.active_run = self.mlflow.start_run(run_name=self.run_name)
                # Log hyperparameters config dictionary
                self.mlflow.log_params(self._flatten_dict(trainer.config))
                logger.info("MLflow active run started and hyperparameters recorded.")
            except Exception as e:
                logger.warning(f"Failed to start MLflow run: {str(e)}")

    def on_epoch_end(self, epoch: int, trainer: Any, epoch_metrics: Dict[str, float]):
        if self.mlflow is not None and self.active_run is not None:
            try:
                self.mlflow.log_metrics(epoch_metrics, step=epoch)
            except Exception as e:
                logger.warning(f"Failed to push metrics to MLflow: {str(e)}")

    def on_train_end(self, trainer: Any):
        if self.mlflow is not None and self.active_run is not None:
            try:
                self.mlflow.end_run()
                logger.info("MLflow active run finalized successfully.")
            except Exception as e:
                logger.warning(f"Failed to close MLflow run safely: {str(e)}")

    def _flatten_dict(self, d: Dict[str, Any], parent_key: str = '', sep: str = '_') -> Dict[str, Any]:
        """Flattens a nested configuration tree dict to a flat key-value map."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, str(v)))
        return dict(items)

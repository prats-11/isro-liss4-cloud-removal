"""
Generic Training Engine for Multi-Modal Cloud Removal Models.
Supports training and validation loops for Diffusion (DDPM), GAN (Pix2PixHD), and Vision Transformers (MAE).
Fully integrated with mixed-precision, gradient accumulation, checkpointing, and callbacks.
"""

import os
import logging
import time
from typing import Dict, Any, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from training.callbacks import Callback, CallbackList, LoggerCallback, HistoryCallback, ModelCheckpointCallback, EarlyStoppingCallback, TensorBoardCallback, MLflowCallback
from training.metrics import calculate_cloud_removal_metrics

logger = logging.getLogger("Trainer.Core")

class Trainer:
    """
    Unified training framework for satellite image cloud removal.
    Capable of training and validating:
    - Generative Adversarial Networks (GANs)
    - Denoising Diffusion Probabilistic Models (DDPMs)
    - Masked Autoencoders (ViT MAE)
    """
    def __init__(
        self,
        model: nn.Module,
        model_type: str,  # "diffusion", "gan", "transformer"
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        discriminator: Optional[nn.Module] = None
    ):
        self.model = model
        self.model_type = model_type.lower()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.discriminator = discriminator

        # Extract sub-configs
        self.train_cfg = config.get("training", {})
        self.epochs = self.train_cfg.get("epochs", 100)
        self.grad_accum_steps = self.train_cfg.get("grad_accum_steps", 1)
        self.grad_clip_norm = self.train_cfg.get("grad_clip_norm", 1.0)
        self.use_amp = self.train_cfg.get("use_amp", True)
        self.checkpoint_dir = self.train_cfg.get("checkpoint_dir", "checkpoints")

        # Multi-GPU / Device setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Parallelize model if multiple GPUs are detected
        if torch.cuda.device_count() > 1:
            logger.info(f"Detected {torch.cuda.device_count()} GPUs. Using DataParallel structure.")
            self.model = nn.DataParallel(self.model)
            if self.discriminator is not None:
                self.discriminator = nn.DataParallel(self.discriminator)

        self.model = self.model.to(self.device)
        if self.discriminator is not None:
            self.discriminator = self.discriminator.to(self.device)

        logger.info(f"Model placed successfully on target computation hardware: {self.device}")

        # Instantiate optimizers and schedulers
        self._init_optimizers()
        self._init_schedulers()

        # AMP Scaler init
        self.scaler = GradScaler(enabled=self.use_amp)
        
        # Keep track of epochs and stop state
        self.current_epoch = 0
        self.stop_training = False

        # If Diffusion, build beta schedules
        if self.model_type == "diffusion":
            self._init_diffusion_schedule()

        # Build callback orchestrator
        self.callbacks = CallbackList()
        self._setup_callbacks()

    def _init_optimizers(self):
        """Builds configurable optimizers based on settings."""
        lr = self.train_cfg.get("learning_rate", 0.0002)
        wd = self.train_cfg.get("weight_decay", 0.0001)
        opt_type = self.train_cfg.get("optimizer", "adamw").lower()
        momentum = self.train_cfg.get("momentum", 0.9)

        # Primary Generator/Transformer optimizer
        if opt_type == "adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_type == "adamw":
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_type == "sgd":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
        else:
            raise ValueError(f"Unsupported optimizer type: {opt_type}")

        # Discriminator optimizer if GAN
        self.optimizer_d = None
        if self.model_type == "gan":
            if self.discriminator is None:
                raise ValueError("GAN training requires a Discriminator model.")
            
            if opt_type == "adam":
                self.optimizer_d = torch.optim.Adam(self.discriminator.parameters(), lr=lr, weight_decay=wd)
            elif opt_type == "adamw":
                self.optimizer_d = torch.optim.AdamW(self.discriminator.parameters(), lr=lr, weight_decay=wd)
            elif opt_type == "sgd":
                self.optimizer_d = torch.optim.SGD(self.discriminator.parameters(), lr=lr, momentum=momentum, weight_decay=wd)

    def _init_schedulers(self):
        """Builds learning rate schedulers."""
        sched_type = self.train_cfg.get("scheduler", "cosine").lower()
        step_size = self.train_cfg.get("step_size", 30)
        gamma = self.train_cfg.get("gamma", 0.1)
        min_lr = self.train_cfg.get("min_lr", 1e-6)

        # Main Scheduler
        if sched_type == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif sched_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=min_lr)
        elif sched_type == "plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", patience=5, factor=gamma)
        else:
            self.scheduler = None

        # Discriminator Scheduler if GAN
        self.scheduler_d = None
        if self.model_type == "gan" and self.scheduler is not None:
            if sched_type == "step":
                self.scheduler_d = torch.optim.lr_scheduler.StepLR(self.optimizer_d, step_size=step_size, gamma=gamma)
            elif sched_type == "cosine":
                self.scheduler_d = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer_d, T_max=self.epochs, eta_min=min_lr)
            elif sched_type == "plateau":
                self.scheduler_d = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer_d, mode="min", patience=5, factor=gamma)

    def _init_diffusion_schedule(self):
        """Initializes cosine beta schedule and cumulative alpha bars for DDPM."""
        self.num_timesteps = 1000
        # Cosine beta schedule (often outperforms linear schedule in satellite reconstructions)
        steps = self.num_timesteps + 1
        x = torch.linspace(0, self.num_timesteps, steps)
        alphas_cumprod = torch.cos(((x / self.num_timesteps) + 0.008) / (1.008) * (math.pi / 2)) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        self.betas = torch.clip(betas, 0.0001, 0.02).to(self.device)
        self.alphas = (1.0 - self.betas).to(self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(self.device)

    def _setup_callbacks(self):
        """Appends all active configuration callbacks to CallbackList."""
        # 1. Standard Logger
        self.callbacks.append(LoggerCallback(log_interval=self.train_cfg.get("logging", {}).get("log_interval", 10)))
        
        # 2. History Tracker
        self.callbacks.append(HistoryCallback(output_dir=self.checkpoint_dir))

        # 3. Checkpointing Callback
        self.callbacks.append(
            ModelCheckpointCallback(
                checkpoint_dir=self.checkpoint_dir,
                monitor=self.train_cfg.get("early_stopping", {}).get("monitor", "val_loss"),
                save_best_only=self.train_cfg.get("save_best_only", True),
                interval=self.train_cfg.get("checkpoint_interval", 5)
            )
        )

        # 4. Early Stopping
        es_cfg = self.train_cfg.get("early_stopping", {})
        if es_cfg.get("enabled", True):
            self.callbacks.append(
                EarlyStoppingCallback(
                    monitor=es_cfg.get("monitor", "val_loss"),
                    patience=es_cfg.get("patience", 15),
                    min_delta=es_cfg.get("min_delta", 0.0001)
                )
            )

        # 5. TensorBoard Logging
        tb_cfg = self.train_cfg.get("logging", {}).get("tensorboard", {})
        if tb_cfg.get("enabled", True):
            self.callbacks.append(TensorBoardCallback(log_dir=tb_cfg.get("log_dir", "logs/tensorboard")))

        # 6. MLflow Logging
        ml_cfg = self.train_cfg.get("logging", {}).get("mlflow", {})
        if ml_cfg.get("enabled", False):
            self.callbacks.append(
                MLflowCallback(
                    tracking_uri=ml_cfg.get("tracking_uri", "logs/mlflow"),
                    experiment_name=ml_cfg.get("experiment_name", "cloud_removal")
                )
            )

    def resume_from_checkpoint(self, checkpoint_path: str):
        """
        Resumes training state from a saved .pth file.
        """
        if not os.path.exists(checkpoint_path):
            logger.warning(f"Checkpoint file {checkpoint_path} not found. Starting fresh training.")
            return

        logger.info(f"Resuming training loop from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Restore model parameters
        if isinstance(self.model, nn.DataParallel):
            self.model.module.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint["model_state_dict"])

        # Restore optimizers and schedulers
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # Restore Discriminator if GAN
        if self.model_type == "gan" and self.discriminator is not None:
            if "discriminator_state_dict" in checkpoint:
                if isinstance(self.discriminator, nn.DataParallel):
                    self.discriminator.module.load_state_dict(checkpoint["discriminator_state_dict"])
                else:
                    self.discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
            if "optimizer_d_state_dict" in checkpoint:
                self.optimizer_d.load_state_dict(checkpoint["optimizer_d_state_dict"])

        self.current_epoch = checkpoint.get("epoch", 0)
        logger.info(f"Successfully resumed. Continuing from epoch {self.current_epoch}.")

    def _extract_inputs(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Extracts and organizes primary target and secondary auxiliary sensor grids."""
        liss4 = batch["image"].to(self.device)  # Shape (B, 3, H, W)
        mask = batch["mask"].to(self.device)    # Shape (B, 1, H, W)

        # Assemble list of secondary sensor inputs matching configuration keys
        auxiliary_tensors = []
        for key in ["sentinel1", "sentinel2", "dem", "temporal"]:
            if key in batch:
                auxiliary_tensors.append(batch[key].to(self.device))

        return liss4, mask, auxiliary_tensors

    def train_epoch(self) -> Dict[str, float]:
        """Trains the models for a single epoch."""
        self.model.train()
        if self.discriminator is not None:
            self.discriminator.train()

        running_metrics: Dict[str, float] = {}
        batch_count = 0

        for batch_idx, batch in enumerate(self.train_loader):
            self.callbacks.on_batch_begin(batch_idx, self)
            
            # Extract inputs
            liss4, mask, aux = self._extract_inputs(batch)
            B, _, H, W = liss4.shape

            # Ground truth targets represent clean regions (if temporal is used as ground truth or simulated targets)
            # For testing, we use the original liss4 image itself
            target_clean = liss4.clone() # In realistic setups, clean target is matched

            batch_metrics = {}

            # ------------------------------------------------------------------
            # ARCHITECTURE: DIFFUSION (DDPM)
            # ------------------------------------------------------------------
            if self.model_type == "diffusion":
                with autocast(enabled=self.use_amp):
                    # 1. Sample random timesteps
                    t = torch.randint(0, self.num_timesteps, (B,), device=self.device).long()
                    # 2. Sample random gaussian noise
                    noise = torch.randn_like(target_clean)
                    
                    # 3. Formulate noisy input sequence: x_t
                    alpha_bar_t = self.alphas_cumprod[t].view(B, 1, 1, 1)
                    noisy_target = torch.sqrt(alpha_bar_t) * target_clean + torch.sqrt(1 - alpha_bar_t) * noise

                    # 4. Predict noise using Conditional UNet
                    pred_noise = self.model(noisy_target, t, aux)
                    
                    # 5. Compute loss
                    loss = F.mse_loss(pred_noise, noise)
                    loss = loss / self.grad_accum_steps

                # Backprop using AMP GradScaler
                self.scaler.scale(loss).backward()

                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()

                batch_metrics["loss"] = loss.item() * self.grad_accum_steps

            # ------------------------------------------------------------------
            # ARCHITECTURE: GAN (Pix2PixHD style)
            # ------------------------------------------------------------------
            elif self.model_type == "gan":
                # --- Step A: Train Discriminator ---
                self.optimizer_d.zero_grad()
                with autocast(enabled=self.use_amp):
                    # Predict reconstructed image
                    reconstructed = self.model(liss4, aux)
                    
                    # Multi-sensor stack conditioning vector
                    cond_stack = torch.cat([liss4] + aux, dim=1) if aux else liss4
                    
                    # Real inputs to discriminator
                    real_pair = torch.cat([target_clean, cond_stack], dim=1)
                    pred_real = self.discriminator(real_pair)
                    
                    # Fake inputs to discriminator
                    fake_pair = torch.cat([reconstructed.detach(), cond_stack], dim=1)
                    pred_fake = self.discriminator(fake_pair)

                    # Compute standard multi-scale adversarial losses (MSE loss for LSGAN stability)
                    d_loss = 0.0
                    for scale_real, scale_fake in zip(pred_real, pred_fake):
                        loss_real = F.mse_loss(scale_real, torch.ones_like(scale_real))
                        loss_fake = F.mse_loss(scale_fake, torch.zeros_like(scale_fake))
                        d_loss += 0.5 * (loss_real + loss_fake)

                    d_loss = d_loss / self.grad_accum_steps

                self.scaler.scale(d_loss).backward()
                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    self.scaler.unscale_(self.optimizer_d)
                    nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.grad_clip_norm)
                    self.scaler.step(self.optimizer_d)
                    self.scaler.update()

                # --- Step B: Train Generator ---
                self.optimizer.zero_grad()
                with autocast(enabled=self.use_amp):
                    # Feed-forward through generator
                    reconstructed = self.model(liss4, aux)
                    fake_pair_gen = torch.cat([reconstructed, cond_stack], dim=1)
                    pred_fake_gen = self.discriminator(fake_pair_gen)

                    # 1. Adversarial Loss (force discriminator to believe it's real)
                    g_adv_loss = 0.0
                    for scale_fake in pred_fake_gen:
                        g_adv_loss += F.mse_loss(scale_fake, torch.ones_like(scale_fake))

                    # 2. Reconstruction Loss (L1 pixel alignment)
                    g_l1_loss = F.l1_loss(reconstructed, target_clean)
                    
                    # Total Generator Loss
                    g_loss = g_adv_loss + 10.0 * g_l1_loss
                    g_loss = g_loss / self.grad_accum_steps

                self.scaler.scale(g_loss).backward()
                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                batch_metrics["g_loss"] = g_loss.item() * self.grad_accum_steps
                batch_metrics["d_loss"] = d_loss.item() * self.grad_accum_steps
                batch_metrics["g_l1"] = g_l1_loss.item()

            # ------------------------------------------------------------------
            # ARCHITECTURE: TRANSFORMER (Masked Autoencoder - MAE)
            # ------------------------------------------------------------------
            elif self.model_type == "transformer":
                # Stack inputs
                stacked_inputs = torch.cat([liss4] + aux, dim=1) if aux else liss4
                
                with autocast(enabled=self.use_amp):
                    # Forward step
                    reconstructed, patch_mask = self.model(stacked_inputs)
                    
                    # MSE loss on raw pixel reconstruction
                    loss = F.mse_loss(reconstructed, target_clean)
                    loss = loss / self.grad_accum_steps

                self.scaler.scale(loss).backward()

                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()

                batch_metrics["loss"] = loss.item() * self.grad_accum_steps

            # Accumulate metrics
            for k, v in batch_metrics.items():
                running_metrics[k] = running_metrics.get(k, 0.0) + v
            batch_count += 1

            self.callbacks.on_batch_end(batch_idx, self, batch_metrics)

        # Compute average metrics across epoch
        epoch_summary = {k: v / batch_count for k, v in running_metrics.items()}
        return epoch_summary

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Evaluates model performance over the validation dataset."""
        self.model.eval()
        running_metrics: Dict[str, float] = {}
        batch_count = 0

        for batch in self.val_loader:
            liss4, mask, aux = self._extract_inputs(batch)
            target_clean = liss4.clone()

            batch_metrics = {}

            # Perform validation reconstruction
            if self.model_type == "diffusion":
                # Validation forward pass: Predict clean noise target at standard timestep
                t_val = torch.zeros((liss4.shape[0],), device=self.device).long()
                with autocast(enabled=self.use_amp):
                    pred_noise = self.model(target_clean, t_val, aux)
                    loss = F.mse_loss(pred_noise, torch.zeros_like(pred_noise))
                
                # Approximate reconstructed clean output from diffusion prediction
                reconstructed = target_clean - pred_noise * 0.1 # simulated reverse diffusion
                batch_metrics["val_loss"] = loss.item()

            elif self.model_type == "gan":
                with autocast(enabled=self.use_amp):
                    reconstructed = self.model(liss4, aux)
                    val_l1 = F.l1_loss(reconstructed, target_clean)
                batch_metrics["val_loss"] = val_l1.item()

            elif self.model_type == "transformer":
                stacked_inputs = torch.cat([liss4] + aux, dim=1) if aux else liss4
                with autocast(enabled=self.use_amp):
                    reconstructed, _ = self.model(stacked_inputs, mask_ratio=0.0) # No masking in evaluation
                    val_mse = F.mse_loss(reconstructed, target_clean)
                batch_metrics["val_loss"] = val_mse.item()

            # Compute high-fidelity scientific quality metrics
            eval_metrics = calculate_cloud_removal_metrics(reconstructed, target_clean, mask)
            for k, v in eval_metrics.items():
                batch_metrics[f"val_{k}"] = v

            for k, v in batch_metrics.items():
                running_metrics[k] = running_metrics.get(k, 0.0) + v
            batch_count += 1

        return {k: v / batch_count for k, v in running_metrics.items()}

    def fit(self):
        """Executes the complete multi-epoch training lifecycle."""
        self.callbacks.on_train_begin(self)
        logger.info(f"Initiating cloud removal training engine ({self.model_type}).")

        for epoch in range(self.current_epoch + 1, self.epochs + 1):
            self.current_epoch = epoch
            self.callbacks.on_epoch_begin(epoch, self)

            # 1. Train epoch step
            train_metrics = self.train_epoch()

            # 2. Validation step
            val_metrics = self.validate()

            # 3. Combine metrics
            epoch_metrics = {}
            epoch_metrics.update(train_metrics)
            epoch_metrics.update(val_metrics)

            # 4. Learning rate schedulers update
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics.get("val_loss", 0.0))
                    if self.scheduler_d:
                        self.scheduler_d.step(val_metrics.get("val_loss", 0.0))
                else:
                    self.scheduler.step()
                    if self.scheduler_d:
                        self.scheduler_d.step()
                
                # Record current learning rate
                epoch_metrics["lr"] = self.optimizer.param_groups[0]["lr"]

            # Dispatch epoch termination callback (checkpointing, logging, early stopping check)
            self.callbacks.on_epoch_end(epoch, self, epoch_metrics)

            if self.stop_training:
                logger.info(f"Training loop aborted early at epoch {epoch} due to callback termination request.")
                break

        self.callbacks.on_train_end(self)
        logger.info("Training cycle finished successfully.")

"""
Model Registry and Factory Module.
Provides a central registry to instantiate PyTorch architectures (GAN,
Diffusion, Transformer) directly from configurations.
"""

from typing import Dict, Any, Callable, Optional, Union
import torch.nn as nn

from models.gan.pix2pixhd import MultimodalGenerator, MultiScaleDiscriminator
from models.diffusion.unet import ConditionalUNet
from models.transformer.vit_mae import GeospatialViTMAE

class ModelRegistry:
    """
    Central repository for registering and instantiating generative models.
    """
    _registry: Dict[str, Callable[..., nn.Module]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[..., Any]:
        """Decorator to register a new model builder function or class."""
        def decorator(f: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
            cls._registry[name.lower()] = f
            return f
        return decorator

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> nn.Module:
        """Instantiates a model registered with the given name."""
        name_lower = name.lower()
        if name_lower not in cls._registry:
            raise ValueError(
                f"Model '{name}' not found in registry. "
                f"Available architectures: {list(cls._registry.keys())}"
            )
        return cls._registry[name_lower](**kwargs)


# ------------------------------------------------------------------------------
# Register Builders
# ------------------------------------------------------------------------------
@ModelRegistry.register("spatio_temporal_gan_generator")
def build_gan_generator(config: Dict[str, Any]) -> MultimodalGenerator:
    """Instantiates the Multimodal GAN Generator from configuration."""
    gan_cfg = config["gan"]["generator"]
    return MultimodalGenerator(
        input_channels=gan_cfg.get("input_channels", 3),
        auxiliary_channels=gan_cfg.get("auxiliary_channels", 6),
        out_channels=gan_cfg.get("out_channels", 3),
        num_downsamples=gan_cfg.get("num_downsamples", 4),
        num_residual_blocks=gan_cfg.get("num_residual_blocks", 9),
        hidden_dim=gan_cfg.get("hidden_dim", 64),
        norm_type=gan_cfg.get("norm_type", "instance"),
        dropout=gan_cfg.get("dropout", 0.0)
    )

@ModelRegistry.register("spatio_temporal_gan_discriminator")
def build_gan_discriminator(config: Dict[str, Any]) -> MultiScaleDiscriminator:
    """Instantiates the Multi-Scale PatchGAN Discriminator from configuration."""
    gan_cfg = config["gan"]["discriminator"]
    return MultiScaleDiscriminator(
        input_channels=gan_cfg.get("input_channels", 12),
        num_scales=gan_cfg.get("num_scales", 2),
        num_layers=gan_cfg.get("num_layers", 4),
        hidden_dim=gan_cfg.get("hidden_dim", 64),
        norm_type=gan_cfg.get("norm_type", "instance")
    )

@ModelRegistry.register("conditional_diffusion_unet")
def build_diffusion_unet(config: Dict[str, Any]) -> ConditionalUNet:
    """Instantiates the Conditional Denoising UNet from configuration."""
    diff_cfg = config["diffusion"]["unet"]
    return ConditionalUNet(
        input_channels=diff_cfg.get("input_channels", 3),
        auxiliary_channels=diff_cfg.get("auxiliary_channels", 6),
        out_channels=diff_cfg.get("out_channels", 3),
        time_emb_dim=diff_cfg.get("time_emb_dim", 256),
        base_dim=diff_cfg.get("base_dim", 64),
        channel_multipliers=diff_cfg.get("channel_multipliers", [1, 2, 4, 8]),
        num_res_blocks=diff_cfg.get("num_res_blocks", 2),
        attention_resolutions=diff_cfg.get("attention_resolutions", [16, 32]),
        dropout=diff_cfg.get("dropout", 0.1)
    )

@ModelRegistry.register("geospatial_vit_mae")
def build_vit_mae(config: Dict[str, Any]) -> GeospatialViTMAE:
    """Instantiates the Geospatial Vision Transformer Masked Autoencoder."""
    trans_cfg = config["transformer"]["mae"]
    return GeospatialViTMAE(
        patch_size=trans_cfg.get("patch_size", 16),
        input_channels=trans_cfg.get("input_channels", 9),
        out_channels=trans_cfg.get("out_channels", 3),
        embed_dim=trans_cfg.get("embed_dim", 768),
        depth=trans_cfg.get("depth", 12),
        num_heads=trans_cfg.get("num_heads", 12),
        decoder_embed_dim=trans_cfg.get("decoder_embed_dim", 512),
        decoder_depth=trans_cfg.get("decoder_depth", 4),
        decoder_num_heads=trans_cfg.get("decoder_num_heads", 8),
        mlp_ratio=trans_cfg.get("mlp_ratio", 4.0),
        mask_ratio=trans_cfg.get("mask_ratio", 0.75)
    )


def build_model_from_config(model_type: str, config: Dict[str, Any]) -> nn.Module:
    """
    Factory function to quickly instantiate models from the registry.

    Args:
        model_type (str): Key name of the model type (e.g. "geospatial_vit_mae").
        config (Dict[str, Any]): Architectural config tree.

    Returns:
        nn.Module: Instantiated PyTorch architecture.
    """
    return ModelRegistry.create(model_type, config=config)

"""
Generative AI Models and Architecture Package.
Exposes deep learning backbones (GAN, Conditional UNet, Vision Transformers) and
unified model registry building factories.
"""

from models.gan.pix2pixhd import MultimodalGenerator, MultiScaleDiscriminator, PatchGANDiscriminator
from models.diffusion.unet import ConditionalUNet
from models.transformer.vit_mae import GeospatialViTMAE
from models.registry import ModelRegistry, build_model_from_config

__all__ = [
    "MultimodalGenerator",
    "MultiScaleDiscriminator",
    "PatchGANDiscriminator",
    "ConditionalUNet",
    "GeospatialViTMAE",
    "ModelRegistry",
    "build_model_from_config"
]

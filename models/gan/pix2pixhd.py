"""
Generative Adversarial Network (GAN) Architectures for LISS-IV Reconstruction.
Implements a multi-modal Generator with residual bottleneck blocks and a
multi-scale PatchGAN Discriminator following modern Pix2PixHD designs.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import torch
import torch.nn as nn
from models.blocks import StandardResBlock2D, get_norm_layer

class MultimodalGenerator(nn.Module):
    """
    Encoder-Decoder Generator with residual bottlenecks.
    Capable of taking primary cloudy LISS-IV images along with stacked multi-sensor
    auxiliary layers (Sentinel-1, DEM, temporal references) to predict a cloud-free LISS-IV.
    """
    def __init__(
        self,
        input_channels: int = 3,
        auxiliary_channels: int = 6,
        out_channels: int = 3,
        num_downsamples: int = 4,
        num_residual_blocks: int = 9,
        hidden_dim: int = 64,
        norm_type: str = "instance",
        dropout: float = 0.0
    ):
        super().__init__()
        self.total_input_channels = input_channels + auxiliary_channels
        
        # 1. Initial Convolution (7x7 reflection padded)
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(self.total_input_channels, hidden_dim, kernel_size=7, padding=0, bias=False),
            get_norm_layer(norm_type, hidden_dim),
            nn.ReLU(inplace=True)
        ]

        # 2. Downsampling path
        curr_dim = hidden_dim
        for i in range(num_downsamples):
            next_dim = curr_dim * 2
            model += [
                nn.Conv2d(curr_dim, next_dim, kernel_size=3, stride=2, padding=1, bias=False),
                get_norm_layer(norm_type, next_dim),
                nn.ReLU(inplace=True)
            ]
            curr_dim = next_dim

        # 3. Residual bottleneck path
        for i in range(num_residual_blocks):
            model += [
                StandardResBlock2D(curr_dim, norm_type=norm_type, dropout=dropout)
            ]

        # 4. Upsampling path (using ConvTranspose2D or Interpolate+Conv)
        for i in range(num_downsamples):
            next_dim = curr_dim // 2
            model += [
                nn.ConvTranspose2d(
                    curr_dim, 
                    next_dim, 
                    kernel_size=3, 
                    stride=2, 
                    padding=1, 
                    output_padding=1, 
                    bias=False
                ),
                get_norm_layer(norm_type, next_dim),
                nn.ReLU(inplace=True)
            ]
            curr_dim = next_dim

        # 5. Output Convolution (7x7 reflection padded)
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(curr_dim, out_channels, kernel_size=7, padding=0),
            nn.Tanh()  # Output in range [-1, 1] or scaled range
        ]

        self.model = nn.Sequential(*model)

    def forward(
        self, 
        liss4: torch.Tensor, 
        auxiliary_tensors: Optional[List[torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        Args:
            liss4 (torch.Tensor): Primary cloudy LISS-IV scene, shape (B, 3, H, W).
            auxiliary_tensors (Optional[List[torch.Tensor]]): Auxiliary sensors (S1, DEM, temporal)
                                                              matching H, W.

        Returns:
            torch.Tensor: Reconstructed cloud-free scene, shape (B, 3, H, W).
        """
        inputs = [liss4]
        if auxiliary_tensors is not None:
            for t in auxiliary_tensors:
                if t is not None and len(t.shape) == 4:
                    inputs.append(t)

        # Concatenate along channel dimension
        x = torch.cat(inputs, dim=1)
        # Pass through model and scale Tanh [-1, 1] output safely to [0, 1] normalized bounds
        out = self.model(x)
        return (out + 1.0) / 2.0


class PatchGANDiscriminator(nn.Module):
    """
    Patch-level structural discriminator.
    Analyzes local patches (e.g., 70x70) to enforce high-frequency texture consistency.
    """
    def __init__(
        self,
        input_channels: int,
        num_layers: int = 3,
        hidden_dim: int = 64,
        norm_type: str = "instance"
    ):
        super().__init__()
        
        # Build layer-by-layer sequence
        model = [
            nn.Conv2d(input_channels, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]

        curr_dim = hidden_dim
        for n in range(1, num_layers):
            next_dim = min(curr_dim * 2, 512)
            model += [
                nn.Conv2d(curr_dim, next_dim, kernel_size=4, stride=2, padding=1, bias=False),
                get_norm_layer(norm_type, next_dim),
                nn.LeakyReLU(0.2, inplace=True)
            ]
            curr_dim = next_dim

        # Final score projection layer
        next_dim = min(curr_dim * 2, 512)
        model += [
            nn.Conv2d(curr_dim, next_dim, kernel_size=4, stride=1, padding=1, bias=False),
            get_norm_layer(norm_type, next_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(next_dim, 1, kernel_size=4, stride=1, padding=1)
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns patch-wise fake/real scores.
        """
        return self.model(x)


class MultiScaleDiscriminator(nn.Module):
    """
    Multi-scale discriminator architecture for high-resolution satellite imagery.
    Runs multiple PatchGAN discriminators at original and downsampled resolutions,
    forcing macro-structure and fine-detail alignment.
    """
    def __init__(
        self,
        input_channels: int,
        num_scales: int = 2,
        num_layers: int = 4,
        hidden_dim: int = 64,
        norm_type: str = "instance"
    ):
        super().__init__()
        self.num_scales = num_scales
        self.discriminators = nn.ModuleList()

        for _ in range(num_scales):
            self.discriminators.append(
                PatchGANDiscriminator(
                    input_channels=input_channels,
                    num_layers=num_layers,
                    hidden_dim=hidden_dim,
                    norm_type=norm_type
                )
            )

        self.downsample = nn.AvgPool2d(3, stride=2, padding=[1, 1], count_include_pad=False)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Evaluates the input and outputs a list of structural scores at each scale level.
        """
        outputs = []
        curr_input = x
        for i in range(self.num_scales):
            outputs.append(self.discriminators[i](curr_input))
            if i < self.num_scales - 1:
                curr_input = self.downsample(curr_input)
        return outputs

"""
Denoising Diffusion Probabilistic Model (DDPM) UNet Backbone.
Implements a Spatio-Temporal Conditional UNet with sinusoidal time-step projections,
residual convolutional paths, and multi-scale attention modules.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import (
    SinusoidalTimeEmbedding,
    TimeConditionalResBlock2D,
    MultiHeadSelfAttention2D
)

class ConditionalUNet(nn.Module):
    """
    Spatio-Temporal Denoising UNet for DDPM.
    Integrates spatial feature maps, auxiliary multi-modal grids, and time-step embeddings.
    """
    def __init__(
        self,
        input_channels: int = 3,
        auxiliary_channels: int = 6,
        out_channels: int = 3,
        time_emb_dim: int = 256,
        base_dim: int = 64,
        channel_multipliers: List[int] = [1, 2, 4, 8],
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = [16, 32],
        dropout: float = 0.1
    ):
        super().__init__()
        self.input_channels = input_channels
        self.auxiliary_channels = auxiliary_channels
        self.total_input_channels = input_channels + auxiliary_channels
        
        # 1. Time-step Sinusoidal Embedding Module
        self.time_embed_seq = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim)
        )

        # 2. Initial input conv
        self.init_conv = nn.Conv2d(self.total_input_channels, base_dim, kernel_size=3, padding=1)

        # 3. Downsampling path blocks
        self.downs = nn.ModuleList()
        curr_dim = base_dim
        
        # Keep track of downsampling dimensions for skip connections
        self.down_channel_history = [curr_dim]

        for i, multiplier in enumerate(channel_multipliers):
            out_dim = base_dim * multiplier
            
            # Add Residual Blocks for this stage
            for _ in range(num_res_blocks):
                self.downs.append(
                    nn.ModuleDict({
                        "block": TimeConditionalResBlock2D(
                            in_channels=curr_dim,
                            out_channels=out_dim,
                            time_emb_dim=time_emb_dim,
                            norm_type="group",
                            dropout=dropout
                        ),
                        "attn": MultiHeadSelfAttention2D(out_dim) if out_dim in attention_resolutions else nn.Identity()
                    })
                )
                curr_dim = out_dim
                self.down_channel_history.append(curr_dim)

            # Add downsampling layer if not on the last block level
            if i < len(channel_multipliers) - 1:
                self.downs.append(
                    nn.ModuleDict({
                        "downsample": nn.Conv2d(curr_dim, curr_dim, kernel_size=3, stride=2, padding=1)
                    })
                )
                self.down_channel_history.append(curr_dim)

        # 4. Bottleneck representation block
        self.mid_block1 = TimeConditionalResBlock2D(
            in_channels=curr_dim,
            out_channels=curr_dim,
            time_emb_dim=time_emb_dim,
            norm_type="group",
            dropout=dropout
        )
        self.mid_attn = MultiHeadSelfAttention2D(curr_dim)
        self.mid_block2 = TimeConditionalResBlock2D(
            in_channels=curr_dim,
            out_channels=curr_dim,
            time_emb_dim=time_emb_dim,
            norm_type="group",
            dropout=dropout
        )

        # 5. Upsampling path blocks
        self.ups = nn.ModuleList()
        for i, multiplier in enumerate(reversed(channel_multipliers)):
            out_dim = base_dim * multiplier
            
            # Each up block receives concatenated skips from the matching down blocks
            for _ in range(num_res_blocks + 1):
                skip_dim = self.down_channel_history.pop()
                self.ups.append(
                    nn.ModuleDict({
                        "block": TimeConditionalResBlock2D(
                            in_channels=curr_dim + skip_dim,
                            out_channels=out_dim,
                            time_emb_dim=time_emb_dim,
                            norm_type="group",
                            dropout=dropout
                        ),
                        "attn": MultiHeadSelfAttention2D(out_dim) if out_dim in attention_resolutions else nn.Identity()
                    })
                )
                curr_dim = out_dim

            # Add upsampling layer if not on the last block level
            if i < len(channel_multipliers) - 1:
                self.ups.append(
                    nn.ModuleDict({
                        "upsample": nn.ConvTranspose2d(curr_dim, curr_dim, kernel_size=4, stride=2, padding=1)
                    })
                )

        # 6. Output final block
        self.out_block = nn.Sequential(
            nn.GroupNorm(8, curr_dim),
            nn.SiLU(),
            nn.Conv2d(curr_dim, out_channels, kernel_size=3, padding=1)
        )

    def forward(
        self,
        noisy_liss4: torch.Tensor,
        timesteps: torch.Tensor,
        auxiliary_tensors: Optional[List[torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        Denoising execution step.

        Args:
            noisy_liss4 (torch.Tensor): Noisy target image, shape (B, 3, H, W).
            timesteps (torch.Tensor): Continuous timesteps, shape (B,).
            auxiliary_tensors (Optional[List[torch.Tensor]]): Multi-sensor auxiliary guides.

        Returns:
            torch.Tensor: Denoised image prediction of shape (B, 3, H, W).
        """
        # Embed timesteps
        time_emb = self.time_embed_seq(timesteps) # (B, time_emb_dim)

        # Stack primary input with auxiliary context maps
        inputs = [noisy_liss4]
        if auxiliary_tensors is not None:
            for t in auxiliary_tensors:
                if t is not None and len(t.shape) == 4:
                    inputs.append(t)
        
        x = torch.cat(inputs, dim=1) # (B, total_input_channels, H, W)
        
        # Initial projection
        h = self.init_conv(x)
        
        # Downsampling loops
        skips = [h]
        for step in self.downs:
            if "downsample" in step:
                h = step["downsample"](h)
                skips.append(h)
            else:
                h = step["block"](h, time_emb)
                h = step["attn"](h)
                skips.append(h)

        # Mid bottleneck block
        h = self.mid_block1(h, time_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, time_emb)

        # Upsampling loops
        for step in self.ups:
            if "upsample" in step:
                h = step["upsample"](h)
            else:
                skip_conn = skips.pop()
                # If sizes do not match perfectly due to odd dimensions, crop/pad
                if h.shape[2:] != skip_conn.shape[2:]:
                    h = F.interpolate(h, size=skip_conn.shape[2:], mode="nearest")
                
                h = torch.cat([h, skip_conn], dim=1)
                h = step["block"](h, time_emb)
                h = step["attn"](h)

        out = self.out_block(h)
        return out

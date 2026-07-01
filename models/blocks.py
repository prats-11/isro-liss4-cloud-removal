"""
Reusable Building Blocks for Generative AI Models.
Contains residual blocks, attention layers, sinusoidal embeddings, positional
encodings, normalization options, and Vision Transformer patch embeddings.
"""

import math
from typing import Optional, Tuple, Dict, Any, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------------------
# Normalization Helper Instantiation
# ------------------------------------------------------------------------------
def get_norm_layer(
    norm_type: str, 
    channels: int, 
    num_groups: int = 32
) -> nn.Module:
    """
    Returns a normalization module based on request name.

    Args:
        norm_type (str): Type of normalization ('batch', 'instance', 'layer', 'group').
        channels (int): Channel count or feature dimension.
        num_groups (int): Group count if norm_type is 'group'.

    Returns:
        nn.Module: Normalization layer.
    """
    norm_type = norm_type.lower()
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    elif norm_type == "instance":
        return nn.InstanceNorm2d(channels, affine=True, track_running_stats=False)
    elif norm_type == "group":
        # Group count must divide channels evenly
        groups = num_groups if channels % num_groups == 0 else (channels if channels < num_groups else 1)
        return nn.GroupNorm(groups, channels)
    elif norm_type == "layer":
        # In 2D, we can use LayerNorm by permuting or using GroupNorm with 1 group
        return nn.GroupNorm(1, channels)
    else:
        raise ValueError(f"Unsupported normalization type: {norm_type}")


# ------------------------------------------------------------------------------
# Positional and Time Embeddings
# ------------------------------------------------------------------------------
class SinusoidalTimeEmbedding(nn.Module):
    """
    Generates sinusoidal time-step embeddings for diffusion models.
    Maps a 1D batch of timesteps to a high-dimensional vector.
    """
    def __init__(self, emb_dim: int):
        super().__init__()
        self.emb_dim = emb_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            timesteps (torch.Tensor): timesteps of shape (B,) or (B, 1).

        Returns:
            torch.Tensor: Sinusoidal embeddings of shape (B, emb_dim).
        """
        if len(timesteps.shape) == 2:
            timesteps = timesteps.squeeze(-1)

        half_dim = self.emb_dim // 2
        exponent = -math.log(10000.0) * torch.arange(
            start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
        ) / half_dim
        emb = torch.exp(exponent)
        
        # Outer product representation
        args = timesteps[:, None].float() * emb[None, :]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        
        # Zero-pad if dimension is odd
        if self.emb_dim % 2 == 1:
            embedding = F.pad(embedding, (0, 1, 0, 0))

        return embedding


class SinusoidalPositionEmbedding2D(nn.Module):
    """
    Creates 2D sinusoidal coordinate embeddings for spatial attention arrays.
    """
    def __init__(self, embed_dim: int, height: int, width: int):
        super().__init__()
        if embed_dim % 4 != 0:
            raise ValueError(f"Embedding dimension must be divisible by 4, got {embed_dim}")
        
        self.embed_dim = embed_dim
        self.height = height
        self.width = width
        
        # Precompute static grid
        pe = torch.zeros(embed_dim, height, width)
        
        # Spatial coordinate matrices
        grid_y, grid_x = torch.meshgrid(
            torch.arange(0, height, dtype=torch.float32),
            torch.arange(0, width, dtype=torch.float32),
            indexing="ij"
        )
        
        half_dim = embed_dim // 4
        div_term = torch.exp(
            -math.log(10000.0) * torch.arange(0, half_dim, dtype=torch.float32) / half_dim
        )
        
        # Apply sin/cos on y and x independently
        for i in range(half_dim):
            pe[i*2, :, :] = torch.sin(grid_y * div_term[i])
            pe[i*2 + 1, :, :] = torch.cos(grid_y * div_term[i])
            pe[half_dim*2 + i*2, :, :] = torch.sin(grid_x * div_term[i])
            pe[half_dim*2 + i*2 + 1, :, :] = torch.cos(grid_x * div_term[i])
            
        self.register_buffer("pe", pe.unsqueeze(0)) # Shape (1, C, H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Adds static 2D spatial coordinate embeddings to the tensor."""
        # Interpolate if resolution does not match grid
        _, _, h, w = x.shape
        if h != self.height or w != self.width:
            pe_interpolated = F.interpolate(
                self.pe, size=(h, w), mode="bilinear", align_corners=False
            )
            return x + pe_interpolated
        return x + self.pe


# ------------------------------------------------------------------------------
# Residual Blocks
# ------------------------------------------------------------------------------
class StandardResBlock2D(nn.Module):
    """
    Standard Residual block used extensively in GAN and encoder-decoder generators.
    """
    def __init__(
        self, 
        channels: int, 
        norm_type: str = "instance", 
        dropout: float = 0.0
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = get_norm_layer(norm_type, channels)
        self.act1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = get_norm_layer(norm_type, channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        return out + residual


class TimeConditionalResBlock2D(nn.Module):
    """
    Residual block with projection parameters for time embedding injections.
    Primary block utilized inside generative Diffusion models.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        norm_type: str = "group",
        dropout: float = 0.1
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Conv 1
        self.norm1 = get_norm_layer(norm_type, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
        # Time Embedding Projection Layer
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        
        # Conv 2
        self.norm2 = get_norm_layer(norm_type, out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # Residual skip projection
        if in_channels != out_channels:
            self.skip_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip_proj = nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Feature map, shape (B, in_channels, H, W).
            time_emb (torch.Tensor): Time-step embedding, shape (B, time_emb_dim).
        """
        # First layer block
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Project and broadcast time embedding to feature dimensions
        t_proj = self.time_proj(F.silu(time_emb))  # (B, out_channels)
        h = h + t_proj[:, :, None, None]           # Spatial broadcasting

        # Second layer block
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        # Add skip connection
        return h + self.skip_proj(x)


# ------------------------------------------------------------------------------
# Attention Modules
# ------------------------------------------------------------------------------
class MultiHeadSelfAttention2D(nn.Module):
    """
    Spatially-aware 2D Multi-Head Self-Attention.
    Applies standard transformer self-attention over spatial pixels.
    """
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        if channels % num_heads != 0:
            raise ValueError(f"Channels must be divisible by heads, got {channels} and {num_heads}")

        # Linear projections mapping grid features to Query, Key, and Value
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)
        
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        num_pixels = H * W

        # Project to Q, K, V
        qkv = self.qkv(x)  # (B, 3*C, H, W)
        q, k, v = torch.chunk(qkv, 3, dim=1)  # each (B, C, H, W)

        # Reshape to (B, heads, pixels, head_dim) for linear computation
        q = q.view(B, self.num_heads, self.head_dim, num_pixels).transpose(-1, -2) # (B, heads, pixels, head_dim)
        k = k.view(B, self.num_heads, self.head_dim, num_pixels).transpose(-1, -2)
        v = v.view(B, self.num_heads, self.head_dim, num_pixels).transpose(-1, -2)

        # Scaled dot-product attention
        # Query x Key^T -> (B, heads, pixels, pixels)
        attn_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)

        # Attention weights x Value -> (B, heads, pixels, head_dim)
        attn_out = torch.matmul(attn_weights, v)

        # Re-assemble back to (B, C, H, W)
        attn_out = attn_out.transpose(-1, -2).contiguous().view(B, C, H, W)
        
        return x + self.proj_out(attn_out)


class CrossAttention2D(nn.Module):
    """
    Multi-Head Cross-Attention to condition one grid-feature sequence (e.g. LISS-IV)
    using another external auxiliary grid features (e.g. Sentinel-1 SAR or Sentinel-2).
    """
    def __init__(self, target_channels: int, cond_channels: int, num_heads: int = 4):
        super().__init__()
        self.target_channels = target_channels
        self.cond_channels = cond_channels
        self.num_heads = num_heads
        self.head_dim = target_channels // num_heads

        self.q_proj = nn.Conv2d(target_channels, target_channels, kernel_size=1)
        self.k_proj = nn.Conv2d(cond_channels, target_channels, kernel_size=1)
        self.v_proj = nn.Conv2d(cond_channels, target_channels, kernel_size=1)
        
        self.proj_out = nn.Conv2d(target_channels, target_channels, kernel_size=1)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Feature grid of target shape (B, target_channels, H, W).
            cond (torch.Tensor): Condition grid of shape (B, cond_channels, H_c, W_c).
        """
        B, C, H, W = x.shape
        _, _, H_c, W_c = cond.shape
        
        # Project targets to Query, conditions to Key & Value
        q = self.q_proj(x).view(B, self.num_heads, self.head_dim, H*W).transpose(-1, -2)
        k = self.k_proj(cond).view(B, self.num_heads, self.head_dim, H_c*W_c).transpose(-1, -2)
        v = self.v_proj(cond).view(B, self.num_heads, self.head_dim, H_c*W_c).transpose(-1, -2)

        # Cross attention scores
        attn_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)

        # Context alignment
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(-1, -2).contiguous().view(B, C, H, W)

        return x + self.proj_out(attn_out)


# ------------------------------------------------------------------------------
# Transformer Architecture Components
# ------------------------------------------------------------------------------
class PatchEmbed2D(nn.Module):
    """
    Converts a multi-channel 2D satellite image grid into flat patch token embedding sequences.
    """
    def __init__(
        self, 
        patch_size: int = 16, 
        in_channels: int = 3, 
        embed_dim: int = 768
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): shape (B, in_channels, H, W).

        Returns:
            torch.Tensor: sequence tokens of shape (B, num_patches, embed_dim).
        """
        # (B, in_channels, H, W) -> (B, embed_dim, H/patch, W/patch)
        x = self.proj(x)
        # Flatten spatial dims to tokens: (B, embed_dim, NumPatches) -> transpose (B, NumPatches, embed_dim)
        x = x.flatten(2).transpose(1, 2)
        return x


class TransformerBlock(nn.Module):
    """
    Standard pre-norm bidirectional Transformer Encoder Block (ViT style).
    """
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, 
            num_heads, 
            dropout=dropout, 
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # MLP Block
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-Norm Multi-Head Attention skip block
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + attn_out

        # Pre-Norm MLP Feed-Forward skip block
        x = x + self.mlp(self.norm2(x))
        return x

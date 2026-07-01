"""
Vision Transformer (ViT) Masked Autoencoder (MAE) for Satellite Reconstruction.
Implements patch token masking, high-dimensional pre-norm Encoder blocks,
a lightweight linear Decoder, and spatial pixel projection layers.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import PatchEmbed2D, TransformerBlock

class GeospatialViTMAE(nn.Module):
    """
    Geospatial Masked Autoencoder.
    Masks a significant fraction (e.g., 75%) of patch tokens during training,
    encoding only the clear visible tokens, and reconstructing the full LISS-IV scene.
    """
    def __init__(
        self,
        patch_size: int = 16,
        input_channels: int = 9,      # Stack of LISS-IV + AUX
        out_channels: int = 3,        # Target reconstructed LISS-IV
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 4,
        decoder_num_heads: int = 8,
        mlp_ratio: float = 4.0,
        mask_ratio: float = 0.75
    ):
        super().__init__()
        self.patch_size = patch_size
        self.input_channels = input_channels
        self.out_channels = out_channels
        self.mask_ratio = mask_ratio

        # ----------------------------------------------------------------------
        # MAE Encoder
        # ----------------------------------------------------------------------
        self.patch_embed = PatchEmbed2D(
            patch_size=patch_size, 
            in_channels=input_channels, 
            embed_dim=embed_dim
        )
        
        # Learnable cls token and positional embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # Support default spatial grid up to 512x512 pixels (which yields 32x32 = 1024 patches)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1025, embed_dim))

        # Core Encoder stack
        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio)
            for _ in range(depth)
        ])
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # ----------------------------------------------------------------------
        # MAE Decoder
        # ----------------------------------------------------------------------
        self.encoder_to_decoder = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        
        # Learnable mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, 1025, decoder_embed_dim))

        # Core Decoder stack
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(decoder_embed_dim, decoder_num_heads, mlp_ratio)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)

        # Reconstruct pixel projections (predicting channels * patch_size * patch_size per patch)
        self.decoder_pred = nn.Linear(
            decoder_embed_dim, 
            patch_size * patch_size * out_channels, 
            bias=True
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        # Standard ViT initialization rules
        torch.nn.init.normal_(self.pos_embed, std=0.02)
        torch.nn.init.normal_(self.decoder_pos_embed, std=0.02)
        torch.nn.init.normal_(self.cls_token, std=0.02)
        torch.nn.init.normal_(self.mask_token, std=0.02)

        # Initialize linear layers
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def random_masking(
        self, 
        x: torch.Tensor, 
        mask_ratio: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Applies standard random spatial patch masking.

        Args:
            x (torch.Tensor): sequence tokens of shape (B, N, D).
            mask_ratio (float): fraction of patches to mask out.

        Returns:
            Tuple: (masked_x, keep_indices, restore_indices)
        """
        B, N, D = x.shape
        len_keep = int(N * (1 - mask_ratio))

        # Generate random noise scores per patch
        noise = torch.rand(B, N, device=x.device)  # shape (B, N)
        
        # Sort noise to yield random indices
        ids_shuffle = torch.argsort(noise, dim=1)  # shape (B, N)
        ids_restore = torch.argsort(ids_shuffle, dim=1)  # shape (B, N)

        # Keep the lowest noise scores
        ids_keep = ids_shuffle[:, :len_keep]
        # Gather keep tokens
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))

        # Build binary mask: 0 for keep, 1 for mask
        mask = torch.ones([B, N], device=x.device)
        mask[:, :len_keep] = 0
        # Reorganize mask back to original patch sequence
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward_encoder(
        self, 
        x: torch.Tensor, 
        mask_ratio: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs the encoding path, masking tokens for optimized computation."""
        # 1. Map to patches
        x = self.patch_embed(x)  # (B, N, D)
        B, N, D = x.shape

        # 2. Add spatial positional embeddings (excluding cls_token position)
        x = x + self.pos_embed[:, 1:N+1, :]

        # 3. Apply random masking
        if mask_ratio > 0:
            x, mask, ids_restore = self.random_masking(x, mask_ratio)
        else:
            mask = torch.zeros([B, N], device=x.device)
            ids_restore = torch.arange(N, device=x.device).unsqueeze(0).expand(B, -1)

        # 4. Append [cls] token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, keep_N + 1, D)

        # 5. Run Encoder Transformer blocks
        for block in self.encoder_blocks:
            x = block(x)
        x = self.encoder_norm(x)

        return x, mask, ids_restore

    def forward_decoder(
        self, 
        x: torch.Tensor, 
        ids_restore: torch.Tensor
    ) -> torch.Tensor:
        """Restores keep and mask tokens, and decodes full pixel reconstructions."""
        # 1. Project encoder dimension to decoder dimension
        x = self.encoder_to_decoder(x)

        # 2. Extract cls token
        cls_token = x[:, :1, :]
        encoded_patches = x[:, 1:, :]

        # 3. Create missing [mask] tokens and reassemble the full sequence
        B, N_keep, D = encoded_patches.shape
        N_total = ids_restore.shape[1]
        
        # Expand learnable mask tokens to filled sequence
        mask_tokens = self.mask_token.repeat(B, N_total - N_keep, 1)
        # Concat unmasked encoder patches and learnable mask patches
        all_patches = torch.cat([encoded_patches, mask_tokens], dim=1) # (B, N_total, D)
        
        # Restore original spatial ordering
        all_patches = torch.gather(
            all_patches, 
            dim=1, 
            index=ids_restore.unsqueeze(-1).expand(-1, -1, D)
        )

        # Re-attach [cls] token
        x = torch.cat([cls_token, all_patches], dim=1) # (B, N_total + 1, D)

        # 4. Add Decoder positional embedding
        x = x + self.decoder_pos_embed[:, :x.shape[1], :]

        # 5. Run Decoder blocks
        for block in self.decoder_blocks:
            x = block(x)
        x = self.decoder_norm(x)

        # 6. Project patch tokens back to raw pixels
        x = self.decoder_pred(x)  # (B, N_total + 1, patch_size * patch_size * out_channels)
        
        # Extract patches (remove cls token)
        logits = x[:, 1:, :]
        return logits

    def patchify_reconstructed_pixels(self, logits: torch.Tensor, h_patches: int, w_patches: int) -> torch.Tensor:
        """
        Reshapes patch token sequences back to a 2D spatial image grid.

        Args:
            logits (torch.Tensor): Output from the projection head, shape (B, N, patch_size*patch_size*C).
            h_patches (int): Number of vertical patches.
            w_patches (int): Number of horizontal patches.

        Returns:
            torch.Tensor: Reconstructed spatial grid, shape (B, C, H, W).
        """
        B, N, _ = logits.shape
        p = self.patch_size
        C = self.out_channels

        # Reshape to (B, h_patches, w_patches, p, p, C)
        x = logits.view(B, h_patches, w_patches, p, p, C)
        # Transpose to channel-first representation: (B, C, h_patches, p, w_patches, p)
        x = torch.permute(x, (0, 5, 1, 3, 2, 4))
        # Collapse into spatial boundaries: (B, C, H, W)
        x = x.contiguous().view(B, C, h_patches * p, w_patches * p)
        return x

    def forward(
        self, 
        stacked_inputs: torch.Tensor, 
        mask_ratio: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward MAE process.

        Args:
            stacked_inputs (torch.Tensor): Multi-sensor inputs, shape (B, C_in, H, W).
            mask_ratio (Optional[float]): Custom masking ratio. Defaults to self.mask_ratio.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - reconstructed: (B, C_out, H, W) reconstructed spatial grid.
                - mask: (B, N_total) binary mask map showing which patches were masked.
        """
        B, C, H, W = stacked_inputs.shape
        h_patches = H // self.patch_size
        w_patches = W // self.patch_size

        m_ratio = mask_ratio if mask_ratio is not None else self.mask_ratio

        # Encode (with masking)
        enc_out, mask, ids_restore = self.forward_encoder(stacked_inputs, m_ratio)
        
        # Decode (restore and project)
        dec_out = self.forward_decoder(enc_out, ids_restore)
        
        # Reconstruct 2D spatial grid
        reconstructed = self.patchify_reconstructed_pixels(dec_out, h_patches, w_patches)
        
        # Output with pixel boundary scaling
        return reconstructed, mask

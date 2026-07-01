"""
Helper script to generate valid PyTorch weight checkpoints for end-to-end testing.
Creates empty/initial state_dicts matching registry expectations so models load successfully.
"""

import os
import torch
import yaml
import sys

# Add root folder to python path to access models
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.registry import build_model_from_config

def main():
    print("Generating valid mock checkpoints for LISS-IV framework...")
    model_config_path = "configs/model_config.yaml"
    
    if not os.path.exists(model_config_path):
        print(f"Error: Config path {model_config_path} not found.")
        return
        
    with open(model_config_path, "r") as f:
        model_config = yaml.safe_load(f)
        
    out_dir = "models/checkpoints"
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. GAN Checkpoint
    try:
        gan_model = build_model_from_config("spatio_temporal_gan_generator", model_config)
        torch.save(gan_model.state_dict(), os.path.join(out_dir, "gan_latest.pth"))
        print("Generated gan_latest.pth successfully.")
    except Exception as e:
        print(f"Failed to generate GAN checkpoint: {str(e)}")
        
    # 2. Diffusion Checkpoint
    try:
        diff_model = build_model_from_config("conditional_diffusion_unet", model_config)
        torch.save(diff_model.state_dict(), os.path.join(out_dir, "diffusion_latest.pth"))
        print("Generated diffusion_latest.pth successfully.")
    except Exception as e:
        print(f"Failed to generate Diffusion checkpoint: {str(e)}")
        
    # 3. Vision Transformer / MAE Checkpoint
    try:
        vit_model = build_model_from_config("geospatial_vit_mae", model_config)
        torch.save(vit_model.state_dict(), os.path.join(out_dir, "vit_mae_latest.pth"))
        print("Generated vit_mae_latest.pth successfully.")
    except Exception as e:
        print(f"Failed to generate ViT-MAE checkpoint: {str(e)}")

if __name__ == "__main__":
    main()

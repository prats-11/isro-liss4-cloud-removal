# ISRO LISS-IV Automated Cloud Removal and Surface Reconstruction Framework

[![ISRO Hackathon](https://img.shields.io/badge/Hackathon-ISRO-blue.svg)](https://www.isro.gov.in/)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch Version](https://img.shields.io/badge/pytorch-2.2%2B-orange.svg)](https://pytorch.org/)
[![Vite + React](https://img.shields.io/badge/frontend-React%20%2B%20Vite-green.svg)](https://vitejs.dev/)
[![Docker](https://img.shields.io/badge/docker-compose-blue.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An operational, research-grade, full-stack generative AI framework designed to solve persistent cloud and shadow occlusion in optical **ISRO LISS-IV** satellite imagery (5.8m resolution). The system leverages multi-modal co-registered data streams (Sentinel-1 SAR, Sentinel-2 Optical, CartoDEM/SRTM elevation models, and historical clear-sky temporal references) to reconstruct underlying surface features with pixel-level spatial accuracy and spectral consistency.

---

## 📌 Project Overview & System Architecture

```
                                  +------------------------------------------------------+
                                  |                 React + Vite Frontend                |
                                  |      (Interactive Dashboard, Comparison View,        |
                                  |        Visualizer, Metrics, Sandbox triggers)        |
                                  +--------------------------+---------------------------+
                                                             |
                                                       HTTP /api/v1/*
                                                             |
                                                             v
                                  +------------------------------------------------------+
                                  |                    FastAPI Backend                   |
                                  |     (Endpoint Routing, Payload Schema Validation)    |
                                  +--------------------------+---------------------------+
                                                             |
                                                             v
                                  +------------------------------------------------------+
                                  |                Unified Job Manager                   |
                                  |       (Thread-safe background queue execution)       |
                                  +--------------------------+---------------------------+
                                                             |
                                                             v
                                  +------------------------------------------------------+
                                  |               Inference & ML Engine                  |
                                  |  - Sliding-window Patching & Tiling (GDAL/Rasterio)  |
                                  |  - Pretrained Generative Models (GAN, Diffusion, MAE)|
                                  |  - Spatial Feather-weighted Stitching (Linear Blend)  |
                                  |  - Automatic Cloud & Shadow Masking (Spectral Indices)|
                                  |  - Quality Validation & Evaluation (PSNR, SSIM, etc.)|
                                  +------------------------------------------------------+
```

### Core Architecture Modules:
1. **Interactive UI Dashboard**: An intuitive, responsive React dashboard styled with Tailwind CSS, supporting drag-and-drop file upload, real-time background job status tracking, interactive side-by-side swipe comparison of original vs. reconstructed GeoTIFF scenes, live logging, and download pipelines.
2. **Scale-invariant Geospatial Pipeline**: Uses **GDAL** and **Rasterio** to automatically resample, crop, and co-register diverse inputs (LISS-IV, SAR, DEM) to coordinate grids. 
3. **Advanced Tiling Engine**: Implements sliding-window tile splitting with custom strides, enabling processing of arbitrarily large satellite scenes without GPU memory overflow.
4. **Feather-Weighted Reconstructor**: Merges processed patch tiles back into an overall master coordinate frame using a multidimensional Euclidean distance transform. This eliminates boundary artifacts and produces seamless outputs.
5. **Model Registry (Generative AI paradigms)**:
   - **Spatio-Temporal GAN (ST-GAN)**: Employs a dual-discriminator architecture incorporating perceptual VGG losses and spectral consistency loops.
   - **Conditional Diffusion Model (DDPM)**: Iteratively denoises the cloudy region guided by co-registered radar structures (Sentinel-1) and DEM topology.
   - **Vision Transformer Masked Autoencoder (ViT-MAE)**: Reconstructs cloud-occluded pixels by representing them as masked tokens and processing them with spatial self-attention layers.

---

## ⚙️ Mathematical Formulations of Performance Metrics

The framework evaluates surface reconstruction against clear-sky ground-truth targets ($I$) using five research-standard geospatial and spectral metrics.

### 1. Peak Signal-to-Noise Ratio (PSNR)
PSNR measures spatial noise and signal fidelity. High values indicate a cleaner, more accurate reconstruction.
$$\text{PSNR} = 10 \cdot \log_{10} \left( \frac{\text{MAX}_I^2}{\text{MSE}} \right)$$

Where $\text{MAX}_I$ is the maximum possible pixel intensity value (e.g., $65535$ for 16-bit UINT) and $\text{MSE}$ is the Mean Squared Error over image dimensions $M \times N$:
$$\text{MSE} = \frac{1}{M \cdot N} \sum_{i=0}^{M-1} \sum_{j=0}^{N-1} \left[ I(i,j) - K(i,j) \right]^2$$

### 2. Structural Similarity Index (SSIM)
SSIM evaluates luminance, contrast, and structural consistency between the reconstructed ($x$) and ground-truth ($y$) imagery, aligning closely with human visual perception.
$$\text{SSIM}(x,y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$

Where:
- $\mu_x, \mu_y$ are local pixel averages.
- $\sigma_x^2, \sigma_y^2$ are local variances.
- $\sigma_{xy}$ is the cross-covariance.
- $C_1 = (k_1 L)^2$ and $C_2 = (k_2 L)^2$ are stabilizing variables based on dynamic range $L$.

### 3. Spectral Angle Mapper (SAM)
SAM calculates physical spectral distortions by determining the spectral angle between the reconstructed and ground-truth reflectance vectors across $B$ spectral bands. Lower values (close to $0.0$) mean higher spectral accuracy.
$$\text{SAM}(x,y) = \arccos \left( \frac{\sum_{i=1}^B x_i y_i}{\sqrt{\sum_{i=1}^B x_i^2} \sqrt{\sum_{i=1}^B y_i^2}} \right)$$

### 4. Relative Dimensionless Global Error in Synthesis (ERGAS)
ERGAS assesses global spectral synthesis quality, factoring in scale differences and spatial resolutions. Low values indicate an accurate spectral reconstruction.
$$\text{ERGAS} = 100 \frac{h}{l} \sqrt{\frac{1}{B} \sum_{i=1}^B \left( \frac{\text{RMSE}_i}{\mu_i} \right)^2}$$

Where:
- $h/l$ is the ratio of high-resolution LISS-IV pixels to lower-resolution co-registered inputs.
- $\text{RMSE}_i$ is the Root Mean Square Error of band $i$.
- $\mu_i$ is the mean intensity of the reference band $i$.

### 5. Root Mean Square Error (RMSE)
Standard spatial root variance error measured across all $B$ bands:
$$\text{RMSE} = \sqrt{\frac{1}{M \cdot N \cdot B} \sum_{c=1}^B \sum_{i=0}^{M-1} \sum_{j=0}^{N-1} [I_c(i,j) - K_c(i,j)]^2}$$

---

## 🚀 Installation & Local Setup

### System Prerequisites
- **Ubuntu 20.04+ / macOS / Windows WSL2**
- **GDAL Shared Libraries**: Installed globally via `apt-get install gdal-bin libgdal-dev`
- **Node.js**: v18.0 or newer
- **Python**: v3.10 or v3.11
- **CUDA Device (Optional)**: NVIDIA GPU with CUDA 12.1+ for model acceleration

### Local Development Setup

1. **Install GDAL and System Packages (Ubuntu/Debian)**:
   ```bash
   sudo apt-get update
   sudo apt-get install -y build-essential libgdal-dev gdal-bin proj-bin python3-gdal libgl1-mesa-glx
   ```

2. **Clone the Repository**:
   ```bash
   git clone https://github.com/isro-hackathon/liss4-cloud-removal.git
   cd liss4-cloud-removal
   ```

3. **Install Python Packages**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Install Frontend Node Packages**:
   ```bash
   npm install
   ```

5. **Run the Application in Parallel (Vite Frontend + FastAPI Backend)**:
   ```bash
   npm run dev
   ```
   - **Frontend**: Available on `http://localhost:3000`
   - **FastAPI backend Docs**: Accessible on `http://127.0.0.1:8000/docs`

---

## 🐳 Docker Deployment & Containerization

The repository includes a highly optimized, multi-stage production `Dockerfile` that packages both the React client bundle and the PyTorch/GDAL service into a single high-performance container.

### Building and Deploying with Docker Compose

Running the entire stack locally with automatic persistent volumes and GPU hardware acceleration is fully automated:

```bash
# Build the unified image and launch the container in the background
docker-compose up --build -d
```

- **Web Portal Access**: Visit `http://localhost:3000` in your web browser.
- **Service Port Mapping**: Port `3000` maps to the unified Node.js reverse-proxy server, which serves static frontend files and forwards `/api/*` endpoints to the internal FastAPI backend running on port `8000`.
- **GPU Acceleration**: CUDA integration is pre-configured via the `nvidia` driver reservation rules inside `docker-compose.yml`.

---

## 📡 Production REST API Specifications

The FastAPI server provides detailed, self-documenting endpoints accessible via `/docs` (OpenAPI Swagger UI).

| HTTP Method | Route | Description | Request/Response Payloads |
| :--- | :--- | :--- | :--- |
| **GET** | `/api/v1/health` | System health check & CUDA diagnostics | Returns disk status, CUDA state, allocated GPU model and PyTorch version. |
| **POST** | `/api/v1/demo/setup` | Generates a synthetic georeferenced GIS workspace | Auto-creates co-registered, 16-bit coordinate-aligned GeoTIFF bands for fast sandbox testing. |
| **POST** | `/api/v1/upload/liss4` | Upload primary cloudy LISS-IV image | Expects `.tif` file. Runs GIS schema validations via `rasterio` and returns spatial coordinates metadata. |
| **POST** | `/api/v1/upload/dem` | Upload Digital Elevation Model raster | Validates co-registered topography properties. |
| **POST** | `/api/v1/upload/temporal` | Upload historical cloud-free reference scene | Validates aligned resolution grids. |
| **POST** | `/api/v1/inference/start` | Start sliding-window cloud removal task | **Body**: `{ liss4_path: str, model_type: str, checkpoint_path: str, tile_size: int, stride: int }`<br>**Returns**: `201 Created` with a `job_id`. |
| **GET** | `/api/v1/inference/jobs` | Retrieve histories of all tasks | Returns a list of all current, active, completed, or failed background jobs. |
| **GET** | `/api/v1/inference/jobs/{job_id}`| Query active progress and state of single job | Returns `progress` percentage ($0.0$ to $100.0$) and current status. |
| **GET** | `/api/v1/inference/jobs/{job_id}/results`| Fetch finished metrics and output paths | Provides diagnostic integrity details and local output paths. |
| **GET** | `/api/v1/download/{job_id}/reconstructed` | Stream cloud-free GeoTIFF | Downloads the generated, restored composite image. |
| **GET** | `/api/v1/download/{job_id}/mask` | Stream extracted binary cloud mask | Downloads the segmented thick/thin clouds and shadow raster. |
| **GET** | `/api/v1/download/{job_id}/confidence` | Stream spatial certainty map | Downloads the continuous certainty raster. |

---

## 📈 Model Training & Dataset Preparation

### Dataset Structure Preparation
To train new models, structure your satellite data as follows inside `/datasets`:

```
datasets/
├── train/
│   ├── liss4/           # Cloudy LISS-IV 3-band geotiffs (Green, Red, NIR)
│   ├── clear/           # Corresponding clear-sky target scenes (ground-truth)
│   ├── sentinel1/       # Co-registered Sentinel-1 SAR (VV, VH)
│   ├── sentinel2/       # Optional multi-spectral bands
│   ├── dem/             # Digital Elevation Models (SRTM or CartoDEM)
│   └── masks/           # Manual or rule-based binary cloud masks (optional)
└── val/                 # Independent validation split structured similarly
```

### Running Model Training

Execute training runs using the provided CLI scripts:

```bash
# Activate virtual environment
source venv/bin/activate

# Train the Spatio-Temporal GAN Generator
python3 -m training.train --model gan --config configs/model_config.yaml --data datasets/train --epochs 100 --batch_size 16 --lr 0.0002

# Train the Conditional Denoising Diffusion Probabilistic Model (DDPM)
python3 -m training.train --model diffusion --config configs/model_config.yaml --data datasets/train --epochs 150 --batch_size 8 --diffusion_steps 1000
```

`tensorboard` logs and `mlflow` runs are automatically exported to `/logs/` and `/experiments/` respectively, allowing real-time monitoring of loss functions (reconstruction, perceptual, spectral angle, and adversarial loss).

---

## 🧪 Validation & Automated Testing

The codebase includes comprehensive unit and integration tests.

### Running Backend Tests
Execute Python tests via `pytest`:
```bash
pytest tests/test_api.py -v
```

The tests cover:
- **API Contract Checks**: Ensures responses conform to Pydantic models.
- **Geospatial Integrity Tests**: Validates coordinates extraction, projection reading, and raster creation.
- **Workflow Pipeline Tests**: Sets up mock workspaces, triggers background jobs, polls status trackers, and verifies downloaded outputs on disk.

---

## 🛠️ Performance Optimization & Quality Assurance

- **Sliding-Window Memory Optimization**: Employs spatial generator iterators to read and process $256 \times 256$ or $512 \times 512$ tile indices on the fly, preventing Out-Of-Memory (OOM) errors even when processing large gigabyte-scale scenes.
- **Feather-Weighted Overlap Splices**: Evaluates Euclidean distance transforms of overlapping margins to calculate linear blending gradients, preventing hard edges and grid artifacts.
- **Type Checking & Code Quality**: Fully typed in TypeScript and Python, satisfying robust compile checks with `tsc --noEmit` and strict Python PEP8 formatting.

# ==============================================================================
# Multi-Stage Production Dockerfile for ISRO LISS-IV Cloud Removal Framework
# ==============================================================================

# --- Stage 1: Build Frontend SPA ---
FROM node:20-slim AS frontend-builder
WORKDIR /build

COPY package*.json ./
RUN npm ci

# Copy all source files for compilation
COPY index.html vite.config.ts tsconfig.json ./
COPY src/ ./src/

# Compile the production React bundle in /build/dist
RUN npm run build


# --- Stage 2: Unified Production Runtime ---
# We use the standard PyTorch & CUDA image for deep learning model support
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime AS runner

# Set non-interactive installs and unbuffered Python output
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    GDAL_USE_PATH_DIRECTORIES=ON \
    PORT=3000

WORKDIR /app

# 1. Install system dependencies, Geospatial libraries (GDAL), and Node.js
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgdal-dev \
    gdal-bin \
    proj-bin \
    python3-gdal \
    libgl1-mesa-glx \
    libglib2.0-0 \
    git \
    curl \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y nodejs \
    && rm -rf /var/lib/apt/lists/*

# Set GDAL header paths for pip compile
ENV C_INCLUDE_PATH=/usr/include/gdal
ENV CPLUS_INCLUDE_PATH=/usr/include/gdal

# 2. Install Python dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# 3. Install production Node.js dependencies
COPY package*.json ./
RUN npm ci --only=production

# 4. Copy backend source code and support assets
COPY backend/ ./backend/
COPY geospatial/ ./geospatial/
COPY configs/ ./configs/
COPY models/ ./models/
COPY datasets/ ./datasets/

# 5. Copy compiled frontend bundle from Stage 1
COPY --from=frontend-builder /build/dist ./dist

# 6. Copy production Express wrapper
COPY server.js ./

# 7. Setup persistent workspaces directories
RUN mkdir -p outputs logs datasets/demo && \
    chmod -R 777 outputs logs datasets

EXPOSE 3000

# 8. Start the production Node reverse proxy server
CMD ["node", "server.js"]

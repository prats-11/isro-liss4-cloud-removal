"""
FastAPI Server Configuration.
Defines upload directories, default configs, and core parameters.
"""

import os
from pydantic import BaseModel


class Settings(BaseModel):
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "LISS-IV Cloud Removal Production API"
    
    # Base directories
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    UPLOAD_DIR: str = os.path.join(BASE_DIR, "outputs", "uploads")
    JOBS_DIR: str = os.path.join(BASE_DIR, "outputs", "jobs")
    
    # Model configs
    DEFAULT_MODEL_CONFIG_PATH: str = os.path.join(BASE_DIR, "configs", "model_config.yaml")
    DEFAULT_GEOSPATIAL_CONFIG_PATH: str = os.path.join(BASE_DIR, "configs", "geospatial_config.yaml")
    
    # Server configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000


settings = Settings()

# Ensure directories exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.JOBS_DIR, exist_ok=True)

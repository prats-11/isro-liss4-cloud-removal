"""
Master FastAPI Application Entrypoint.
Bootstraps application configurations, exception handlers, middlewares, and routers.
"""

import logging
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.routes.upload import router as upload_router
from backend.routes.inference import router as inference_router
from backend.routes.evaluation import router as evaluation_router
from backend.routes.health import router as health_router
from backend.routes.demo import router as demo_router

# Configure Structured Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("Backend.Main")

# Instantiate FastAPI App
app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "Production-ready FastAPI backend serving Generative AI Cloud Removal models "
        "(GANs, Diffusion, and Vision Transformers/MAEs) for high-resolution LISS-IV "
        "satellite images with tile-based sliding window processing and seamless feather-weighted stitching."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Middleware Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this to specific domains in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global Exception Handlers
@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Gracefully catch ValueError validation problems."""
    logger.warning(f"Validation failure for request to {request.url}: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": f"Input validation failed: {str(exc)}"}
    )


@app.exception_handler(Exception)
async def catch_all_exception_handler(request: Request, exc: Exception):
    """Catch unhandled runtime errors with stack trace logging."""
    logger.error(f"Unhandled system error on {request.url}: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": f"An unexpected server error occurred: {str(exc)}"}
    )


# Root Redirect to OpenAPI Documentation
@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


# Include Routers under standard API Versioning prefix
app.include_router(upload_router, prefix=settings.API_V1_STR)
app.include_router(inference_router, prefix=settings.API_V1_STR)
app.include_router(evaluation_router, prefix=settings.API_V1_STR)
app.include_router(health_router, prefix=settings.API_V1_STR)
app.include_router(demo_router, prefix=settings.API_V1_STR)

logger.info("FastAPI Production Service initialization complete.")

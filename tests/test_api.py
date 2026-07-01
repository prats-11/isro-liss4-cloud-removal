"""
ISRO LISS-IV Cloud Removal Framework - Automated Test Suite

Contains unit, integration, and API contract tests using FastAPI's TestClient.
Tests cover health status, mock GIS setup, payload schema validation,
and complete end-to-end background inference queue monitoring.
"""

import os
import time
import pytest
from fastapi.testclient import TestClient

# Import FastAPI App
from backend.main import app

client = TestClient(app)
API_PREFIX = "/api/v1"


def test_health_endpoint():
    """Unit test for the system diagnostic health endpoint."""
    response = client.get(f"{API_PREFIX}/health")
    assert response.status_code == 200
    
    data = response.json()
    assert data["status"] == "healthy"
    assert "pytorch_version" in data
    assert "gpu_available" in data
    assert "device_name" in data
    assert "storage_capacity" in data
    
    storage = data["storage_capacity"]
    assert "total_gb" in storage
    assert "used_gb" in storage
    assert "free_gb" in storage
    assert "utilization_pct" in storage


def test_demo_setup_endpoint():
    """Integration test that verifies synthetic georeferenced GeoTIFF creation."""
    response = client.post(f"{API_PREFIX}/demo/setup")
    assert response.status_code == 200
    
    data = response.json()
    assert "message" in data
    assert "liss4" in data
    assert "dem" in data
    assert "temporal" in data
    
    # Assert coordinates bounds are present
    liss4_meta = data["liss4"]
    assert liss4_meta["spatial_metadata"]["bands"] == 3
    assert liss4_meta["spatial_metadata"]["width"] == 256
    assert liss4_meta["spatial_metadata"]["height"] == 256
    assert "crs" in liss4_meta["spatial_metadata"]
    assert "bounds" in liss4_meta["spatial_metadata"]
    
    # Verify files actually exist on disk
    assert os.path.exists(liss4_meta["file_path"])
    assert os.path.exists(data["dem"]["file_path"])
    assert os.path.exists(data["temporal"]["file_path"])


def test_inference_start_invalid_payload():
    """API test verifying robust input validation and error responses."""
    # Test completely missing body
    response = client.post(f"{API_PREFIX}/inference/start", json={})
    assert response.status_code == 422  # FastAPI Pydantic Validation Error
    
    # Test valid schema but non-existent file path
    payload = {
        "liss4_path": "/nonexistent/path/to/liss4.tif",
        "model_type": "gan",
        "checkpoint_path": "models/checkpoints/dummy_gan.pth"
    }
    response = client.post(f"{API_PREFIX}/inference/start", json=payload)
    assert response.status_code == 400
    assert "does not exist" in response.json()["detail"]


def test_complete_inference_workflow_integration():
    """
    Complete end-to-end workflow validation:
    1. Create mock georeferenced GeoTIFF scenes via /demo/setup.
    2. Start a background cloud-removal inference job using these paths.
    3. Monitor job queue status transition from 'pending' or 'running' to 'completed'.
    4. Verify that generated products (reconstructed image, confidence maps) are registered.
    """
    # Step 1: Initialize the mock workspace
    setup_resp = client.post(f"{API_PREFIX}/demo/setup")
    assert setup_resp.status_code == 200
    workspace = setup_resp.json()
    
    # Step 2: Trigger the background inference job
    inference_payload = {
        "liss4_path": workspace["liss4"]["file_path"],
        "dem_path": workspace["dem"]["file_path"],
        "temporal_path": workspace["temporal"]["file_path"],
        "model_type": "gan",
        "checkpoint_path": "models/checkpoints/test_gan.pth",
        "tile_size": 128,
        "stride": 64,
        "solar_azimuth": 145.2,
        "solar_elevation": 42.1,
        "diffusion_steps": 10,
        "save_confidence": True
    }
    
    start_resp = client.post(f"{API_PREFIX}/inference/start", json=inference_payload)
    assert start_resp.status_code == 201
    
    job_info = start_resp.json()
    assert "job_id" in job_info
    job_id = job_info["job_id"]
    assert job_info["status"] == "pending"
    
    # Step 3: Wait and poll the job queue status
    max_retries = 15
    job_completed = False
    
    for _ in range(max_retries):
        status_resp = client.get(f"{API_PREFIX}/inference/jobs/{job_id}")
        assert status_resp.status_code == 200
        job_status = status_resp.json()
        
        if job_status["status"] == "completed":
            job_completed = True
            break
        elif job_status["status"] == "failed":
            pytest.fail(f"Background job failed: {job_status['error_message']}")
            
        time.sleep(1)
        
    assert job_completed, "The background inference job did not complete within the timeout period."
    
    # Step 4: Verify results metadata are correct
    results_resp = client.get(f"{API_PREFIX}/inference/jobs/{job_id}/results")
    assert results_resp.status_code == 200
    results = results_resp.json()
    
    assert results["job_id"] == job_id
    assert results["status"] == "completed"
    assert "output_paths" in results
    assert "reconstructed_image" in results["output_paths"]
    assert "cloud_mask" in results["output_paths"]
    assert "confidence_map" in results["output_paths"]
    
    # Verify outputs are on disk
    reconstructed_path = results["output_paths"]["reconstructed_image"]
    assert os.path.exists(reconstructed_path)
    assert os.path.exists(results["output_paths"]["cloud_mask"])
    assert os.path.exists(results["output_paths"]["confidence_map"])
    
    # Step 5: Test that we can list all jobs and find our job in history
    list_resp = client.get(f"{API_PREFIX}/inference/jobs")
    assert list_resp.status_code == 200
    all_jobs = list_resp.json()
    assert any(j["job_id"] == job_id for j in all_jobs)

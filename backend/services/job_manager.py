"""
Background Job Manager and Queue Service.
Coordinates thread-safe execution of high-resolution LISS-IV cloud-removal tasks.
Saves job metadata to a local cache to preserve task histories.
"""

import os
import time
import json
import uuid
import logging
import threading
from typing import Dict, Any, Optional, List

from backend.config import settings
from inference.engine import InferenceEngine

logger = logging.getLogger("Backend.JobManager")


class JobManager:
    """
    Thread-safe orchestrator for executing long-running ML model predictions.
    Uses an in-memory job store with thread locks and writes metadata to disk.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(JobManager, cls).__new__(cls)
                cls._instance._init_manager()
            return cls._instance

    def _init_manager(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.state_file = os.path.join(settings.JOBS_DIR, "jobs_state.json")
        self.lock = threading.Lock()
        self._load_jobs_state()

    def _load_jobs_state(self):
        """Loads historical jobs state from disk if available."""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r") as f:
                    self.jobs = json.load(f)
                logger.info(f"Loaded {len(self.jobs)} jobs from history cache.")
            except Exception as e:
                logger.warning(f"Failed to read jobs state file: {str(e)}. Starting with empty state.")

    def _save_jobs_state(self):
        """Persists current jobs state to disk."""
        try:
            with open(self.state_file, "w") as f:
                json.dump(self.jobs, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to persist jobs state to disk: {str(e)}")

    def create_job(self, params: Dict[str, Any]) -> str:
        """Registers a new job and returns a unique identifier."""
        job_id = str(uuid.uuid4())
        
        with self.lock:
            self.jobs[job_id] = {
                "job_id": job_id,
                "status": "pending",
                "progress": 0.0,
                "created_at": time.time(),
                "started_at": None,
                "completed_at": None,
                "elapsed_seconds": None,
                "error_message": None,
                "params": params,
                "results": None
            }
            self._save_jobs_state()
            
        logger.info(f"Registered job '{job_id}' in state store.")
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Safely fetches metadata for a specific job."""
        with self.lock:
            job = self.jobs.get(job_id)
            if job:
                # Add real-time elapsed seconds tracker if running
                if job["status"] == "running" and job["started_at"]:
                    job["elapsed_seconds"] = round(time.time() - job["started_at"], 2)
                return job.copy()
            return None

    def list_jobs(self) -> List[Dict[str, Any]]:
        """Returns a list of all jobs in the system, sorted by created_at desc."""
        with self.lock:
            all_jobs = list(self.jobs.values())
        # Sort desc
        return sorted(all_jobs, key=lambda x: x["created_at"], reverse=True)

    def update_job_progress(self, job_id: str, progress: float):
        """Callback-friendly method to update active task progress."""
        with self.lock:
            if job_id in self.jobs:
                self.jobs[job_id]["progress"] = round(progress, 2)
                # Keep cache updated periodically
                if int(progress) % 10 == 0:
                    self._save_jobs_state()

    def run_inference_task(self, job_id: str):
        """
        Target function to execute complete scene reconstruction in a background worker.
        """
        job = self.get_job(job_id)
        if not job:
            logger.error(f"Cannot execute background task. Job ID '{job_id}' not found.")
            return

        params = job["params"]
        
        # Update state to Running
        with self.lock:
            self.jobs[job_id]["status"] = "running"
            self.jobs[job_id]["started_at"] = time.time()
            self._save_jobs_state()

        logger.info(f"Started executing model inference for job '{job_id}'...")

        try:
            # 1. Initialize Inference Engine
            engine = InferenceEngine(
                model_type=params["model_type"],
                checkpoint_path=params["checkpoint_path"],
                model_config_path=settings.DEFAULT_MODEL_CONFIG_PATH,
                geospatial_config_path=settings.DEFAULT_GEOSPATIAL_CONFIG_PATH
            )

            # Define progress updates dispatcher
            def progress_cb(pct: float):
                self.update_job_progress(job_id, pct)

            # 2. Run prediction
            output_prefix = f"job_{job_id[:8]}"
            results = engine.predict_scene(
                liss4_path=params["liss4_path"],
                sentinel1_path=params["sentinel1_path"],
                sentinel2_path=params["sentinel2_path"],
                dem_path=params["dem_path"],
                temporal_path=params["temporal_path"],
                output_dir=os.path.join(settings.JOBS_DIR, job_id),
                output_prefix=output_prefix,
                solar_azimuth=params["solar_azimuth"],
                solar_elevation=params["solar_elevation"],
                tile_size=params["tile_size"],
                stride=params["stride"],
                diffusion_steps=params["diffusion_steps"],
                save_confidence=params["save_confidence"],
                progress_callback=progress_cb
            )

            # 3. Finalize success state
            completed_time = time.time()
            elapsed = round(completed_time - self.jobs[job_id]["started_at"], 2)
            
            with self.lock:
                self.jobs[job_id]["status"] = "completed"
                self.jobs[job_id]["progress"] = 100.0
                self.jobs[job_id]["completed_at"] = completed_time
                self.jobs[job_id]["elapsed_seconds"] = elapsed
                self.jobs[job_id]["results"] = results
                self._save_jobs_state()

            logger.info(f"Job '{job_id}' completed successfully in {elapsed}s.")

        except Exception as e:
            # 4. Handle job failures gracefully
            completed_time = time.time()
            elapsed = round(completed_time - self.jobs[job_id]["started_at"], 2) if self.jobs[job_id]["started_at"] else 0.0
            err_msg = str(e)
            logger.error(f"Job '{job_id}' failed: {err_msg}", exc_info=True)

            with self.lock:
                self.jobs[job_id]["status"] = "failed"
                self.jobs[job_id]["progress"] = 100.0
                self.jobs[job_id]["completed_at"] = completed_time
                self.jobs[job_id]["elapsed_seconds"] = elapsed
                self.jobs[job_id]["error_message"] = err_msg
                self._save_jobs_state()


# Singleton Instance
job_manager = JobManager()

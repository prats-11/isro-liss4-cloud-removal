/**
 * Shared Type Definitions for LISS-IV Cloud Removal System.
 */

export type ModelType = "gan" | "diffusion" | "transformer" | "mae";

export interface SpatialMetadata {
  width: number;
  height: number;
  bands: number;
  crs: string;
  bounds: {
    left: number;
    bottom: number;
    right: number;
    top: number;
  };
  data_type: string;
  resolution: [number, number];
}

export interface UploadResponse {
  file_path: string;
  filename: string;
  file_size_bytes: number;
  spatial_metadata: SpatialMetadata | null;
}

export interface InferenceStartRequest {
  model_type: ModelType;
  checkpoint_path: string;
  liss4_path: string;
  sentinel1_path?: string;
  sentinel2_path?: string;
  dem_path?: string;
  temporal_path?: string;
  solar_azimuth?: number;
  solar_elevation?: number;
  tile_size: number;
  stride: number;
  diffusion_steps: number;
  save_confidence: boolean;
}

export interface InferenceStartResponse {
  job_id: string;
  status: string;
  message: string;
}

export interface JobStatusResponse {
  job_id: string;
  status: "pending" | "running" | "completed" | "failed";
  progress: number;
  created_at: number;
  started_at: number | null;
  completed_at: number | null;
  elapsed_seconds: number | null;
  error_message: string | null;
  params?: InferenceStartRequest;
  results?: JobResultResponse | null;
}

export interface JobResultResponse {
  job_id: string;
  status: string;
  master_liss4_scene: string;
  dimensions: string;
  model_type: string;
  total_tiles_processed: number;
  skipped_tiles: number;
  mean_inference_time_per_tile_sec: number;
  total_execution_time_sec: number;
  validation_passed: boolean;
  integrity_diagnostics: Record<string, any>;
  output_paths: {
    reconstructed_image: string | null;
    cloud_mask: string | null;
    confidence_map: string | null;
  };
}

export interface EvaluationMetrics {
  rmse: number | null;
  psnr: number | null;
  mae: number | null;
  cloud_pixels_restored: number;
  restored_ratio: number;
  data_integrity: Record<string, any>;
}

export interface EvaluationResponse {
  job_id: string;
  model_type: string;
  evaluation_basis: string;
  metrics: EvaluationMetrics;
}

export interface SystemHealthResponse {
  status: string;
  pytorch_version: string;
  gpu_available: boolean;
  device_name: string;
  storage_capacity: {
    total_gb: number;
    used_gb: number;
    free_gb: number;
    utilization_pct: number;
  };
}

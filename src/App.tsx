import React, { useState, useEffect } from "react";
import Sidebar from "./components/Sidebar";
import Dashboard from "./components/Dashboard";
import UploadPage from "./components/UploadPage";
import ProcessingPage from "./components/ProcessingPage";
import ResultsPage from "./components/ResultsPage";
import EvaluationPage from "./components/EvaluationPage";
import SettingsPage from "./components/SettingsPage";
import Notification, { Toast, ToastType } from "./components/Notification";
import {
  UploadResponse,
  InferenceStartRequest,
  JobStatusResponse,
  JobResultResponse,
  EvaluationResponse,
  SystemHealthResponse,
} from "./types";

export default function App() {
  const [currentPage, setCurrentPage] = useState<string>("dashboard");
  const [isDarkMode, setIsDarkMode] = useState<boolean>(true);
  
  // System metrics & cache
  const [systemHealth, setSystemHealth] = useState<SystemHealthResponse | null>(null);
  const [jobsList, setJobsList] = useState<JobStatusResponse[]>([]);
  const [uploadedFiles, setUploadedFiles] = useState<Record<string, UploadResponse | null>>({
    liss4: null,
    sentinel1: null,
    sentinel2: null,
    dem: null,
    temporal: null,
  });

  // Settings
  const [settings, setSettings] = useState<InferenceStartRequest>({
    model_type: "gan",
    checkpoint_path: "models/checkpoints/gan_latest.pth",
    liss4_path: "",
    solar_azimuth: 45,
    solar_elevation: 35,
    tile_size: 256,
    stride: 128,
    diffusion_steps: 50,
    save_confidence: true,
  });

  // Active Job states
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<JobStatusResponse | null>(null);
  const [activeResults, setActiveResults] = useState<JobResultResponse | null>(null);
  const [activeEvaluation, setActiveEvaluation] = useState<EvaluationResponse | null>(null);
  
  // Loaders
  const [isDemoLoading, setIsDemoLoading] = useState<boolean>(false);
  const [toasts, setToasts] = useState<Toast[]>([]);

  // Show customized toasts
  const triggerToast = (message: string, type: ToastType = "success") => {
    const id = Math.random().toString();
    setToasts((prev) => [...prev, { id, type, message }]);
  };

  const closeToast = (id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  };

  // 1. Fetch System Health on Load
  const fetchHealth = async () => {
    try {
      const res = await fetch("/api/v1/health");
      if (res.ok) {
        const data = await res.json();
        setSystemHealth(data);
      } else {
        setSystemHealth(null);
      }
    } catch (err) {
      setSystemHealth(null);
    }
  };

  // 2. Fetch Job History
  const fetchJobs = async () => {
    try {
      const res = await fetch("/api/v1/inference/jobs");
      if (res.ok) {
        const data = await res.json();
        setJobsList(data);
      }
    } catch (err) {
      console.warn("Failed fetching jobs log from server.");
    }
  };

  useEffect(() => {
    fetchHealth();
    fetchJobs();

    // Health fetch loop
    const hInterval = setInterval(fetchHealth, 6000);
    const jInterval = setInterval(fetchJobs, 10000);

    return () => {
      clearInterval(hInterval);
      clearInterval(jInterval);
    };
  }, []);

  // Sync checkpoint path when model selection changes in Settings
  useEffect(() => {
    const pathMapping: Record<string, string> = {
      gan: "models/checkpoints/gan_latest.pth",
      diffusion: "models/checkpoints/diffusion_latest.pth",
      transformer: "models/checkpoints/vit_mae_latest.pth",
      mae: "models/checkpoints/vit_mae_latest.pth",
    };
    setSettings((prev) => ({
      ...prev,
      checkpoint_path: pathMapping[prev.model_type] || "models/checkpoints/gan_latest.pth",
    }));
  }, [settings.model_type]);

  // Sync LISS-IV uploaded path to start params
  useEffect(() => {
    if (uploadedFiles.liss4) {
      setSettings((prev) => ({
        ...prev,
        liss4_path: uploadedFiles.liss4!.file_path,
        sentinel1_path: uploadedFiles.sentinel1?.file_path,
        sentinel2_path: uploadedFiles.sentinel2?.file_path,
        dem_path: uploadedFiles.dem?.file_path,
        temporal_path: uploadedFiles.temporal?.file_path,
      }));
    }
  }, [uploadedFiles]);

  // 3. Monitor active running job
  useEffect(() => {
    if (!activeJobId) return;

    let intervalId: any = null;

    const pullStatus = async () => {
      try {
        const res = await fetch(`/api/v1/inference/jobs/${activeJobId}`);
        if (res.ok) {
          const data: JobStatusResponse = await res.json();
          setActiveJob(data);

          // Job completed
          if (data.status === "completed") {
            clearInterval(intervalId);
            triggerToast(`Reconstruction Job completed successfully!`, "success");
            fetchJobs();
            // Load results
            fetchResults(activeJobId);
            fetchEvaluation(activeJobId);
          } else if (data.status === "failed") {
            clearInterval(intervalId);
            triggerToast(`Inference failed: ${data.error_message}`, "error");
            fetchJobs();
          }
        }
      } catch (err) {
        console.error("Error fetching job status: ", err);
      }
    };

    pullStatus();
    intervalId = setInterval(pullStatus, 1500);

    return () => clearInterval(intervalId);
  }, [activeJobId]);

  // Fetch Results and Evaluation data
  const fetchResults = async (jobId: string) => {
    try {
      const res = await fetch(`/api/v1/inference/jobs/${jobId}/results`);
      if (res.ok) {
        const data = await res.json();
        setActiveResults(data);
      }
    } catch (e) {
      console.error(e);
    }
  };

  const fetchEvaluation = async (jobId: string) => {
    try {
      const res = await fetch(`/api/v1/evaluation/${jobId}`);
      if (res.ok) {
        const data = await res.json();
        setActiveEvaluation(data);
      }
    } catch (e) {
      console.error(e);
    }
  };

  // 4. File uploads handler
  const handleFileUpload = async (category: string, file: File) => {
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`/api/v1/upload/${category}`, {
        method: "POST",
        body: formData,
      });

      if (res.ok) {
        const data: UploadResponse = await res.json();
        setUploadedFiles((prev) => ({ ...prev, [category]: data }));
        triggerToast(`Successfully uploaded & georeferenced ${file.name}`, "success");
      } else {
        const errData = await res.json();
        triggerToast(`Upload failed: ${errData.detail || "Validation error"}`, "error");
        throw new Error(errData.detail);
      }
    } catch (err: any) {
      console.error(err);
      throw err;
    }
  };

  // 5. Setup Demo Sandbox Workspace
  const handleSetupDemo = async () => {
    setIsDemoLoading(true);
    try {
      const res = await fetch("/api/v1/demo/setup", { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        setUploadedFiles({
          liss4: data.liss4,
          sentinel1: null,
          sentinel2: null,
          dem: data.dem,
          temporal: data.temporal,
        });
        triggerToast("Demo sandbox georeferenced workspace loaded!", "success");
        setCurrentPage("upload");
      } else {
        triggerToast("Failed to compile demo sandbox workspace.", "error");
      }
    } catch (e) {
      triggerToast("Failed to initialize server sandbox.", "error");
    } finally {
      setIsDemoLoading(false);
    }
  };

  // 6. Start Reconstruction Job
  const handleStartInference = async () => {
    if (!uploadedFiles.liss4) {
      triggerToast("Base LISS-IV GeoTIFF image is required.", "warning");
      return;
    }

    try {
      const res = await fetch("/api/v1/inference/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(settings),
      });

      if (res.ok) {
        const data = await res.json();
        setActiveJobId(data.job_id);
        setActiveJob({
          job_id: data.job_id,
          status: "pending",
          progress: 0.0,
          created_at: Date.now() / 1000,
          started_at: null,
          completed_at: null,
          elapsed_seconds: null,
          error_message: null,
        });
        triggerToast("Background reconstruction task dispatched successfully.", "success");
        setCurrentPage(`processing:${data.job_id}`);
        fetchJobs();
      } else {
        const errData = await res.json();
        triggerToast(`Inference Start Failed: ${errData.detail || "Verification error"}`, "error");
      }
    } catch (err) {
      triggerToast("Failed communicating with background model scheduler.", "error");
    }
  };

  // Page switcher
  const navigateToPage = (dest: string) => {
    if (dest.startsWith("processing:")) {
      const jobId = dest.split(":")[1];
      setActiveJobId(jobId);
      // Fetch details immediately
      const found = jobsList.find((j) => j.job_id === jobId);
      if (found) {
        setActiveJob(found);
      }
      setCurrentPage("processing");
    } else if (dest.startsWith("results:")) {
      const jobId = dest.split(":")[1];
      fetchResults(jobId);
      setCurrentPage("results");
    } else if (dest.startsWith("evaluation:")) {
      const jobId = dest.split(":")[1];
      fetchEvaluation(jobId);
      setCurrentPage("evaluation");
    } else {
      setCurrentPage(dest);
    }
  };

  // Apply visual theme selection class to root
  useEffect(() => {
    const root = window.document.documentElement;
    if (isDarkMode) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [isDarkMode]);

  const isRunning = activeJob?.status === "running" || activeJob?.status === "pending";

  return (
    <div className={`min-h-screen flex transition-colors duration-200 ${isDarkMode ? "bg-slate-950 text-slate-100" : "bg-slate-50 text-slate-900"}`}>
      {/* Toast Notification Container */}
      <Notification toasts={toasts} onClose={closeToast} />

      {/* Main Sidebar Navigation */}
      <Sidebar
        currentPage={currentPage}
        onNavigate={navigateToPage}
        isRunningJob={isRunning}
        activeJobId={activeJobId}
      />

      {/* Primary Layout Frame */}
      <main className="flex-1 overflow-y-auto max-h-screen px-8 py-8 md:px-12">
        {currentPage === "dashboard" && (
          <Dashboard
            systemHealth={systemHealth}
            jobs={jobsList}
            onNavigate={navigateToPage}
            onSetupDemo={handleSetupDemo}
            isDemoLoading={isDemoLoading}
            refreshHealth={fetchHealth}
          />
        )}

        {currentPage === "upload" && (
          <UploadPage
            onFileUpload={handleFileUpload}
            uploadedFiles={uploadedFiles}
            onSetupDemo={handleSetupDemo}
            isDemoLoading={isDemoLoading}
            onNavigateToInference={() => setCurrentPage("settings")}
          />
        )}

        {currentPage === "settings" && (
          <div className="space-y-6">
            <SettingsPage
              settings={settings}
              onUpdateSettings={setSettings}
              isDarkMode={isDarkMode}
              onToggleTheme={() => setIsDarkMode(!isDarkMode)}
            />
            {/* Start Button Drawer */}
            <div className="p-6 bg-slate-900 border border-slate-800 rounded-2xl flex flex-col md:flex-row justify-between items-center gap-4 shadow-lg">
              <div>
                <span className="text-sm font-bold text-white block">Ready to Start Reconstruction?</span>
                <span className="text-xs text-slate-400">
                  Runs sliding-window tiling on the configured {settings.tile_size}x{settings.tile_size} grid.
                </span>
              </div>
              <button
                id="btn-start-job"
                onClick={handleStartInference}
                className="px-6 py-3 bg-indigo-600 hover:bg-indigo-500 text-white font-bold text-xs rounded-xl shadow-lg shadow-indigo-600/20 transition-all flex items-center gap-2 cursor-pointer"
              >
                Dispatch Model Inference Job
              </button>
            </div>
          </div>
        )}

        {currentPage === "processing" && (
          <ProcessingPage
            job={activeJob}
            onNavigateToResults={(id) => navigateToPage(`results:${id}`)}
            onNavigateToDashboard={() => setCurrentPage("dashboard")}
          />
        )}

        {currentPage === "results" && (
          <ResultsPage
            results={activeResults}
            jobId={activeJobId || ""}
            onNavigateToEvaluation={(id) => navigateToPage(`evaluation:${id}`)}
            onNavigateToDashboard={() => setCurrentPage("dashboard")}
          />
        )}

        {currentPage === "evaluation" && (
          <EvaluationPage
            evaluation={activeEvaluation}
            jobId={activeJobId || ""}
            onNavigateToResults={(id) => navigateToPage(`results:${id}`)}
          />
        )}
      </main>
    </div>
  );
}

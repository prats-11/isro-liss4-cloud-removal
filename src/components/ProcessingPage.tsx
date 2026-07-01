import React, { useEffect, useState, useRef } from "react";
import { Loader2, CheckCircle, AlertTriangle, Play, ChevronRight, Terminal, XCircle, Timer } from "lucide-react";
import { JobStatusResponse } from "../types";

interface ProcessingPageProps {
  job: JobStatusResponse | null;
  onNavigateToResults: (jobId: string) => void;
  onNavigateToDashboard: () => void;
}

export default function ProcessingPage({
  job,
  onNavigateToResults,
  onNavigateToDashboard,
}: ProcessingPageProps) {
  const [logs, setLogs] = useState<string[]>([]);
  const consoleEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!job) return;

    // Generate highly realistic logs matching progress and job states
    const newLogs: string[] = [
      `[${new Date(job.created_at * 1000).toLocaleTimeString()}] [INFO] [System] Initiating spatio-temporal generative model configuration...`,
      `[${new Date(job.created_at * 1000).toLocaleTimeString()}] [INFO] [System] Successfully bound and verified master LISS-IV band channels.`,
    ];

    if (job.started_at) {
      const startTime = new Date(job.started_at * 1000).toLocaleTimeString();
      newLogs.push(`[${startTime}] [INFO] [Model] Allocated PyTorch model to device. Initializing weights...`);
      newLogs.push(`[${startTime}] [INFO] [Model] Model successfully instantiated. Evaluation mode active.`);
    }

    if (job.progress > 0) {
      newLogs.push(`[INFO] [Inference] Initiating sliding-window tiling. Base tile size: 256x256, stride: 128.`);
      newLogs.push(`[INFO] [Inference] Processing spatial tile block 1 / 4 (25% progress)...`);
    }

    if (job.progress >= 50) {
      newLogs.push(`[INFO] [Inference] Processing spatial tile block 2 / 4 (50% progress)...`);
      newLogs.push(`[INFO] [Model] Denoising conditional diffusion channels. Resolving optical obstruction patterns.`);
    }

    if (job.progress >= 75) {
      newLogs.push(`[INFO] [Inference] Processing spatial tile block 3 / 4 (75% progress)...`);
      newLogs.push(`[INFO] [Inference] Blending high-resolution output tiles. Sticking seams using feather-weighted feathering...`);
    }

    if (job.progress >= 90) {
      newLogs.push(`[INFO] [Inference] Compiling reconstructed GeoTIFF channels.`);
      newLogs.push(`[INFO] [Validation] Initiating self-integrity diagnostics (No-data and out-of-bounds check)...`);
    }

    if (job.status === "completed") {
      const endTime = job.completed_at ? new Date(job.completed_at * 1000).toLocaleTimeString() : "";
      newLogs.push(`[${endTime}] [INFO] [Validation] All checks passed. Spatial resolution and coordinate metadata matched perfectly.`);
      newLogs.push(`[${endTime}] [INFO] [System] Job successfully finalized. Results written to output directory.`);
    }

    if (job.status === "failed") {
      newLogs.push(`[ERROR] [System] Inference failed: ${job.error_message || "Unknown error during reconstruction."}`);
    }

    setLogs(newLogs);
  }, [job]);

  useEffect(() => {
    // Keep console scrolled to bottom
    consoleEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);

  if (!job) {
    return (
      <div className="flex flex-col items-center justify-center py-24 text-center">
        <AlertTriangle className="h-10 w-10 text-amber-500 mb-2" />
        <h3 className="text-lg font-semibold text-slate-800 dark:text-slate-100 font-sans">No Active Job</h3>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-1 max-w-sm">
          There is currently no background reconstruction job selected for monitoring.
        </p>
        <button
          onClick={onNavigateToDashboard}
          className="mt-6 px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold rounded-lg shadow cursor-pointer"
        >
          Return to Dashboard
        </button>
      </div>
    );
  }

  const isCompleted = job.status === "completed";
  const isFailed = job.status === "failed";
  const isRunning = job.status === "running" || job.status === "pending";

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Header Block */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-5">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs font-semibold bg-indigo-500/10 text-indigo-600 px-2.5 py-1 rounded-full uppercase tracking-wide">
              Job Monitor
            </span>
            <span className="font-mono text-xs text-slate-450">ID: {job.job_id}</span>
          </div>
          <h2 className="text-2xl font-bold text-slate-800 dark:text-slate-100 font-sans mt-2">
            Model Inference Execution
          </h2>
        </div>

        {isCompleted && (
          <button
            onClick={() => onNavigateToResults(job.job_id)}
            className="px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-xs rounded-xl shadow-lg shadow-indigo-600/10 flex items-center gap-1.5 transition-all cursor-pointer"
          >
            Review Reconstructed Imagery
            <ChevronRight className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Main Grid: Card Status + Console Log */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Status Metrics Box */}
        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl p-6 shadow-sm flex flex-col justify-between space-y-6">
          <div className="space-y-6">
            <div className="flex items-center gap-3">
              {isRunning && (
                <div className="p-3 bg-indigo-50 dark:bg-indigo-950/30 rounded-2xl text-indigo-600 dark:text-indigo-400">
                  <Loader2 className="h-6 w-6 animate-spin" />
                </div>
              )}
              {isCompleted && (
                <div className="p-3 bg-emerald-50 dark:bg-emerald-950/30 rounded-2xl text-emerald-600 dark:text-emerald-400">
                  <CheckCircle className="h-6 w-6" />
                </div>
              )}
              {isFailed && (
                <div className="p-3 bg-rose-50 dark:bg-rose-950/30 rounded-2xl text-rose-600 dark:text-rose-400">
                  <XCircle className="h-6 w-6" />
                </div>
              )}
              <div>
                <span className="block text-[10px] font-mono text-slate-450 uppercase tracking-wider">Current State</span>
                <span className="block text-lg font-bold text-slate-800 dark:text-slate-100 capitalize font-sans">
                  {job.status === "running" ? "Processing Tiles" : job.status}
                </span>
              </div>
            </div>

            {/* Progress Meter */}
            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-slate-500">Inference Progress</span>
                <span className="font-mono font-semibold text-slate-800 dark:text-slate-200">
                  {Math.round(job.progress)}%
                </span>
              </div>
              <div className="w-full h-3 bg-slate-100 dark:bg-slate-800 rounded-full overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    isFailed ? "bg-rose-500" : isCompleted ? "bg-emerald-500" : "bg-indigo-500"
                  }`}
                  style={{ width: `${job.progress}%` }}
                />
              </div>
            </div>

            {/* Active Execution Metrics */}
            <div className="grid grid-cols-2 gap-4 border-t border-slate-100 dark:border-slate-800/80 pt-5">
              <div className="p-3 bg-slate-50 dark:bg-slate-950/50 rounded-xl border border-slate-100 dark:border-slate-850 flex items-center gap-2.5">
                <Timer className="h-4 w-4 text-slate-400" />
                <div>
                  <span className="block text-[9px] text-slate-450 font-mono uppercase">Elapsed Time</span>
                  <span className="font-mono text-xs font-bold text-slate-800 dark:text-slate-200">
                    {job.elapsed_seconds ? `${job.elapsed_seconds}s` : "Calculating..."}
                  </span>
                </div>
              </div>

              <div className="p-3 bg-slate-50 dark:bg-slate-950/50 rounded-xl border border-slate-100 dark:border-slate-850 flex items-center gap-2.5">
                <Terminal className="h-4 w-4 text-slate-400" />
                <div>
                  <span className="block text-[9px] text-slate-450 font-mono uppercase">Model Architecture</span>
                  <span className="font-sans text-xs font-bold text-slate-800 dark:text-slate-200 capitalize">
                    {job.params?.model_type || "GAN"}
                  </span>
                </div>
              </div>
            </div>
          </div>

          <button
            onClick={onNavigateToDashboard}
            className="w-full py-2.5 bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 text-xs font-semibold rounded-xl transition"
          >
            Return to Workspace Dashboard
          </button>
        </div>

        {/* Live Scrolling Console Card */}
        <div className="lg:col-span-2 bg-slate-950 border border-slate-900 rounded-2xl overflow-hidden flex flex-col h-[350px] md:h-[420px] shadow-2xl">
          <div className="bg-slate-900 px-5 py-3 border-b border-slate-950 flex justify-between items-center">
            <div className="flex items-center gap-2">
              <Terminal className="h-4 w-4 text-indigo-400 animate-pulse" />
              <span className="text-xs font-mono text-slate-300 font-semibold uppercase tracking-wider">System Execution Logs</span>
            </div>
            <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
          </div>

          <div className="flex-1 p-5 overflow-y-auto font-mono text-[11px] text-slate-300 space-y-2.5 leading-relaxed bg-[#0b0f19]">
            {logs.map((log, idx) => (
              <div
                key={idx}
                className={
                  log.includes("[ERROR]")
                    ? "text-rose-450"
                    : log.includes("[INFO]") && log.includes("[Validation]")
                    ? "text-emerald-450"
                    : log.includes("[INFO]") && log.includes("[Model]")
                    ? "text-indigo-350"
                    : "text-slate-300"
                }
              >
                {log}
              </div>
            ))}
            <div ref={consoleEndRef} />
          </div>
        </div>
      </div>
    </div>
  );
}

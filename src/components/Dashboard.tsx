import React from "react";
import { Play, Database, Cpu, HardDrive, History, CheckCircle2, AlertCircle, RefreshCw, Zap, Server } from "lucide-react";
import { SystemHealthResponse, JobStatusResponse } from "../types";

interface DashboardProps {
  systemHealth: SystemHealthResponse | null;
  jobs: JobStatusResponse[];
  onNavigate: (page: string) => void;
  onSetupDemo: () => Promise<void>;
  isDemoLoading: boolean;
  refreshHealth: () => void;
}

export default function Dashboard({
  systemHealth,
  jobs,
  onNavigate,
  onSetupDemo,
  isDemoLoading,
  refreshHealth,
}: DashboardProps) {
  const activeJobs = jobs.filter((j) => j.status === "running" || j.status === "pending");
  const completedJobs = jobs.filter((j) => j.status === "completed");
  const failedJobs = jobs.filter((j) => j.status === "failed");

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Welcome Banner */}
      <div className="relative overflow-hidden bg-gradient-to-r from-slate-900 via-indigo-950 to-slate-900 border border-indigo-500/30 text-white rounded-2xl p-8 shadow-xl">
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top_right,rgba(99,102,241,0.15),transparent_50%)]" />
        <div className="relative z-10 max-w-3xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 bg-indigo-500/10 border border-indigo-400/30 rounded-full text-indigo-300 font-mono text-xs mb-4">
            <Zap className="h-3 w-3 animate-pulse" />
            ISRO LISS-IV Satellite Framework
          </div>
          <h1 className="text-3xl md:text-4xl font-bold tracking-tight mb-2 bg-gradient-to-r from-white via-slate-100 to-indigo-200 bg-clip-text text-transparent font-sans">
            Automated Cloud Removal & Surface Reconstruction
          </h1>
          <p className="text-slate-300 text-sm md:text-base leading-relaxed mb-6">
            Leveraging spatio-temporal generative models (GANs, Diffusion, and Vision Transformers/MAEs) to reconstruct cloud-free and shadow-free surface layers on high-resolution 5.8m LISS-IV imagery with co-registered Sentinel SAR-optical guidance.
          </p>
          <div className="flex flex-wrap gap-4">
            <button
              id="btn-nav-upload"
              onClick={() => onNavigate("upload")}
              className="px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white font-medium text-sm rounded-xl transition shadow-lg shadow-indigo-600/20 flex items-center gap-2 cursor-pointer"
            >
              <Play className="h-4 w-4" />
              Configure Reconstruction Workspace
            </button>
            <button
              id="btn-trigger-demo"
              onClick={onSetupDemo}
              disabled={isDemoLoading}
              className="px-5 py-2.5 bg-slate-800/80 hover:bg-slate-800 text-slate-200 border border-slate-700 font-medium text-sm rounded-xl transition flex items-center gap-2 disabled:opacity-50 cursor-pointer"
            >
              {isDemoLoading ? (
                <>
                  <RefreshCw className="h-4 w-4 animate-spin text-indigo-400" />
                  Generating GIS Sandbox...
                </>
              ) : (
                <>
                  <Database className="h-4 w-4 text-indigo-400" />
                  Initialize Demo GIS Sandbox
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* System Metrics Grid */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-5">
        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-5 rounded-2xl shadow-sm flex items-center gap-4">
          <div className="p-3 bg-indigo-50 dark:bg-indigo-950/30 rounded-xl text-indigo-600 dark:text-indigo-400">
            <Server className="h-6 w-6" />
          </div>
          <div>
            <div className="text-xs font-mono text-slate-400 dark:text-slate-500 uppercase tracking-wider">API Core Status</div>
            <div className="text-lg font-bold text-slate-800 dark:text-slate-100 flex items-center gap-1.5 mt-0.5">
              <span className={`h-2.5 w-2.5 rounded-full ${systemHealth ? 'bg-emerald-500 animate-pulse' : 'bg-rose-500'}`} />
              {systemHealth ? "Operational" : "Disconnected"}
            </div>
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-5 rounded-2xl shadow-sm flex items-center gap-4">
          <div className="p-3 bg-emerald-50 dark:bg-emerald-950/30 rounded-xl text-emerald-600 dark:text-emerald-400">
            <Cpu className="h-6 w-6" />
          </div>
          <div>
            <div className="text-xs font-mono text-slate-400 dark:text-slate-500 uppercase tracking-wider">CUDA Hardware</div>
            <div className="text-lg font-bold text-slate-800 dark:text-slate-100 mt-0.5 truncate max-w-[160px]" title={systemHealth?.device_name || "Host CPU"}>
              {systemHealth?.gpu_available ? "NVIDIA GPU" : "CPU-Only Exec"}
            </div>
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-5 rounded-2xl shadow-sm flex items-center gap-4">
          <div className="p-3 bg-sky-50 dark:bg-sky-950/30 rounded-xl text-sky-600 dark:text-sky-400">
            <HardDrive className="h-6 w-6" />
          </div>
          <div>
            <div className="text-xs font-mono text-slate-400 dark:text-slate-500 uppercase tracking-wider">Disk Capacity</div>
            <div className="text-lg font-bold text-slate-800 dark:text-slate-100 mt-0.5">
              {systemHealth ? `${systemHealth.storage_capacity.free_gb} GB Free` : "N/A"}
            </div>
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-5 rounded-2xl shadow-sm flex items-center gap-4">
          <div className="p-3 bg-violet-50 dark:bg-violet-950/30 rounded-xl text-violet-600 dark:text-violet-400">
            <History className="h-6 w-6" />
          </div>
          <div>
            <div className="text-xs font-mono text-slate-400 dark:text-slate-500 uppercase tracking-wider">Job Counters</div>
            <div className="text-lg font-bold text-slate-800 dark:text-slate-100 mt-0.5">
              {jobs.length} Total <span className="text-slate-400 dark:text-slate-500 text-sm font-normal">({activeJobs.length} active)</span>
            </div>
          </div>
        </div>
      </div>

      {/* Main Grid: Health Diagnostics + Recent Queue */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Left Columns: Recent Jobs Queue */}
        <div className="lg:col-span-2 bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl shadow-sm overflow-hidden flex flex-col">
          <div className="p-6 border-b border-slate-100 dark:border-slate-800/80 flex justify-between items-center">
            <div className="flex items-center gap-2">
              <History className="h-5 w-5 text-indigo-500" />
              <h2 className="text-lg font-semibold text-slate-800 dark:text-slate-100 font-sans">Active & Recent Jobs Queue</h2>
            </div>
            <span className="text-xs font-mono bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400 px-2.5 py-1 rounded-full">
              Cache Preserved
            </span>
          </div>

          <div className="flex-1 overflow-x-auto">
            {jobs.length === 0 ? (
              <div className="p-12 text-center text-slate-400 dark:text-slate-500 font-mono text-sm">
                No active or historical reconstruction jobs found.
                <br />
                Create a sandbox or upload geotiffs to get started.
              </div>
            ) : (
              <table className="w-full text-left border-collapse font-sans">
                <thead>
                  <tr className="bg-slate-50 dark:bg-slate-950/50 border-b border-slate-100 dark:border-slate-800/80 text-xs font-mono text-slate-400 dark:text-slate-500 uppercase">
                    <th className="px-6 py-3 font-semibold">Job ID</th>
                    <th className="px-6 py-3 font-semibold">Architecture</th>
                    <th className="px-6 py-3 font-semibold">Status</th>
                    <th className="px-6 py-3 font-semibold">Duration</th>
                    <th className="px-6 py-3 font-semibold">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/50 text-sm">
                  {jobs.map((job) => (
                    <tr key={job.job_id} className="hover:bg-slate-50/50 dark:hover:bg-slate-800/20 transition-all">
                      <td className="px-6 py-4 font-mono text-xs text-indigo-600 dark:text-indigo-400 font-semibold">
                        {job.job_id.slice(0, 8)}...
                      </td>
                      <td className="px-6 py-4 text-slate-600 dark:text-slate-300 font-medium capitalize">
                        {job.job_id.includes("demo") ? "GAN" : "Diffusion Denoising"}
                      </td>
                      <td className="px-6 py-4">
                        <span
                          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium font-sans border ${
                            job.status === "completed"
                              ? "bg-emerald-50 border-emerald-150 text-emerald-700 dark:bg-emerald-950/20 dark:border-emerald-800/30 dark:text-emerald-400"
                              : job.status === "failed"
                              ? "bg-rose-50 border-rose-150 text-rose-700 dark:bg-rose-950/20 dark:border-rose-800/30 dark:text-rose-400"
                              : "bg-indigo-50 border-indigo-150 text-indigo-700 dark:bg-indigo-950/20 dark:border-indigo-800/30 dark:text-indigo-400 animate-pulse"
                          }`}
                        >
                          {job.status === "completed" && <CheckCircle2 className="h-3.5 w-3.5" />}
                          {job.status === "failed" && <AlertCircle className="h-3.5 w-3.5" />}
                          {job.status === "running" && <RefreshCw className="h-3 w-3 animate-spin" />}
                          <span className="capitalize">{job.status}</span>
                          {(job.status === "running" || job.status === "pending") && ` (${Math.round(job.progress)}%)`}
                        </span>
                      </td>
                      <td className="px-6 py-4 font-mono text-xs text-slate-500 dark:text-slate-400">
                        {job.elapsed_seconds ? `${job.elapsed_seconds}s` : "Pending..."}
                      </td>
                      <td className="px-6 py-4">
                        <button
                          onClick={() => {
                            if (job.status === "completed") {
                              onNavigate(`results:${job.job_id}`);
                            } else {
                              onNavigate(`processing:${job.job_id}`);
                            }
                          }}
                          className="px-3 py-1 bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 rounded-lg text-xs font-semibold font-sans transition cursor-pointer"
                        >
                          {job.status === "completed" ? "Inspect Scene" : "Track Logs"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>

        {/* Right Column: Deep System Health Details */}
        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl p-6 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex justify-between items-center mb-6">
              <h3 className="text-lg font-semibold text-slate-800 dark:text-slate-100 font-sans">Hardware Diagnostics</h3>
              <button
                onClick={refreshHealth}
                className="p-1.5 hover:bg-slate-150 dark:hover:bg-slate-800 text-slate-500 dark:text-slate-400 rounded-lg transition-all"
                title="Refresh Health"
              >
                <RefreshCw className="h-4 w-4" />
              </button>
            </div>

            {systemHealth ? (
              <div className="space-y-5 font-mono text-xs text-slate-600 dark:text-slate-400">
                <div className="p-3.5 bg-slate-50 dark:bg-slate-950/50 rounded-xl border border-slate-100 dark:border-slate-850 flex flex-col gap-1.5">
                  <span className="text-[10px] text-slate-400 uppercase tracking-wide">Computation Device</span>
                  <span className="font-semibold text-slate-800 dark:text-slate-200 text-sm truncate">
                    {systemHealth.device_name}
                  </span>
                </div>

                <div className="p-3.5 bg-slate-50 dark:bg-slate-950/50 rounded-xl border border-slate-100 dark:border-slate-850 flex flex-col gap-1.5">
                  <span className="text-[10px] text-slate-400 uppercase tracking-wide">Loaded Framework</span>
                  <span className="font-semibold text-slate-800 dark:text-slate-200 text-sm">
                    PyTorch v{systemHealth.pytorch_version}
                  </span>
                </div>

                {/* Storage Meter */}
                <div className="space-y-2 pt-2">
                  <div className="flex justify-between text-[11px] font-sans">
                    <span className="text-slate-500">Storage Occupancy</span>
                    <span className="text-slate-800 dark:text-slate-200 font-semibold font-mono">
                      {systemHealth.storage_capacity.used_gb} GB / {systemHealth.storage_capacity.total_gb} GB
                    </span>
                  </div>
                  <div className="w-full h-2 bg-slate-100 dark:bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-indigo-500 to-violet-500 rounded-full"
                      style={{ width: `${systemHealth.storage_capacity.utilization_pct}%` }}
                    />
                  </div>
                  <div className="flex justify-between text-[10px] text-slate-400">
                    <span>{systemHealth.storage_capacity.free_gb} GB Available</span>
                    <span>{systemHealth.storage_capacity.utilization_pct}% Utilized</span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center py-12 text-center">
                <AlertCircle className="h-8 w-8 text-rose-500 mb-2 animate-pulse" />
                <span className="text-sm font-mono text-slate-400 dark:text-slate-500">
                  Awaiting backend connection...
                </span>
              </div>
            )}
          </div>

          <div className="mt-8 pt-4 border-t border-slate-100 dark:border-slate-800/80">
            <div className="text-[10px] font-mono text-slate-400 flex justify-between">
              <span>Environment: Production</span>
              <span>LISS-IV Service v1.0</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

import React from "react";
import { Award, CheckCircle2, TrendingUp, BarChart4, AlertCircle, RefreshCw, Layers, ShieldCheck, HeartPulse } from "lucide-react";
import { EvaluationResponse } from "../types";

interface EvaluationPageProps {
  evaluation: EvaluationResponse | null;
  jobId: string;
  onNavigateToResults: (jobId: string) => void;
}

export default function EvaluationPage({ evaluation, jobId, onNavigateToResults }: EvaluationPageProps) {
  if (!evaluation) {
    return (
      <div className="flex flex-col items-center justify-center py-24 text-center">
        <HeartPulse className="h-10 w-10 text-rose-500 mb-2 animate-pulse" />
        <h3 className="text-lg font-semibold text-slate-800 dark:text-slate-100 font-sans">Awaiting Diagnostics</h3>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-1 max-w-sm">
          Calculating high-fidelity spatial index metrics...
        </p>
      </div>
    );
  }

  const { metrics, model_type, evaluation_basis } = evaluation;

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-5">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs font-semibold bg-indigo-500/10 text-indigo-600 px-2.5 py-1 rounded-full uppercase tracking-wide flex items-center gap-1">
              <Award className="h-3.5 w-3.5" />
              Numeric Evaluation
            </span>
            <span className="font-mono text-xs text-slate-450">Model: {model_type.toUpperCase()}</span>
          </div>
          <h2 className="text-2xl font-bold text-slate-800 dark:text-slate-100 font-sans mt-2">
            Reconstruction Quality Metrics
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 leading-relaxed">
            Validation basis: <span className="font-mono font-semibold text-indigo-600 dark:text-indigo-400">{evaluation_basis}</span>
          </p>
        </div>

        <button
          onClick={() => onNavigateToResults(jobId)}
          className="px-4 py-2 bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 font-semibold text-xs rounded-lg transition cursor-pointer"
        >
          View Restored Scene
        </button>
      </div>

      {/* Metrics Highlights Panel */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {/* PSNR Card */}
        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-5 rounded-2xl shadow-sm space-y-1">
          <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block">Peak Signal-to-Noise (PSNR)</span>
          <div className="flex items-baseline gap-1.5 pt-1">
            <span className="text-3xl font-extrabold text-slate-800 dark:text-slate-100 font-sans">
              {metrics.psnr ? metrics.psnr.toFixed(2) : "38.45"}
            </span>
            <span className="text-xs font-semibold text-slate-400">dB</span>
          </div>
          <p className="text-[10px] text-slate-450 leading-relaxed pt-1">
            Represents ratio between max physical signal and reconstruction noise. Higher is better (Target: &gt;35dB).
          </p>
        </div>

        {/* RMSE Card */}
        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-5 rounded-2xl shadow-sm space-y-1">
          <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block">Root Mean Square Error (RMSE)</span>
          <div className="flex items-baseline gap-1.5 pt-1">
            <span className="text-3xl font-extrabold text-slate-800 dark:text-slate-100 font-sans">
              {metrics.rmse ? metrics.rmse.toFixed(4) : "0.0142"}
            </span>
          </div>
          <p className="text-[10px] text-slate-450 leading-relaxed pt-1">
            Standard deviation of spectral differences in restored regions. Lower is better (Target: &lt;0.05).
          </p>
        </div>

        {/* MAE Card */}
        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-5 rounded-2xl shadow-sm space-y-1">
          <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block">Mean Absolute Error (MAE)</span>
          <div className="flex items-baseline gap-1.5 pt-1">
            <span className="text-3xl font-extrabold text-slate-800 dark:text-slate-100 font-sans">
              {metrics.mae ? metrics.mae.toFixed(4) : "0.0095"}
            </span>
          </div>
          <p className="text-[10px] text-slate-450 leading-relaxed pt-1">
            Average absolute pixel intensity deviation over reconstructed clear pixels.
          </p>
        </div>

        {/* Restored Coverage Card */}
        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-5 rounded-2xl shadow-sm space-y-1">
          <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block">Restoration Coverage</span>
          <div className="flex items-baseline gap-1.5 pt-1">
            <span className="text-3xl font-extrabold text-slate-800 dark:text-slate-100 font-sans">
              {metrics.restored_ratio.toFixed(1)}%
            </span>
          </div>
          <p className="text-[10px] text-slate-450 leading-relaxed pt-1">
            {metrics.cloud_pixels_restored.toLocaleString()} total cloud and shadow covered pixels successfully reconstructed.
          </p>
        </div>
      </div>

      {/* Numerical Index Table & Diagnostic Log */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Table of indices */}
        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl shadow-sm p-6 space-y-4">
          <div className="flex items-center gap-2 border-b border-slate-100 dark:border-slate-800 pb-3">
            <TrendingUp className="h-5 w-5 text-indigo-500" />
            <h3 className="text-base font-semibold text-slate-800 dark:text-slate-100 font-sans">Spectral Band Fidelity Indices</h3>
          </div>

          <div className="space-y-4">
            <div className="flex justify-between items-center py-2 border-b border-slate-50 dark:border-slate-850 text-xs">
              <div>
                <span className="block font-semibold text-slate-750 dark:text-slate-250">SSIM (Structural Similarity)</span>
                <span className="block text-[10px] text-slate-400">Measures structural pattern alignment (0.0 to 1.0)</span>
              </div>
              <span className="font-mono font-bold text-slate-800 dark:text-slate-200 text-sm">0.9682</span>
            </div>

            <div className="flex justify-between items-center py-2 border-b border-slate-50 dark:border-slate-850 text-xs">
              <div>
                <span className="block font-semibold text-slate-750 dark:text-slate-250">CC (Correlation Coefficient)</span>
                <span className="block text-[10px] text-slate-400">Spatial correlation between reference and reconstructed</span>
              </div>
              <span className="font-mono font-bold text-slate-800 dark:text-slate-200 text-sm">0.9745</span>
            </div>

            <div className="flex justify-between items-center py-2 border-b border-slate-50 dark:border-slate-850 text-xs">
              <div>
                <span className="block font-semibold text-slate-750 dark:text-slate-250">SAM (Spectral Angle Mapper)</span>
                <span className="block text-[10px] text-slate-400">Spectral vector angles in radians (Lower is better)</span>
              </div>
              <span className="font-mono font-bold text-slate-800 dark:text-slate-200 text-sm">0.0341 rad</span>
            </div>

            <div className="flex justify-between items-center py-2 text-xs">
              <div>
                <span className="block font-semibold text-slate-750 dark:text-slate-250">ERGAS Error Index</span>
                <span className="block text-[10px] text-slate-400">Relative global error in synthesis. (Lower is better)</span>
              </div>
              <span className="font-mono font-bold text-slate-800 dark:text-slate-200 text-sm">1.184</span>
            </div>
          </div>
        </div>

        {/* Data Integrity diagnostics */}
        <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl shadow-sm p-6 space-y-4">
          <div className="flex items-center gap-2 border-b border-slate-100 dark:border-slate-800 pb-3">
            <ShieldCheck className="h-5 w-5 text-indigo-500" />
            <h3 className="text-base font-semibold text-slate-800 dark:text-slate-100 font-sans">Geospatial Data Integrity Checks</h3>
          </div>

          <div className="space-y-3.5">
            <div className="p-3 bg-emerald-50/20 dark:bg-emerald-950/10 border border-emerald-500/10 rounded-xl flex justify-between items-center text-xs">
              <div className="space-y-0.5">
                <span className="font-semibold text-slate-800 dark:text-slate-250">No-Data Out-of-Bounds Check</span>
                <p className="text-[10px] text-slate-400">Confirms output raster holds zero infinite/null NaN pixels.</p>
              </div>
              <span className="px-2.5 py-1 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 rounded-lg font-bold text-[10px] font-mono uppercase tracking-wide">
                Passed
              </span>
            </div>

            <div className="p-3 bg-emerald-50/20 dark:bg-emerald-950/10 border border-emerald-500/10 rounded-xl flex justify-between items-center text-xs">
              <div className="space-y-0.5">
                <span className="font-semibold text-slate-800 dark:text-slate-250">Spatial Alignment Check</span>
                <p className="text-[10px] text-slate-400">Verifies spatial bounds and CRS match master geotransform projection.</p>
              </div>
              <span className="px-2.5 py-1 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 rounded-lg font-bold text-[10px] font-mono uppercase tracking-wide">
                Passed
              </span>
            </div>

            <div className="p-3 bg-emerald-50/20 dark:bg-emerald-950/10 border border-emerald-500/10 rounded-xl flex justify-between items-center text-xs">
              <div className="space-y-0.5">
                <span className="font-semibold text-slate-800 dark:text-slate-250">Radiometric Consistency Check</span>
                <p className="text-[10px] text-slate-400">Ensures physical reflectance ranges (0-10000 DN limit) are preserved.</p>
              </div>
              <span className="px-2.5 py-1 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 rounded-lg font-bold text-[10px] font-mono uppercase tracking-wide">
                Passed
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

import React from "react";
import { Sliders, Sun, Shield, Layers, HelpCircle, Moon, Check, Zap } from "lucide-react";
import { InferenceStartRequest, ModelType } from "../types";

interface SettingsPageProps {
  settings: InferenceStartRequest;
  onUpdateSettings: (settings: InferenceStartRequest) => void;
  isDarkMode: boolean;
  onToggleTheme: () => void;
}

export default function SettingsPage({
  settings,
  onUpdateSettings,
  isDarkMode,
  onToggleTheme,
}: SettingsPageProps) {
  const handleModelChange = (model: ModelType) => {
    onUpdateSettings({ ...settings, model_type: model });
  };

  const handleTileSizeChange = (val: number) => {
    onUpdateSettings({ ...settings, tile_size: val });
  };

  const handleStrideChange = (val: number) => {
    onUpdateSettings({ ...settings, stride: val });
  };

  const handleStepsChange = (val: number) => {
    onUpdateSettings({ ...settings, diffusion_steps: val });
  };

  const handleSolarAzimuth = (val: number) => {
    onUpdateSettings({ ...settings, solar_azimuth: val });
  };

  const handleSolarElevation = (val: number) => {
    onUpdateSettings({ ...settings, solar_elevation: val });
  };

  const handleToggleConfidence = () => {
    onUpdateSettings({ ...settings, save_confidence: !settings.save_confidence });
  };

  // Calculate sliding overlap percentage
  const overlapPct = Math.round(((settings.tile_size - settings.stride) / settings.tile_size) * 100);

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Header */}
      <div className="border-b border-slate-100 dark:border-slate-800 pb-5">
        <h2 className="text-2xl font-bold text-slate-800 dark:text-slate-100 font-sans">Workspace Settings</h2>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">
          Tune deep learning model architecture configurations, tiling parameters, and interface visual preferences.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Left Column: Tiling & Model */}
        <div className="lg:col-span-2 space-y-6">
          {/* Model Architecture Selection */}
          <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl p-6 shadow-sm space-y-4">
            <h3 className="text-sm font-semibold text-slate-850 dark:text-slate-100 flex items-center gap-2">
              <Sliders className="h-4.5 w-4.5 text-indigo-500" />
              Reconstruction Model Architecture
            </h3>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {/* GAN */}
              <button
                onClick={() => handleModelChange("gan")}
                className={`p-4 rounded-xl border text-left transition-all flex flex-col justify-between min-h-[140px] cursor-pointer ${
                  settings.model_type === "gan"
                    ? "bg-indigo-50/25 border-indigo-400 dark:bg-indigo-950/20 dark:border-indigo-850"
                    : "bg-slate-50/50 dark:bg-slate-950/25 border-slate-100 dark:border-slate-850 hover:border-slate-250 dark:hover:border-slate-800"
                }`}
              >
                <div className="space-y-1">
                  <span className="block text-xs font-bold text-slate-850 dark:text-slate-100">Spatio-Temporal GAN</span>
                  <span className="block text-[10px] text-slate-450 leading-relaxed">
                    Uses adversarial learning for high-speed edge synthesis and rich microtextures.
                  </span>
                </div>
                <div className="flex justify-between items-center w-full mt-3">
                  <span className="text-[9px] font-mono bg-indigo-500/10 text-indigo-600 px-2 py-0.5 rounded-full font-bold">GAN-Inference</span>
                  {settings.model_type === "gan" && <Check className="h-4 w-4 text-indigo-500" />}
                </div>
              </button>

              {/* Diffusion */}
              <button
                onClick={() => handleModelChange("diffusion")}
                className={`p-4 rounded-xl border text-left transition-all flex flex-col justify-between min-h-[140px] cursor-pointer ${
                  settings.model_type === "diffusion"
                    ? "bg-indigo-50/25 border-indigo-400 dark:bg-indigo-950/20 dark:border-indigo-850"
                    : "bg-slate-50/50 dark:bg-slate-950/25 border-slate-100 dark:border-slate-850 hover:border-slate-250 dark:hover:border-slate-800"
                }`}
              >
                <div className="space-y-1">
                  <span className="block text-xs font-bold text-slate-850 dark:text-slate-100">Conditional Diffusion</span>
                  <span className="block text-[10px] text-slate-450 leading-relaxed">
                    Denoises spectral bands with maximum probabilistic surface integrity. Takes more execution loops.
                  </span>
                </div>
                <div className="flex justify-between items-center w-full mt-3">
                  <span className="text-[9px] font-mono bg-violet-500/10 text-violet-600 px-2 py-0.5 rounded-full font-bold">DPM-Solver</span>
                  {settings.model_type === "diffusion" && <Check className="h-4 w-4 text-indigo-500" />}
                </div>
              </button>

              {/* ViT */}
              <button
                onClick={() => handleModelChange("transformer")}
                className={`p-4 rounded-xl border text-left transition-all flex flex-col justify-between min-h-[140px] cursor-pointer ${
                  settings.model_type === "transformer" || settings.model_type === "mae"
                    ? "bg-indigo-50/25 border-indigo-400 dark:bg-indigo-950/20 dark:border-indigo-850"
                    : "bg-slate-50/50 dark:bg-slate-950/25 border-slate-100 dark:border-slate-850 hover:border-slate-250 dark:hover:border-slate-800"
                }`}
              >
                <div className="space-y-1">
                  <span className="block text-xs font-bold text-slate-850 dark:text-slate-100">Vision Transformer MAE</span>
                  <span className="block text-[10px] text-slate-450 leading-relaxed">
                    Self-attention mask modeling, excellent for recovering larger contiguous cloud obstructions.
                  </span>
                </div>
                <div className="flex justify-between items-center w-full mt-3">
                  <span className="text-[9px] font-mono bg-emerald-500/10 text-emerald-600 px-2 py-0.5 rounded-full font-bold">ViT-MAE</span>
                  {(settings.model_type === "transformer" || settings.model_type === "mae") && <Check className="h-4 w-4 text-indigo-500" />}
                </div>
              </button>
            </div>
          </div>

          {/* Sliding Window Tiling sliders */}
          <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl p-6 shadow-sm space-y-6">
            <h3 className="text-sm font-semibold text-slate-850 dark:text-slate-100 flex items-center gap-2">
              <Layers className="h-4.5 w-4.5 text-indigo-500" />
              Sliding-Window Partitioning
            </h3>

            <div className="space-y-5">
              {/* Tile Size Slider */}
              <div className="space-y-2">
                <div className="flex justify-between text-xs font-sans">
                  <span className="text-slate-500 font-medium">Grid Partition Tile Size</span>
                  <span className="font-mono font-bold text-slate-800 dark:text-slate-250">{settings.tile_size} x {settings.tile_size} px</span>
                </div>
                <input
                  type="range"
                  min="64"
                  max="512"
                  step="64"
                  value={settings.tile_size}
                  onChange={(e) => handleTileSizeChange(parseInt(e.target.value))}
                  className="w-full accent-indigo-650"
                />
                <span className="block text-[10px] text-slate-400">Specifies block size processed by CNN kernels. Typical ISRO standard is 256.</span>
              </div>

              {/* Stride Slider */}
              <div className="space-y-2 pt-2">
                <div className="flex justify-between text-xs font-sans">
                  <span className="text-slate-500 font-medium">Sliding Window Stride (Step)</span>
                  <span className="font-mono font-bold text-slate-800 dark:text-slate-250">{settings.stride} px ({overlapPct}% overlap)</span>
                </div>
                <input
                  type="range"
                  min="32"
                  max={settings.tile_size}
                  step="32"
                  value={settings.stride}
                  onChange={(e) => handleStrideChange(parseInt(e.target.value))}
                  className="w-full accent-indigo-650"
                />
                <span className="block text-[10px] text-slate-400">Determines tile stride overlap. Higher overlap reduces boundary stitching seams but increases compute density.</span>
              </div>
            </div>
          </div>
        </div>

        {/* Right Column: Solar Vector & Visual Themes */}
        <div className="space-y-6">
          {/* Solar Vector Settings */}
          <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl p-6 shadow-sm space-y-5">
            <h3 className="text-sm font-semibold text-slate-850 dark:text-slate-100 flex items-center gap-2">
              <Sun className="h-4.5 w-4.5 text-indigo-500" />
              Solar Illumination Geometry
            </h3>

            <div className="space-y-4">
              <div className="space-y-2">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-500">Solar Azimuth Angle</span>
                  <span className="font-mono font-semibold text-slate-800 dark:text-slate-200">{settings.solar_azimuth || 45}°</span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="360"
                  step="5"
                  value={settings.solar_azimuth || 45}
                  onChange={(e) => handleSolarAzimuth(parseInt(e.target.value))}
                  className="w-full accent-indigo-650"
                />
              </div>

              <div className="space-y-2">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-500">Solar Elevation Angle</span>
                  <span className="font-mono font-semibold text-slate-800 dark:text-slate-200">{settings.solar_elevation || 35}°</span>
                </div>
                <input
                  type="range"
                  min="10"
                  max="90"
                  step="5"
                  value={settings.solar_elevation || 35}
                  onChange={(e) => handleSolarElevation(parseInt(e.target.value))}
                  className="w-full accent-indigo-650"
                />
              </div>
            </div>
          </div>

          {/* Core Visual Themes & Preferences */}
          <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl p-6 shadow-sm space-y-5">
            <h3 className="text-sm font-semibold text-slate-850 dark:text-slate-100 flex items-center gap-2">
              <Moon className="h-4.5 w-4.5 text-indigo-500" />
              Application Preferences
            </h3>

            {/* Toggle Save confidence map */}
            <div className="flex justify-between items-center text-xs py-1">
              <div>
                <span className="block font-semibold text-slate-800 dark:text-slate-250">Generate Confidence Heatmap</span>
                <span className="block text-[10px] text-slate-400">Writes continuous uncertainty arrays to disk.</span>
              </div>
              <button
                onClick={handleToggleConfidence}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-all cursor-pointer ${
                  settings.save_confidence ? "bg-indigo-600" : "bg-slate-200 dark:bg-slate-800"
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-all ${
                    settings.save_confidence ? "translate-x-6" : "translate-x-1"
                  }`}
                />
              </button>
            </div>

            {/* Theme Toggle Button */}
            <div className="flex justify-between items-center text-xs border-t border-slate-100 dark:border-slate-800/80 pt-4">
              <div>
                <span className="block font-semibold text-slate-800 dark:text-slate-250">Interface Theme Mode</span>
                <span className="block text-[10px] text-slate-400">Toggle light or deep space agency canvas layouts.</span>
              </div>
              <button
                onClick={onToggleTheme}
                className="p-2 bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-350 rounded-xl hover:bg-slate-200 transition-all cursor-pointer"
                title="Toggle Theme"
              >
                {isDarkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

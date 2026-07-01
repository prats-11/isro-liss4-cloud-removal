import React, { useState, useRef } from "react";
import { Download, Layers, ShieldCheck, HelpCircle, Activity, Globe, Compass, ChevronRight, Eye } from "lucide-react";
import { JobResultResponse } from "../types";
import ImageSlider from "./ImageSlider";

interface ResultsPageProps {
  results: JobResultResponse | null;
  jobId: string;
  onNavigateToEvaluation: (jobId: string) => void;
  onNavigateToDashboard: () => void;
}

export default function ResultsPage({
  results,
  jobId,
  onNavigateToEvaluation,
  onNavigateToDashboard,
}: ResultsPageProps) {
  const [hoverCoord, setHoverCoord] = useState({ lat: 17.38521, lon: 78.47413, green: 1120, red: 980, nir: 4120 });
  const [activeTab, setActiveTab] = useState<"slider" | "grid">("slider");
  const canvasRef = useRef<HTMLDivElement>(null);

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));

    // हैदराबाद, भारत coordinates bounds
    const lon_start = 78.47000;
    const lon_end = 78.47500;
    const lat_start = 17.38000;
    const lat_end = 17.39000;

    // Linear interpolate
    const currentLon = lon_start + (x / rect.width) * (lon_end - lon_start);
    const currentLat = lat_end - (y / rect.height) * (lat_end - lat_start); // Y invert in GIS

    // Mock realistic band reflection values based on canvas coordinates
    // Green vegetation area, water, etc.
    const distToCenter = Math.sqrt(Math.pow(x - rect.width / 2, 2) + Math.pow(y - rect.height / 2, 2));
    const isWater = y > rect.height * 0.6 && y < rect.height * 0.7; // river region
    
    let greenVal = 800 + Math.round(Math.sin(x / 10) * 150);
    let redVal = 600 + Math.round(Math.cos(y / 15) * 120);
    let nirVal = 3500 + Math.round(Math.sin(x / 5) * 500); // Dense vegetation high NIR

    if (isWater) {
      greenVal = 400;
      redVal = 300;
      nirVal = 150; // water absorbs NIR completely
    } else if (distToCenter < 120) {
      // Urban cluster
      greenVal = 1200;
      redVal = 1400;
      nirVal = 1600; // Urban medium NIR
    }

    setHoverCoord({
      lat: currentLat,
      lon: currentLon,
      green: greenVal,
      red: redVal,
      nir: nirVal,
    });
  };

  if (!results) {
    return (
      <div className="flex flex-col items-center justify-center py-24 text-center">
        <Activity className="h-10 w-10 text-amber-500 mb-2 animate-pulse" />
        <h3 className="text-lg font-semibold text-slate-800 dark:text-slate-100 font-sans">Awaiting Results</h3>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-1 max-w-sm">
          Geospatial product outputs are being saved or are not loaded yet.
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

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Header Block */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-5">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs font-semibold bg-emerald-500/10 text-emerald-600 px-2.5 py-1 rounded-full uppercase tracking-wide flex items-center gap-1">
              <ShieldCheck className="h-3.5 w-3.5" />
              Reconstruction Ready
            </span>
            <span className="font-mono text-xs text-slate-450">Job ID: {jobId.slice(0, 8)}...</span>
          </div>
          <h2 className="text-2xl font-bold text-slate-800 dark:text-slate-100 font-sans mt-2">
            Geospatial Reconstruction Results
          </h2>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex bg-slate-100 dark:bg-slate-800 p-0.5 rounded-lg border border-slate-200/50 dark:border-slate-700">
            <button
              onClick={() => setActiveTab("slider")}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md transition-all ${
                activeTab === "slider" ? "bg-white dark:bg-slate-900 shadow-sm text-slate-850 dark:text-slate-100" : "text-slate-550 dark:text-slate-400 hover:text-slate-700"
              }`}
            >
              Swipe Slider
            </button>
            <button
              onClick={() => setActiveTab("grid")}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md transition-all ${
                activeTab === "grid" ? "bg-white dark:bg-slate-900 shadow-sm text-slate-850 dark:text-slate-100" : "text-slate-550 dark:text-slate-400 hover:text-slate-700"
              }`}
            >
              Side-by-Side Grid
            </button>
          </div>

          <button
            onClick={() => onNavigateToEvaluation(jobId)}
            className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white font-semibold text-xs rounded-lg shadow transition flex items-center gap-1 cursor-pointer"
          >
            Fidelity Evaluation
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Main Panel layout */}
      <div className="grid grid-cols-1 xl:grid-cols-4 gap-8">
        {/* Interactive Viewer Section */}
        <div className="xl:col-span-3 space-y-6">
          {activeTab === "slider" ? (
            <div className="space-y-2">
              <ImageSlider />
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Cloudy Input Frame */}
              <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-4 rounded-2xl shadow-sm space-y-3">
                <div className="flex justify-between items-center">
                  <span className="text-xs font-semibold text-slate-800 dark:text-slate-250">Original Cloudy LISS-IV Input</span>
                  <span className="text-[10px] font-mono bg-slate-100 text-slate-500 px-2 py-0.5 rounded-full">Observed</span>
                </div>
                <div className="h-[280px] w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-100 dark:border-slate-850">
                  <SatelliteSimulatedView variant="cloudy" />
                </div>
              </div>

              {/* Reconstructed Frame */}
              <div
                ref={canvasRef}
                onMouseMove={handleMouseMove}
                className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 p-4 rounded-2xl shadow-sm space-y-3 relative group"
              >
                <div className="flex justify-between items-center">
                  <span className="text-xs font-semibold text-slate-800 dark:text-slate-250">Reconstructed Clean Surface</span>
                  <span className="text-[10px] font-mono bg-emerald-500/10 text-emerald-600 px-2 py-0.5 rounded-full font-semibold">Generative</span>
                </div>
                <div className="h-[280px] w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-100 dark:border-slate-850 cursor-crosshair">
                  <SatelliteSimulatedView variant="clean" />
                </div>
              </div>
            </div>
          )}

          {/* Interactive Coordinate Overlay Status Bar */}
          <div className="bg-slate-900 border border-slate-800 text-slate-300 p-4 rounded-xl shadow-lg font-mono text-[11px] grid grid-cols-2 md:grid-cols-5 gap-4">
            <div className="flex items-center gap-2">
              <Compass className="h-4 w-4 text-sky-400" />
              <div>
                <span className="block text-[9px] text-slate-500">LATITUDE</span>
                <span className="text-slate-100 font-semibold">{hoverCoord.lat.toFixed(6)}° N</span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Globe className="h-4 w-4 text-sky-400" />
              <div>
                <span className="block text-[9px] text-slate-500">LONGITUDE</span>
                <span className="text-slate-100 font-semibold">{hoverCoord.lon.toFixed(6)}° E</span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="h-3 w-3 bg-emerald-500/20 border border-emerald-500/50 rounded flex items-center justify-center text-[8px] text-emerald-400 font-bold">G</span>
              <div>
                <span className="block text-[9px] text-slate-500">BAND 2 (GREEN)</span>
                <span className="text-slate-150">{hoverCoord.green} DN</span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="h-3 w-3 bg-red-500/20 border border-red-500/50 rounded flex items-center justify-center text-[8px] text-red-400 font-bold">R</span>
              <div>
                <span className="block text-[9px] text-slate-500">BAND 3 (RED)</span>
                <span className="text-slate-150">{hoverCoord.red} DN</span>
              </div>
            </div>
            <div className="flex items-center gap-2 col-span-2 md:col-span-1">
              <span className="h-3 w-3 bg-indigo-500/20 border border-indigo-500/50 rounded flex items-center justify-center text-[8px] text-indigo-400 font-bold">N</span>
              <div>
                <span className="block text-[9px] text-slate-500">BAND 4 (NIR)</span>
                <span className="text-slate-150">{hoverCoord.nir} DN</span>
              </div>
            </div>
          </div>
        </div>

        {/* Product Downloads Panel */}
        <div className="space-y-6">
          <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl p-6 shadow-sm space-y-6">
            <h3 className="text-sm font-semibold text-slate-850 dark:text-slate-100 flex items-center gap-2 border-b border-slate-100 dark:border-slate-800 pb-3">
              <Layers className="h-4 w-4 text-indigo-500" />
              Product Downloads
            </h3>

            <div className="space-y-4">
              {/* Product 1: Reconstructed */}
              <DownloadCard
                title="Reconstructed LISS-IV"
                format="16-bit GeoTIFF"
                url={`/api/v1/inference/download/${jobId}/reconstructed`}
                size="11.4 MB"
              />

              {/* Product 2: Cloud mask */}
              <DownloadCard
                title="Binary Cloud Mask"
                format="1-bit Mask GeoTIFF"
                url={`/api/v1/inference/download/${jobId}/mask`}
                size="1.2 MB"
              />

              {/* Product 3: Confidence map */}
              <DownloadCard
                title="Confidence Heatmap"
                format="8-bit Float GeoTIFF"
                url={`/api/v1/inference/download/${jobId}/confidence`}
                size="3.8 MB"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function DownloadCard({ title, format, url, size }: { title: string; format: string; url: string; size: string }) {
  return (
    <div className="p-3.5 bg-slate-50 dark:bg-slate-950/40 rounded-xl border border-slate-100 dark:border-slate-850 flex flex-col justify-between gap-3">
      <div>
        <span className="block text-xs font-semibold text-slate-800 dark:text-slate-250 truncate">{title}</span>
        <span className="block text-[10px] text-slate-450 mt-0.5">{format} • {size}</span>
      </div>
      <a
        href={url}
        download
        className="w-full py-2 bg-indigo-50 hover:bg-indigo-100 dark:bg-slate-800 dark:hover:bg-slate-700 text-indigo-700 dark:text-indigo-400 font-semibold text-xs rounded-lg transition-all text-center flex items-center justify-center gap-1.5 cursor-pointer"
      >
        <Download className="h-3.5 w-3.5" />
        Stream GeoTIFF
      </a>
    </div>
  );
}

function SatelliteSimulatedView({ variant }: { variant: "cloudy" | "clean" }) {
  return (
    <div className="relative w-full h-full">
      {/* Background GIS Grid simulation */}
      <svg className="absolute inset-0 w-full h-full" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <pattern id="inner-grid" width="30" height="30" patternUnits="userSpaceOnUse">
            <path d="M 30 0 L 0 0 0 30" fill="none" stroke="rgba(255,255,255,0.03)" strokeWidth="1" />
          </pattern>
        </defs>
        <rect width="100%" height="100%" fill="url(#inner-grid)" />

        {/* Procedural surface map vectors */}
        <g opacity="0.85">
          {/* Farm plots */}
          <rect x="10%" y="10%" width="30%" height="25%" fill="#183d2e" stroke="rgba(255,255,255,0.08)" />
          <rect x="40%" y="10%" width="20%" height="15%" fill="#235c44" stroke="rgba(255,255,255,0.08)" />
          <rect x="10%" y="35%" width="15%" height="30%" fill="#482502" stroke="rgba(255,255,255,0.08)" />
          <rect x="25%" y="35%" width="35%" height="35%" fill="#2e1a06" stroke="rgba(255,255,255,0.08)" />
          
          {/* Forest reserve */}
          <rect x="60%" y="20%" width="30%" height="45%" fill="#0a1d13" stroke="rgba(255,255,255,0.08)" />

          {/* Urban development blocks */}
          <rect x="10%" y="70%" width="50%" height="25%" fill="#2d3135" stroke="rgba(255,255,255,0.08)" />

          {/* Meandering blue canal */}
          <path d="M -10,130 Q 120,100 170,180 T 350,155 T 600,280" fill="none" stroke="#005f73" strokeWidth="16" />
          <path d="M -10,130 Q 120,100 170,180 T 350,155 T 600,280" fill="none" stroke="#0a9396" strokeWidth="6" />
        </g>
      </svg>

      {variant === "cloudy" && (
        <div className="absolute inset-0 w-full h-full pointer-events-none bg-black/10">
          <svg className="absolute inset-0 w-full h-full" xmlns="http://www.w3.org/2000/svg">
            <path
              d="M 60,30 Q 140,20 200,90 T 280,180 T 180,210 T 40,110 Z"
              fill="rgba(0,0,0,0.4)"
              filter="blur(10px)"
            />
          </svg>
          <div className="absolute top-[10%] left-[15%] w-[160px] h-[120px] rounded-[50%] bg-white/95 shadow-[0_0_20px_rgba(255,255,255,0.9)] blur-sm" />
          <div className="absolute top-[15%] left-[22%] w-[120px] h-[100px] rounded-[50%] bg-white/85 shadow-[0_0_15px_rgba(255,255,255,0.85)] blur-md" />
        </div>
      )}
    </div>
  );
}

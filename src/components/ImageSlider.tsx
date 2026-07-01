import React, { useState, useRef, useEffect } from "react";
import { Eye, EyeOff } from "lucide-react";

interface ImageSliderProps {
  originalName?: string;
  reconstructedName?: string;
  width?: number;
  height?: number;
}

export default function ImageSlider({
  originalName = "Original LISS-IV (Cloudy)",
  reconstructedName = "Reconstructed LISS-IV (Cloud-Free)",
}: ImageSliderProps) {
  const [sliderPosition, setSliderPosition] = useState(50); // percentage
  const [isDragging, setIsDragging] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  const handleMove = (clientX: number) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = clientX - rect.left;
    const position = Math.max(0, Math.min(100, (x / rect.width) * 100));
    setSliderPosition(position);
  };

  const handleTouchMove = (e: TouchEvent) => {
    if (!isDragging) return;
    handleMove(e.touches[0].clientX);
  };

  const handleMouseMove = (e: MouseEvent) => {
    if (!isDragging) return;
    handleMove(e.clientX);
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  useEffect(() => {
    if (isDragging) {
      window.addEventListener("mousemove", handleMouseMove);
      window.addEventListener("mouseup", handleMouseUp);
      window.addEventListener("touchmove", handleTouchMove);
      window.addEventListener("touchend", handleMouseUp);
    }
    return () => {
      window.removeEventListener("mousemove", handleMouseMove);
      window.removeEventListener("mouseup", handleMouseUp);
      window.removeEventListener("touchmove", handleTouchMove);
      window.removeEventListener("touchend", handleMouseUp);
    };
  }, [isDragging]);

  return (
    <div className="flex flex-col gap-4">
      <div
        ref={containerRef}
        className="relative h-[380px] md:h-[480px] w-full rounded-2xl overflow-hidden border border-slate-200 dark:border-slate-800 shadow-xl bg-slate-900 select-none cursor-ew-resize"
        onMouseDown={() => setIsDragging(true)}
        onTouchStart={() => setIsDragging(true)}
      >
        {/* Background Reconstructed (Clean) Image Simulation */}
        <div className="absolute inset-0 w-full h-full">
          <SatelliteSimulation variant="clean" />
          <div className="absolute top-4 right-4 bg-slate-900/85 backdrop-blur border border-slate-700/50 text-white font-mono text-[11px] px-3 py-1.5 rounded-lg shadow-md z-10 flex items-center gap-1.5">
            <Eye className="h-3.5 w-3.5 text-emerald-400" />
            {reconstructedName}
          </div>
        </div>

        {/* Foreground Cloudy Image (Clipped based on sliderPosition) */}
        <div
          className="absolute inset-0 w-full h-full overflow-hidden pointer-events-none transition-all duration-75"
          style={{ width: `${sliderPosition}%` }}
        >
          {/* Inner container must retain full width of parent container to keep coordinate alignment */}
          <div
            className="absolute top-0 left-0 h-full"
            style={{ width: containerRef.current?.getBoundingClientRect().width || 1000 }}
          >
            <SatelliteSimulation variant="cloudy" />
          </div>
          <div className="absolute top-4 left-4 bg-slate-900/85 backdrop-blur border border-slate-700/50 text-white font-mono text-[11px] px-3 py-1.5 rounded-lg shadow-md z-10 flex items-center gap-1.5 whitespace-nowrap">
            <EyeOff className="h-3.5 w-3.5 text-rose-400" />
            {originalName}
          </div>
        </div>

        {/* Drag Handle Bar */}
        <div
          className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_10px_rgba(255,255,255,0.8)] cursor-ew-resize z-20 pointer-events-none"
          style={{ left: `${sliderPosition}%` }}
        >
          <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-8 h-8 rounded-full bg-white dark:bg-slate-950 border-2 border-slate-700 dark:border-slate-200 shadow-lg flex items-center justify-center pointer-events-auto">
            <div className="flex gap-0.5">
              <span className="w-0.5 h-3 bg-slate-400 rounded" />
              <span className="w-0.5 h-3 bg-slate-400 rounded" />
            </div>
          </div>
        </div>

        {/* Informational overlay hint */}
        <div className="absolute bottom-4 left-1/2 -translate-x-1/2 bg-slate-950/70 backdrop-blur-sm text-slate-200 text-[10px] md:text-xs px-4 py-1.5 rounded-full pointer-events-none z-10 text-center select-none shadow">
          Drag slider to inspect surface reconstruction detail
        </div>
      </div>
    </div>
  );
}

/**
 * Procedural CSS + SVG simulation representing high-resolution LISS-IV satellite bands.
 */
function SatelliteSimulation({ variant }: { variant: "cloudy" | "clean" }) {
  return (
    <div className="relative w-full h-full overflow-hidden">
      {/* Base GIS Grid (Topography & River layout) */}
      <svg className="absolute inset-0 w-full h-full" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
            <path d="M 40 0 L 0 0 0 40" fill="none" stroke="rgba(255,255,255,0.03)" strokeWidth="1" />
          </pattern>
        </defs>

        {/* Grid pattern overlay */}
        <rect width="100%" height="100%" fill="url(#grid)" />

        {/* Beautiful high-resolution agricultural plots (ISRO multispectral style) */}
        <g opacity="0.85">
          {/* Green vegetation plots */}
          <rect x="5%" y="10%" width="20%" height="15%" fill="#1b4332" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
          <rect x="25%" y="10%" width="15%" height="10%" fill="#2d6a4f" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
          <rect x="5%" y="25%" width="12%" height="18%" fill="#081c15" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
          
          {/* Harvested fields / Soil plots (Reddish-brown NIR indices) */}
          <rect x="17%" y="25%" width="23%" height="25%" fill="#3f2305" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
          <rect x="40%" y="10%" width="18%" height="30%" fill="#582f0e" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
          <rect x="58%" y="15%" width="22%" height="15%" fill="#7f4f24" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
          
          {/* Dense rainforest (Deep emerald bands) */}
          <rect x="58%" y="30%" width="37%" height="30%" fill="#143621" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
          <rect x="40%" y="40%" width="18%" height="20%" fill="#2a4d33" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />

          {/* Urban Grid patterns (gray) */}
          <rect x="5%" y="60%" width="25%" height="25%" fill="#212529" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
          <rect x="30%" y="60%" width="15%" height="15%" fill="#343a40" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />

          {/* River line (Meandering, deep navy blue) */}
          <path
            d="M -20,200 Q 150,150 220,280 T 450,220 T 700,450 T 1100,400"
            fill="none"
            stroke="#0a3c5c"
            strokeWidth="24"
            strokeLinecap="round"
          />
          <path
            d="M -20,200 Q 150,150 220,280 T 450,220 T 700,450 T 1100,400"
            fill="none"
            stroke="#0077b6"
            strokeWidth="12"
            strokeLinecap="round"
          />
        </g>

        {/* GIS Coordinates indicators */}
        <text x="2%" y="98%" fill="rgba(255,255,255,0.4)" fontSize="9" fontFamily="monospace">78°28'12.4"E 17°24'05.1"N</text>
        <text x="98%" y="98%" textAnchor="end" fill="rgba(255,255,255,0.4)" fontSize="9" fontFamily="monospace">LISS-IV Res: 5.8m</text>
      </svg>

      {/* Cloud & Shadow Overlay (Only if Variant is Cloudy) */}
      {variant === "cloudy" && (
        <div className="absolute inset-0 w-full h-full pointer-events-none">
          {/* Vector Cloud Shadow Overlay (Faded dark patches matched to projection angles) */}
          <svg className="absolute inset-0 w-full h-full" xmlns="http://www.w3.org/2000/svg">
            {/* Thick Cloud Shadow */}
            <path
              d="M 120,40 Q 220,30 310,120 T 420,260 T 250,300 T 90,140 Z"
              fill="rgba(0,0,0,0.45)"
              filter="blur(15px)"
            />
            {/* Secondary cloud shadow */}
            <path
              d="M 600,120 Q 700,150 780,220 T 680,340 T 520,220 Z"
              fill="rgba(0,0,0,0.4)"
              filter="blur(12px)"
            />
          </svg>

          {/* Real Cloud Cover Layer (Soft white cumulus clouds) */}
          <div
            className="absolute top-[3%] left-[12%] w-[250px] h-[190px] rounded-[50%] bg-white/95 shadow-[0_0_40px_rgba(255,255,255,0.95)] blur-md filter"
            style={{ transform: "rotate(15deg)" }}
          />
          <div
            className="absolute top-[8%] left-[20%] w-[180px] h-[160px] rounded-[50%] bg-white/90 shadow-[0_0_35px_rgba(255,255,255,0.9)] blur-lg filter"
          />
          <div
            className="absolute top-[18%] left-[26%] w-[210px] h-[150px] rounded-[50%] bg-white/92 shadow-[0_0_35px_rgba(255,255,255,0.95)] blur-md filter"
            style={{ transform: "rotate(-10deg)" }}
          />

          {/* Secondary smaller cloud */}
          <div
            className="absolute top-[18%] left-[58%] w-[180px] h-[120px] rounded-[50%] bg-white/85 shadow-[0_0_30px_rgba(255,255,255,0.9)] blur-md filter"
            style={{ transform: "rotate(30deg)" }}
          />
          <div
            className="absolute top-[22%] left-[64%] w-[140px] h-[100px] rounded-[50%] bg-white/80 shadow-[0_0_25px_rgba(255,255,255,0.85)] blur-lg filter"
          />
        </div>
      )}
    </div>
  );
}

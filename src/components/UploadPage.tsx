import React, { useRef, useState } from "react";
import { Upload, FileCheck, CheckCircle2, ChevronRight, Play, Server, Layers, Globe, HelpCircle, RefreshCw } from "lucide-react";
import { UploadResponse } from "../types";

interface UploadPageProps {
  onFileUpload: (category: string, file: File) => Promise<void>;
  uploadedFiles: Record<string, UploadResponse | null>;
  onSetupDemo: () => Promise<void>;
  isDemoLoading: boolean;
  onNavigateToInference: () => void;
}

interface UploadCardProps {
  title: string;
  category: string;
  description: string;
  required?: boolean;
  uploadedFile: UploadResponse | null;
  onUpload: (category: string, file: File) => Promise<void>;
}

export default function UploadPage({
  onFileUpload,
  uploadedFiles,
  onSetupDemo,
  isDemoLoading,
  onNavigateToInference,
}: UploadPageProps) {
  const hasRequiredLiss4 = !!uploadedFiles["liss4"];

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Page Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-5">
        <div>
          <h2 className="text-2xl font-bold text-slate-800 dark:text-slate-100 font-sans">Geospatial Scene Ingestion</h2>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">
            Ingest primary LISS-IV imagery along with co-registered auxiliary layers to configure the generative model workspace.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            id="btn-trigger-demo-upload"
            onClick={onSetupDemo}
            disabled={isDemoLoading}
            className="px-4 py-2 bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 font-medium text-xs rounded-lg transition-all flex items-center gap-1.5 cursor-pointer"
          >
            {isDemoLoading ? "Generating Workspace..." : "Initialize Sandbox Workspace"}
          </button>
          <button
            onClick={onNavigateToInference}
            disabled={!hasRequiredLiss4}
            className="px-5 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-200 dark:disabled:bg-slate-800 text-white font-semibold text-xs rounded-lg shadow-md transition-all flex items-center gap-1 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50"
          >
            Configure Model Execution
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Grid of upload categories */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-8">
        <div className="xl:col-span-2 space-y-6">
          <UploadCard
            title="Master LISS-IV Scene"
            category="liss4"
            description="Standard 5.8m multispectral GeoTIFF image (Bands: Green, Red, NIR) containing cloud and shadow cover."
            required
            uploadedFile={uploadedFiles["liss4"]}
            onUpload={onFileUpload}
          />

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <UploadCard
              title="Auxiliary Sentinel-1 SAR"
              category="sentinel1"
              description="Co-registered dual-polarization (VV/VH) radar raster to guide model through optical clouds."
              uploadedFile={uploadedFiles["sentinel1"]}
              onUpload={onFileUpload}
            />

            <UploadCard
              title="Auxiliary Sentinel-2 Optical"
              category="sentinel2"
              description="Co-registered multi-spectral optical imagery for spectral integrity preservation."
              uploadedFile={uploadedFiles["sentinel2"]}
              onUpload={onFileUpload}
            />

            <UploadCard
              title="Digital Elevation Model (DEM)"
              category="dem"
              description="Elevation raster mapping local terrain. Useful for correcting topographically projected shadow paths."
              uploadedFile={uploadedFiles["dem"]}
              onUpload={onFileUpload}
            />

            <UploadCard
              title="Historical Clear-Sky LISS-IV"
              category="temporal"
              description="Cloud-free reference scene captured on a different date over the exact same spatial bounding box."
              uploadedFile={uploadedFiles["temporal"]}
              onUpload={onFileUpload}
            />
          </div>
        </div>

        {/* Right column: Selected file geospatial metadata panel */}
        <div className="space-y-6">
          <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl p-6 shadow-sm sticky top-6">
            <h3 className="text-base font-semibold text-slate-800 dark:text-slate-100 mb-4 flex items-center gap-2">
              <Layers className="h-4 w-4 text-indigo-500" />
              GIS Inspector Panel
            </h3>

            {!hasRequiredLiss4 ? (
              <div className="py-12 text-center text-slate-400 dark:text-slate-500 text-xs font-mono border border-dashed border-slate-200 dark:border-slate-800 rounded-xl bg-slate-50/50 dark:bg-slate-950/20">
                Awaiting Master LISS-IV raster...
                <br />
                Upload a GeoTIFF to inspect geographical meta.
              </div>
            ) : (
              <div className="space-y-6">
                {/* LISS-IV Spatial Info */}
                <div className="p-4 bg-indigo-50/30 dark:bg-indigo-950/10 border border-indigo-100/30 rounded-xl space-y-3">
                  <div className="flex justify-between items-center">
                    <span className="text-xs font-semibold text-indigo-800 dark:text-indigo-300">LISS-IV Metadata</span>
                    <span className="text-[10px] bg-indigo-500/10 text-indigo-600 px-2 py-0.5 rounded-full font-semibold">Active</span>
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-[11px] font-mono text-slate-600 dark:text-slate-400">
                    <div>
                      <span className="block text-[10px] text-slate-400">Dimensions</span>
                      <span className="font-semibold text-slate-800 dark:text-slate-200">
                        {uploadedFiles["liss4"]?.spatial_metadata?.width} x {uploadedFiles["liss4"]?.spatial_metadata?.height} px
                      </span>
                    </div>
                    <div>
                      <span className="block text-[10px] text-slate-400">Channels</span>
                      <span className="font-semibold text-slate-800 dark:text-slate-200">
                        {uploadedFiles["liss4"]?.spatial_metadata?.bands} Multispectral
                      </span>
                    </div>
                    <div>
                      <span className="block text-[10px] text-slate-400">Numeric Format</span>
                      <span className="font-semibold text-slate-800 dark:text-slate-200 uppercase">
                        {uploadedFiles["liss4"]?.spatial_metadata?.data_type}
                      </span>
                    </div>
                    <div>
                      <span className="block text-[10px] text-slate-400">File Size</span>
                      <span className="font-semibold text-slate-800 dark:text-slate-200">
                        {uploadedFiles["liss4"]?.file_size_bytes
                          ? `${(uploadedFiles["liss4"]!.file_size_bytes / (1024 * 1024)).toFixed(2)} MB`
                          : "N/A"}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Projection / CRS */}
                <div className="space-y-1">
                  <span className="text-[11px] text-slate-400 font-mono uppercase">Geodetic Reference</span>
                  <div className="p-3 bg-slate-50 dark:bg-slate-950/50 rounded-lg border border-slate-100 dark:border-slate-850 flex items-center gap-2">
                    <Globe className="h-4 w-4 text-emerald-500 flex-shrink-0" />
                    <span className="text-xs font-mono font-semibold text-slate-700 dark:text-slate-300 truncate" title={uploadedFiles["liss4"]?.spatial_metadata?.crs}>
                      {uploadedFiles["liss4"]?.spatial_metadata?.crs}
                    </span>
                  </div>
                </div>

                {/* Bounds Extents */}
                {uploadedFiles["liss4"]?.spatial_metadata?.bounds && (
                  <div className="space-y-2">
                    <span className="text-[11px] text-slate-400 font-mono uppercase">Bounding Box Extents</span>
                    <div className="grid grid-cols-2 gap-2 text-[10px] font-mono text-slate-500 bg-slate-50 dark:bg-slate-950/50 p-3 rounded-lg border border-slate-100 dark:border-slate-850">
                      <div>
                        <span className="text-slate-400">North:</span>{" "}
                        <span className="font-semibold text-slate-700 dark:text-slate-300">
                          {uploadedFiles["liss4"]?.spatial_metadata?.bounds.top.toFixed(5)}°
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-400">South:</span>{" "}
                        <span className="font-semibold text-slate-700 dark:text-slate-300">
                          {uploadedFiles["liss4"]?.spatial_metadata?.bounds.bottom.toFixed(5)}°
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-400">West:</span>{" "}
                        <span className="font-semibold text-slate-700 dark:text-slate-300">
                          {uploadedFiles["liss4"]?.spatial_metadata?.bounds.left.toFixed(5)}°
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-400">East:</span>{" "}
                        <span className="font-semibold text-slate-700 dark:text-slate-300">
                          {uploadedFiles["liss4"]?.spatial_metadata?.bounds.right.toFixed(5)}°
                        </span>
                      </div>
                    </div>
                  </div>
                )}

                {/* Rest of active uploaded files list */}
                <div className="space-y-2 pt-2 border-t border-slate-100 dark:border-slate-800">
                  <span className="text-[11px] text-slate-400 font-mono uppercase">Configured Auxiliary Layers</span>
                  <div className="space-y-1.5 text-xs text-slate-600 dark:text-slate-400">
                    {["sentinel1", "sentinel2", "dem", "temporal"].map((cat) => (
                      <div key={cat} className="flex justify-between items-center">
                        <span className="capitalize">{cat === "sentinel1" ? "Sentinel-1" : cat === "sentinel2" ? "Sentinel-2" : cat === "dem" ? "DEM" : "Temporal Ref"}</span>
                        {uploadedFiles[cat] ? (
                          <span className="text-emerald-500 font-semibold flex items-center gap-1 text-[11px]">
                            <CheckCircle2 className="h-3 w-3" /> Co-aligned
                          </span>
                        ) : (
                          <span className="text-slate-400 text-[11px]">Not Loaded</span>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function UploadCard({
  title,
  category,
  description,
  required = false,
  uploadedFile,
  onUpload,
}: UploadCardProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [isUploading, setIsUploading] = useState(false);

  const handleFile = async (file: File) => {
    if (!file) return;
    setIsUploading(true);
    try {
      await onUpload(category, file);
    } catch (e) {
      // handled by caller
    } finally {
      setIsUploading(false);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  };

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-100 dark:border-slate-800/80 rounded-2xl p-6 shadow-sm space-y-4">
      <div className="flex justify-between items-start">
        <div>
          <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-1.5">
            {title}
            {required && (
              <span className="text-[10px] bg-rose-500/10 text-rose-500 px-1.5 py-0.5 rounded font-semibold font-mono uppercase">
                Required
              </span>
            )}
          </h3>
          <p className="text-xs text-slate-450 dark:text-slate-400 mt-1 leading-relaxed max-w-xl">
            {description}
          </p>
        </div>
      </div>

      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        className={`border-2 border-dashed rounded-xl p-6 text-center transition-all cursor-pointer flex flex-col items-center justify-center min-h-[140px] select-none ${
          uploadedFile
            ? "bg-emerald-50/10 border-emerald-400/40 hover:bg-emerald-50/20"
            : isDragOver
            ? "bg-indigo-50/10 border-indigo-500"
            : "bg-slate-50/50 dark:bg-slate-950/20 border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700"
        }`}
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileChange}
          accept=".tif,.tiff,.geotiff"
          className="hidden"
        />

        {isUploading ? (
          <div className="space-y-2">
            <RefreshCw className="h-8 w-8 text-indigo-500 animate-spin mx-auto" />
            <span className="block text-xs text-slate-500 font-medium">Validating spatial coordinate bands...</span>
          </div>
        ) : uploadedFile ? (
          <div className="space-y-2 text-center">
            <FileCheck className="h-8 w-8 text-emerald-500 mx-auto" />
            <div>
              <span className="block text-xs font-semibold text-slate-850 dark:text-slate-200 truncate max-w-[280px]">
                {uploadedFile.filename}
              </span>
              <span className="block text-[10px] text-slate-400 font-mono mt-0.5">
                {(uploadedFile.file_size_bytes / (1024 * 1024)).toFixed(2)} MB • Raster verified
              </span>
            </div>
          </div>
        ) : (
          <div className="space-y-2">
            <Upload className="h-8 w-8 text-slate-400 dark:text-slate-600 mx-auto" />
            <div>
              <span className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                Drag & Drop or Click to Upload
              </span>
              <span className="block text-[10px] text-slate-400 mt-1">
                Supports GeoTIFF format (.tif, .tiff)
              </span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}



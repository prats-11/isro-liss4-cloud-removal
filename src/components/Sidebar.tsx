import React from "react";
import { LayoutDashboard, Upload, Loader2, BarChart3, Activity, Settings, Zap } from "lucide-react";

interface SidebarProps {
  currentPage: string;
  onNavigate: (page: string) => void;
  isRunningJob: boolean;
  activeJobId: string | null;
}

export default function Sidebar({ currentPage, onNavigate, isRunningJob, activeJobId }: SidebarProps) {
  const navItems = [
    { id: "dashboard", label: "Dashboard", icon: <LayoutDashboard className="h-4 w-4" /> },
    { id: "upload", label: "Ingest Scene", icon: <Upload className="h-4 w-4" /> },
    {
      id: "processing",
      label: "Inference Logs",
      icon: isRunningJob ? <Loader2 className="h-4 w-4 animate-spin text-indigo-400" /> : <Activity className="h-4 w-4" />,
      badge: isRunningJob ? "Active" : null,
    },
    { id: "results", label: "Reconstructed Scene", icon: <LayersIcon className="h-4 w-4" /> },
    { id: "evaluation", label: "Fidelity Evaluation", icon: <BarChart3 className="h-4 w-4" /> },
    { id: "settings", label: "Workspace Settings", icon: <Settings className="h-4 w-4" /> },
  ];

  const handleNavClick = (id: string) => {
    if (id === "processing" && activeJobId) {
      onNavigate(`processing:${activeJobId}`);
    } else if (id === "results" && activeJobId) {
      onNavigate(`results:${activeJobId}`);
    } else if (id === "evaluation" && activeJobId) {
      onNavigate(`evaluation:${activeJobId}`);
    } else {
      onNavigate(id);
    }
  };

  const currentBasePage = currentPage.split(":")[0];

  return (
    <div className="w-64 bg-slate-950 text-slate-300 border-r border-slate-900 flex flex-col justify-between h-screen sticky top-0">
      {/* Brand Header */}
      <div>
        <div className="p-6 border-b border-slate-900 flex items-center gap-3">
          <div className="h-9 w-9 bg-gradient-to-br from-indigo-500 to-violet-600 rounded-xl flex items-center justify-center text-white font-sans font-bold shadow-lg shadow-indigo-500/20">
            <Zap className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-sm font-extrabold text-white tracking-wider font-sans uppercase">ISRO LISS-IV</h1>
            <span className="text-[10px] text-slate-500 font-mono font-medium">CLOUD REMOVAL V1.0</span>
          </div>
        </div>

        {/* Navigation items */}
        <nav className="p-4 space-y-1.5 pt-6">
          {navItems.map((item) => {
            const isActive = currentBasePage === item.id;
            return (
              <button
                key={item.id}
                onClick={() => handleNavClick(item.id)}
                className={`w-full flex items-center justify-between px-4 py-2.5 rounded-xl text-xs font-semibold font-sans transition-all cursor-pointer ${
                  isActive
                    ? "bg-indigo-600 text-white shadow-lg shadow-indigo-600/15"
                    : "text-slate-400 hover:text-slate-100 hover:bg-slate-900/50"
                }`}
              >
                <div className="flex items-center gap-3">
                  {item.icon}
                  <span>{item.label}</span>
                </div>
                {item.badge && (
                  <span className="text-[9px] bg-indigo-500/20 text-indigo-400 border border-indigo-500/20 px-2 py-0.5 rounded-full font-bold">
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Footer Details */}
      <div className="p-6 border-t border-slate-900">
        <div className="flex items-center gap-2.5 bg-slate-900/40 border border-slate-900 p-3 rounded-xl">
          <div className="h-2.5 w-2.5 rounded-full bg-emerald-500 animate-pulse" />
          <div>
            <span className="block text-[10px] text-slate-500 font-mono font-medium">GIS WORKSPACE</span>
            <span className="block text-[11px] font-sans font-bold text-slate-300">NRSC Hyderabad</span>
          </div>
        </div>
      </div>
    </div>
  );
}

function LayersIcon({ className }: { className?: string }) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      width="24"
      height="24"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
    >
      <path d="m12 3-10 5 10 5 10-5-10-5Z" />
      <path d="m2 17 10 5 10-5" />
      <path d="m2 12 10 5 10-5" />
    </svg>
  );
}

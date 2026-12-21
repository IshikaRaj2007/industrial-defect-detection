
import { useRef, useState } from "react";
import {
  Activity, BrainCircuit, ChartNoAxesCombined, CheckCircle2,
  ChevronDown, CircleHelp, Clock3, Cpu, FileImage, Gauge,
  Layers3, LayoutDashboard, Menu, ScanSearch, Settings,
  ShieldCheck, UploadCloud, X, Zap
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000";

export default function App() {
  const [category, setCategory] = useState("bottle");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const inputRef = useRef(null);

  function selectFile(selected) {
    if (!selected) return;
    if (!selected.type.startsWith("image/")) {
      setError("Please select a valid image file.");
      return;
    }
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  }

  async function inspectImage() {
    if (!file) {
      setError("Upload an image before starting inspection.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("category", category);
    formData.append("file", file);

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Inspection failed.");
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Cannot connect to the backend. Make sure FastAPI is running."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  }

  const heatmap = result?.heatmap
    ? `data:image/png;base64,${result.heatmap}`
    : null;

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-200">
      <div className="flex min-h-screen">

        <aside className="hidden w-64 shrink-0 border-r border-white/[0.07] bg-[#0d1320] p-5 lg:flex lg:flex-col">
          <div className="mb-12 flex items-center gap-3">
            <div className="rounded-xl bg-cyan-400/10 p-2.5 text-cyan-300">
              <ScanSearch size={25} />
            </div>
            <div>
              <h1 className="font-bold tracking-wide text-white">INSPECT<span className="text-cyan-400">AI</span></h1>
              <p className="text-[10px] tracking-[0.2em] text-slate-500">VISION INTELLIGENCE</p>
            </div>
          </div>

          <p className="mb-3 px-3 text-[10px] font-bold tracking-[0.2em] text-slate-500">WORKSPACE</p>

          <nav className="space-y-2">
            <div className="flex items-center gap-3 rounded-xl border border-cyan-400/20 bg-cyan-400/10 px-4 py-3 text-sm font-semibold text-cyan-300">
              <LayoutDashboard size={18} /> Overview
            </div>
            <div className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm text-slate-400">
              <ScanSearch size={18} /> Inspection
            </div>
            <div className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm text-slate-400">
              <ChartNoAxesCombined size={18} /> Analytics
            </div>
            <div className="flex items-center gap-3 rounded-xl px-4 py-3 text-sm text-slate-400">
              <Layers3 size={18} /> Model details
            </div>
          </nav>

          <div className="mt-auto rounded-2xl border border-white/[0.08] bg-white/[0.03] p-4">
            <div className="mb-3 flex items-center gap-2 text-cyan-300">
              <BrainCircuit size={18} />
              <span className="text-xs font-semibold">AI ENGINE</span>
            </div>
            <p className="text-sm font-semibold text-white">PatchCore</p>
            <p className="mt-1 text-xs text-slate-500">Visual anomaly detection</p>
            <div className="mt-4 flex items-center gap-2 text-xs text-emerald-400">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              Local inference engine
            </div>
          </div>
        </aside>

        <main className="min-w-0 flex-1">
          <header className="flex h-20 items-center justify-between border-b border-white/[0.07] px-5 md:px-9">
            <div>
              <p className="text-xs text-slate-500">WORKSPACE / OVERVIEW</p>
              <h2 className="mt-1 text-xl font-semibold text-white">Inspection Studio</h2>
            </div>
            <div className="flex items-center gap-3">
              <span className="hidden rounded-full border border-emerald-400/20 bg-emerald-400/10 px-3 py-1.5 text-xs text-emerald-400 sm:block">
                ● System ready
              </span>
              <div className="rounded-full border border-white/10 bg-white/5 p-2.5 text-slate-400">
                <Settings size={18} />
              </div>
            </div>
          </header>

          <div className="mx-auto max-w-7xl space-y-7 p-5 md:p-9">

            <section className="relative overflow-hidden rounded-3xl border border-cyan-400/15 bg-gradient-to-br from-[#122438] via-[#101b2c] to-[#15152b] p-7 md:p-9">
              <div className="pointer-events-none absolute -right-12 -top-24 h-72 w-72 rounded-full bg-cyan-400/10 blur-3xl" />
              <div className="relative max-w-2xl">
                <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-cyan-300/20 bg-cyan-300/10 px-3 py-1.5 text-xs text-cyan-300">
                  <Zap size={14} /> AI-POWERED QUALITY INSPECTION
                </div>
                <h1 className="text-3xl font-bold leading-tight text-white md:text-4xl">
                  Detect defects.<br />
                  <span className="text-cyan-300">See beyond the surface.</span>
                </h1>
                <p className="mt-4 max-w-xl text-sm leading-6 text-slate-400">
                  Analyse industrial product images using PatchCore-based
                  anomaly detection and visualise suspicious regions through
                  AI-generated heatmaps.
                </p>
              </div>
              <div className="absolute bottom-8 right-10 hidden text-cyan-300/20 md:block">
                <BrainCircuit size={115} strokeWidth={0.8} />
              </div>
            </section>

            <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {[
                { label: "Detection engine", value: "PatchCore", icon: BrainCircuit, color: "text-cyan-300" },
                { label: "Image resolution", value: "256 × 256", icon: FileImage, color: "text-violet-300" },
                { label: "Inference device", value: "CPU", icon: Cpu, color: "text-blue-300" },
                { label: "Inspection mode", value: "On demand", icon: Activity, color: "text-emerald-300" },
              ].map((item) => (
                <div key={item.label} className="rounded-2xl border border-white/[0.07] bg-[#111927] p-5">
                  <item.icon className={item.color} size={20} />
                  <p className="mt-4 text-xs text-slate-500">{item.label}</p>
                  <p className="mt-1 text-lg font-semibold text-white">{item.value}</p>
                </div>
              ))}
            </section>

            <section className="grid gap-6 xl:grid-cols-[0.9fr_1.1fr]">

              <div className="rounded-2xl border border-white/[0.08] bg-[#111927] p-6">
                <div className="mb-6 flex items-center justify-between">
                  <div>
                    <h3 className="font-semibold text-white">New inspection</h3>
                    <p className="mt-1 text-xs text-slate-500">Upload a product image for analysis</p>
                  </div>
                  <UploadCloud className="text-cyan-300" size={23} />
                </div>

                <label className="mb-2 block text-xs font-medium text-slate-400">PRODUCT CATEGORY</label>
                <div className="relative mb-6">
                  <select
                    value={category}
                    onChange={(e) => {
                      setCategory(e.target.value);
                      setResult(null);
                    }}
                    className="w-full appearance-none rounded-xl border border-white/10 bg-[#0b1220] px-4 py-3 text-sm text-white outline-none focus:border-cyan-400"
                  >
                    <option value="bottle">Bottle</option>
                    <option value="metal_nut">Metal nut</option>
                    <option value="tile">Tile</option>
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-4 top-3.5 text-slate-500" size={17} />
                </div>

                <input
                  ref={inputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => selectFile(e.target.files?.[0])}
                />

                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  className="group flex min-h-52 w-full flex-col items-center justify-center rounded-2xl border border-dashed border-cyan-400/30 bg-cyan-400/[0.035] p-5 text-center transition hover:border-cyan-300 hover:bg-cyan-400/[0.08]"
                >
                  {preview ? (
                    <img src={preview} alt="Selected product" className="max-h-44 rounded-xl object-contain" />
                  ) : (
                    <>
                      <div className="mb-4 rounded-2xl bg-cyan-400/10 p-4 text-cyan-300">
                        <UploadCloud size={29} />
                      </div>
                      <p className="text-sm font-semibold text-white">Click to upload product image</p>
                      <p className="mt-2 text-xs text-slate-500">PNG, JPG or JPEG</p>
                    </>
                  )}
                </button>

                {file && (
                  <div className="mt-3 flex items-center justify-between rounded-xl bg-white/[0.04] p-3 text-xs">
                    <span className="truncate text-slate-300">{file.name}</span>
                    <button onClick={() => {
                      setFile(null);
                      setPreview("");
                      setResult(null);
                    }} className="ml-3 text-slate-500 hover:text-red-400">
                      <X size={16} />
                    </button>
                  </div>
                )}

                {error && <p className="mt-4 text-xs text-red-400">{error}</p>}

                <button
                  onClick={inspectImage}
                  disabled={loading || !file}
                  className="mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-400 px-5 py-3.5 text-sm font-bold text-[#07111d] transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {loading ? <Activity size={18} className="animate-pulse" /> : <ScanSearch size={18} />}
                  {loading ? "Analysing image..." : "Run AI inspection"}
                </button>
              </div>

              <div className="rounded-2xl border border-white/[0.08] bg-[#111927] p-6">
                <div className="mb-6 flex items-center justify-between">
                  <div>
                    <h3 className="font-semibold text-white">Visual analysis</h3>
                    <p className="mt-1 text-xs text-slate-500">Original image and anomaly heatmap</p>
                  </div>
                  <span className="rounded-lg bg-white/5 px-3 py-1.5 text-xs text-slate-400">LIVE VIEW</span>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <p className="mb-2 text-xs text-slate-400">Original image</p>
                    <div className="flex h-48 items-center justify-center overflow-hidden rounded-xl border border-white/10 bg-[#080d16]">
                      {preview ? <img src={preview} alt="Original" className="h-full w-full object-contain" /> : <FileImage size={35} className="text-slate-700" />}
                    </div>
                  </div>
                  <div>
                    <p className="mb-2 text-xs text-slate-400">Anomaly heatmap</p>
                    <div className="flex h-48 items-center justify-center overflow-hidden rounded-xl border border-white/10 bg-[#080d16]">
                      {heatmap ? <img src={heatmap} alt="Anomaly heatmap" className="h-full w-full object-contain" /> : <Gauge size={35} className="text-slate-700" />}
                    </div>
                  </div>
                </div>

                {result ? (
                  <div className="mt-5 rounded-xl border border-cyan-400/20 bg-cyan-400/[0.06] p-4">
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-semibold text-white">Inspection completed</span>
                      <CheckCircle2 className="text-emerald-400" size={20} />
                    </div>
                    <p className="mt-3 text-xs text-slate-400">Anomaly score</p>
                    <p className="mt-1 text-2xl font-bold text-cyan-300">{Number(result.anomaly_score).toFixed(4)}</p>
                    <p className="mt-2 text-xs text-slate-400">{result.message || "Analysis completed successfully."}</p>
                  </div>
                ) : (
                  <div className="mt-5 rounded-xl border border-white/[0.06] bg-white/[0.025] p-4 text-center text-xs text-slate-500">
                    Upload an image and run an inspection to view the analysis.
                  </div>
                )}
              </div>
            </section>

            <footer className="flex flex-col justify-between gap-3 border-t border-white/[0.07] py-5 text-xs text-slate-600 sm:flex-row">
              <span>INSPECTAI · Industrial Anomaly Detection Platform</span>
              <span>Powered by PatchCore · PyTorch</span>
            </footer>
          </div>
        </main>
      </div>
    </div>
  );
}

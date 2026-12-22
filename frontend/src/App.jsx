import { useRef, useState } from "react";
import {
  Activity,
  BrainCircuit,
  ChartNoAxesCombined,
  CheckCircle2,
  ChevronDown,
  Cpu,
  FileImage,
  Gauge,
  Layers3,
  LayoutDashboard,
  ScanSearch,
  Settings,
  UploadCloud,
  X,
  Zap,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000";

// Verified evaluation data from the prediction CSV files
const analytics = [
  {
    name: "Bottle",
    total: 83,
    normal: 20,
    defective: 63,
    auroc: 99.76,
    meanNormal: 22.981,
    meanDefective: 40.209,
  },
  {
    name: "Metal Nut",
    total: 115,
    normal: 22,
    defective: 93,
    auroc: 98.09,
    meanNormal: 31.612,
    meanDefective: 41.0,
  },
  {
    name: "Tile",
    total: 117,
    normal: 33,
    defective: 84,
    auroc: 98.27,
    meanNormal: 27.111,
    meanDefective: 39.694,
  },
];

// ANALYTICS PAGE
function AnalyticsPage() {
  const total = analytics.reduce((sum, item) => sum + item.total, 0);
  const normal = analytics.reduce((sum, item) => sum + item.normal, 0);
  const defective = analytics.reduce(
    (sum, item) => sum + item.defective,
    0
  );

  return (
    <div className="mx-auto max-w-7xl space-y-7 p-5 md:p-9">
      <section>
        <p className="text-xs font-semibold tracking-[0.2em] text-cyan-300">
          MODEL PERFORMANCE
        </p>

        <h1 className="mt-2 text-3xl font-bold text-white">
          Analytics overview
        </h1>

        <p className="mt-2 text-sm text-slate-400">
          Evaluation results calculated from the uploaded prediction CSV files.
        </p>
      </section>

      {/* KPI CARDS */}
      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          ["Test images", total, "Across 3 categories"],
          ["Normal images", normal, "Ground-truth label: 0"],
          ["Defective images", defective, "Ground-truth label: 1"],
          ["Best image AUROC", "99.76%", "Bottle category"],
        ].map(([label, value, note]) => (
          <div
            key={label}
            className="rounded-2xl border border-white/[0.07] bg-[#111927] p-5"
          >
            <p className="text-xs text-slate-500">{label}</p>
            <p className="mt-3 text-2xl font-bold text-white">{value}</p>
            <p className="mt-2 text-xs text-slate-500">{note}</p>
          </div>
        ))}
      </section>

      {/* AUROC COMPARISON */}
      <section className="rounded-2xl border border-white/[0.08] bg-[#111927] p-6">
        <div className="mb-6">
          <h2 className="font-semibold text-white">
            Image-level AUROC comparison
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Higher AUROC indicates stronger separation between normal and
            defective images.
          </p>
        </div>

        <div className="space-y-6">
          {analytics.map((item) => (
            <div key={item.name}>
              <div className="mb-2 flex items-center justify-between text-sm">
                <span className="font-medium text-slate-200">
                  {item.name}
                </span>
                <span className="font-semibold tabular-nums text-cyan-300">
                  {item.auroc.toFixed(2)}%
                </span>
              </div>

              <div className="h-3 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-blue-400"
                  style={{ width: `${item.auroc}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* DATASET COMPOSITION AND ANOMALY SCORES */}
      <section className="grid gap-6 xl:grid-cols-2">
        <div className="rounded-2xl border border-white/[0.08] bg-[#111927] p-6">
          <h2 className="font-semibold text-white">Dataset composition</h2>

          <p className="mt-1 text-xs text-slate-500">
            Ground-truth image counts by category
          </p>

          <div className="mt-6 space-y-5">
            {analytics.map((item) => (
              <div key={item.name}>
                <div className="mb-2 flex justify-between text-xs">
                  <span className="text-slate-300">{item.name}</span>
                  <span className="text-slate-500">
                    {item.total} images
                  </span>
                </div>

                <div className="flex h-3 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="bg-cyan-400"
                    style={{
                      width: `${(item.normal / item.total) * 100}%`,
                    }}
                  />

                  <div
                    className="bg-violet-400"
                    style={{
                      width: `${(item.defective / item.total) * 100}%`,
                    }}
                  />
                </div>

                <div className="mt-2 flex gap-4 text-[11px] text-slate-500">
                  <span>
                    <i className="mr-1 inline-block h-2 w-2 rounded-full bg-cyan-400" />
                    Normal {item.normal}
                  </span>

                  <span>
                    <i className="mr-1 inline-block h-2 w-2 rounded-full bg-violet-400" />
                    Defective {item.defective}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-white/[0.08] bg-[#111927] p-6">
          <h2 className="font-semibold text-white">
            Average anomaly scores
          </h2>

          <p className="mt-1 text-xs text-slate-500">
            Mean raw anomaly score, grouped by ground-truth label
          </p>

          <div className="mt-6 space-y-5">
            {analytics.map((item) => {
              const max = Math.max(
                item.meanNormal,
                item.meanDefective
              );

              return (
                <div key={item.name}>
                  <p className="mb-2 text-xs font-medium text-slate-300">
                    {item.name}
                  </p>

                  <div className="grid grid-cols-[74px_1fr_42px] items-center gap-2 text-[11px] text-slate-500">
                    <span>Normal</span>

                    <div className="h-2 rounded-full bg-slate-800">
                      <div
                        className="h-2 rounded-full bg-cyan-400"
                        style={{
                          width: `${(item.meanNormal / max) * 100}%`,
                        }}
                      />
                    </div>

                    <span className="text-right tabular-nums">
                      {item.meanNormal.toFixed(2)}
                    </span>
                  </div>

                  <div className="mt-2 grid grid-cols-[74px_1fr_42px] items-center gap-2 text-[11px] text-slate-500">
                    <span>Defective</span>

                    <div className="h-2 rounded-full bg-slate-800">
                      <div
                        className="h-2 rounded-full bg-violet-400"
                        style={{
                          width: `${(item.meanDefective / max) * 100}%`,
                        }}
                      />
                    </div>

                    <span className="text-right tabular-nums">
                      {item.meanDefective.toFixed(2)}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* EVALUATION TABLE */}
      <section className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#111927]">
        <div className="p-6">
          <h2 className="font-semibold text-white">
            Category evaluation summary
          </h2>

          <p className="mt-1 text-xs text-slate-500">
            Image-level metrics derived from prediction scores and labels.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-white/[0.03] text-xs text-slate-500">
              <tr>
                {[
                  "Category",
                  "Total",
                  "Normal",
                  "Defective",
                  "Image AUROC",
                ].map((heading) => (
                  <th key={heading} className="px-6 py-3 font-medium">
                    {heading}
                  </th>
                ))}
              </tr>
            </thead>

            <tbody>
              {analytics.map((item) => (
                <tr
                  key={item.name}
                  className="border-t border-white/[0.06] text-slate-300"
                >
                  <td className="px-6 py-4 font-medium text-white">
                    {item.name}
                  </td>
                  <td className="px-6 py-4">{item.total}</td>
                  <td className="px-6 py-4">{item.normal}</td>
                  <td className="px-6 py-4">{item.defective}</td>
                  <td className="px-6 py-4 font-semibold text-cyan-300">
                    {item.auroc.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <p className="text-xs leading-5 text-slate-500">
        Note: anomaly scores are raw model scores, not probabilities or
        confidence percentages. Pixel-level AUROC and localization metrics
        are not calculated from these image-level CSV files.
      </p>
    </div>
  );
}

// MODEL DETAILS PAGE
function ModelDetailsPage() {
  const rows = [
    ["Method", "PatchCore"],
    ["Backbone", "Wide ResNet-50-2 (pretrained)"],
    ["Feature layers", "Layer 2 and Layer 3"],
    ["Input resolution", "256 × 256 pixels"],
    ["Embedding dimension", "1,536"],
    ["Inference device", "CPU"],
    ["Dataset categories", "Bottle, Metal Nut, Tile"],
    ["Memory bank sampling", "10% random subset"],
  ];

  return (
    <div className="mx-auto max-w-7xl space-y-7 p-5 md:p-9">
      <section>
        <p className="text-xs font-semibold tracking-[0.2em] text-cyan-300">
          TECHNICAL SPECIFICATION
        </p>

        <h1 className="mt-2 text-3xl font-bold text-white">
          Model details
        </h1>

        <p className="mt-2 text-sm text-slate-400">
          Architecture and implementation configuration used by INSPECTAI.
        </p>
      </section>

      <div className="grid gap-5 md:grid-cols-2">
        <div className="rounded-2xl border border-white/[0.08] bg-[#111927] p-6">
          <BrainCircuit className="text-cyan-300" size={28} />

          <h2 className="mt-4 text-lg font-semibold text-white">
            PatchCore anomaly detection
          </h2>

          <p className="mt-3 text-sm leading-6 text-slate-400">
            PatchCore extracts pretrained CNN features from normal training
            images and compares test-image patch embeddings against a memory
            bank. Large nearest-neighbour distances indicate potentially
            anomalous regions.
          </p>
        </div>

        <div className="rounded-2xl border border-white/[0.08] bg-[#111927] p-6">
          <Layers3 className="text-violet-300" size={28} />

          <h2 className="mt-4 text-lg font-semibold text-white">
            Feature and memory bank
          </h2>

          <p className="mt-3 text-sm leading-6 text-slate-400">
            Features from layer 2 and layer 3 are combined into
            1,536-dimensional patch embeddings. A 10% random subset is
            retained as the memory bank for each category.
          </p>
        </div>
      </div>

      <section className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#111927]">
        <div className="p-6">
          <h2 className="font-semibold text-white">
            Implementation configuration
          </h2>
        </div>

        <div className="divide-y divide-white/[0.06]">
          {rows.map(([key, value]) => (
            <div
              key={key}
              className="flex flex-col gap-1 px-6 py-4 sm:flex-row sm:justify-between"
            >
              <span className="text-xs text-slate-500">{key}</span>
              <span className="text-sm font-medium text-slate-200">
                {value}
              </span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

// MAIN APPLICATION
export default function App() {
  const [activePage, setActivePage] = useState("overview");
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
        {/* SIDEBAR */}
        <aside className="hidden w-64 shrink-0 border-r border-white/[0.07] bg-[#0d1320] p-5 lg:flex lg:flex-col">
          <div className="mb-12 flex items-center gap-3">
            <div className="rounded-xl bg-cyan-400/10 p-2.5 text-cyan-300">
              <ScanSearch size={25} />
            </div>

            <div>
              <h1 className="font-bold tracking-wide text-white">
                INSPECT<span className="text-cyan-400">AI</span>
              </h1>
              <p className="text-[10px] tracking-[0.2em] text-slate-500">
                VISION INTELLIGENCE
              </p>
            </div>
          </div>

          <p className="mb-3 px-3 text-[10px] font-bold tracking-[0.2em] text-slate-500">
            WORKSPACE
          </p>

          <nav className="space-y-2">
            {[
              {
                id: "overview",
                label: "Overview",
                Icon: LayoutDashboard,
              },
              {
                id: "inspection",
                label: "Inspection",
                Icon: ScanSearch,
              },
              {
                id: "analytics",
                label: "Analytics",
                Icon: ChartNoAxesCombined,
              },
              {
                id: "model",
                label: "Model details",
                Icon: Layers3,
              },
            ].map(({ id, label, Icon }) => (
              <button
                key={id}
                onClick={() => setActivePage(id)}
                className={`flex w-full items-center gap-3 rounded-xl px-4 py-3 text-left text-sm transition ${
                  activePage === id
                    ? "border border-cyan-400/20 bg-cyan-400/10 font-semibold text-cyan-300"
                    : "text-slate-400 hover:bg-white/[0.04] hover:text-white"
                }`}
              >
                <Icon size={18} />
                {label}
              </button>
            ))}
          </nav>

          <div className="mt-auto rounded-2xl border border-white/[0.08] bg-white/[0.03] p-4">
            <div className="mb-3 flex items-center gap-2 text-cyan-300">
              <BrainCircuit size={18} />
              <span className="text-xs font-semibold">AI ENGINE</span>
            </div>

            <p className="text-sm font-semibold text-white">PatchCore</p>
            <p className="mt-1 text-xs text-slate-500">
              Visual anomaly detection
            </p>

            <div className="mt-4 flex items-center gap-2 text-xs text-emerald-400">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              Local inference engine
            </div>
          </div>
        </aside>

        {/* MAIN CONTENT */}
        <main className="min-w-0 flex-1">
          <header className="flex h-20 items-center justify-between border-b border-white/[0.07] px-5 md:px-9">
            <div>
              <p className="text-xs text-slate-500">
                WORKSPACE / {activePage.toUpperCase()}
              </p>

              <h2 className="mt-1 text-xl font-semibold text-white">
                {activePage === "analytics"
                  ? "Analytics"
                  : activePage === "model"
                    ? "Model details"
                    : activePage === "inspection"
                      ? "Inspection"
                      : "Inspection Studio"}
              </h2>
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

          {activePage === "analytics" ? (
            <AnalyticsPage />
          ) : activePage === "model" ? (
            <ModelDetailsPage />
          ) : (
            <div className="mx-auto max-w-7xl space-y-7 p-5 md:p-9">
              {/* HERO SECTION */}
              <section className="relative overflow-hidden rounded-3xl border border-cyan-400/15 bg-gradient-to-br from-[#122438] via-[#101b2c] to-[#15152b] p-7 md:p-9">
                <div className="pointer-events-none absolute -right-12 -top-24 h-72 w-72 rounded-full bg-cyan-400/10 blur-3xl" />

                <div className="relative max-w-2xl">
                  <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-cyan-300/20 bg-cyan-300/10 px-3 py-1.5 text-xs text-cyan-300">
                    <Zap size={14} />
                    AI-POWERED QUALITY INSPECTION
                  </div>

                  <h1 className="text-3xl font-bold leading-tight text-white md:text-4xl">
                    Detect defects.
                    <br />
                    <span className="text-cyan-300">
                      See beyond the surface.
                    </span>
                  </h1>

                  <p className="mt-4 max-w-xl text-sm leading-6 text-slate-400">
                    Analyse industrial product images using PatchCore-based
                    anomaly detection and visualise suspicious regions
                    through AI-generated heatmaps.
                  </p>
                </div>

                <div className="absolute bottom-8 right-10 hidden text-cyan-300/20 md:block">
                  <BrainCircuit size={115} strokeWidth={0.8} />
                </div>
              </section>

              {/* KPI CARDS */}
              <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                {[
                  {
                    label: "Detection engine",
                    value: "PatchCore",
                    icon: BrainCircuit,
                    color: "text-cyan-300",
                  },
                  {
                    label: "Image resolution",
                    value: "256 × 256",
                    icon: FileImage,
                    color: "text-violet-300",
                  },
                  {
                    label: "Inference device",
                    value: "CPU",
                    icon: Cpu,
                    color: "text-blue-300",
                  },
                  {
                    label: "Inspection mode",
                    value: "On demand",
                    icon: Activity,
                    color: "text-emerald-300",
                  },
                ].map((item) => (
                  <div
                    key={item.label}
                    className="rounded-2xl border border-white/[0.07] bg-[#111927] p-5"
                  >
                    <item.icon className={item.color} size={20} />
                    <p className="mt-4 text-xs text-slate-500">
                      {item.label}
                    </p>
                    <p className="mt-1 text-lg font-semibold text-white">
                      {item.value}
                    </p>
                  </div>
                ))}
              </section>

              {/* INSPECTION SECTION */}
              <section className="grid gap-6 xl:grid-cols-[0.9fr_1.1fr]">
                {/* UPLOAD PANEL */}
                <div className="rounded-2xl border border-white/[0.08] bg-[#111927] p-6">
                  <div className="mb-6 flex items-center justify-between">
                    <div>
                      <h3 className="font-semibold text-white">
                        New inspection
                      </h3>
                      <p className="mt-1 text-xs text-slate-500">
                        Upload a product image for analysis
                      </p>
                    </div>

                    <UploadCloud className="text-cyan-300" size={23} />
                  </div>

                  <label className="mb-2 block text-xs font-medium text-slate-400">
                    PRODUCT CATEGORY
                  </label>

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

                    <ChevronDown
                      className="pointer-events-none absolute right-4 top-3.5 text-slate-500"
                      size={17}
                    />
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
                      <img
                        src={preview}
                        alt="Selected product"
                        className="max-h-44 rounded-xl object-contain"
                      />
                    ) : (
                      <>
                        <div className="mb-4 rounded-2xl bg-cyan-400/10 p-4 text-cyan-300">
                          <UploadCloud size={29} />
                        </div>

                        <p className="text-sm font-semibold text-white">
                          Click to upload product image
                        </p>

                        <p className="mt-2 text-xs text-slate-500">
                          PNG, JPG or JPEG
                        </p>
                      </>
                    )}
                  </button>

                  {file && (
                    <div className="mt-3 flex items-center justify-between rounded-xl bg-white/[0.04] p-3 text-xs">
                      <span className="truncate text-slate-300">
                        {file.name}
                      </span>

                      <button
                        onClick={() => {
                          setFile(null);
                          setPreview("");
                          setResult(null);
                        }}
                        className="ml-3 text-slate-500 hover:text-red-400"
                      >
                        <X size={16} />
                      </button>
                    </div>
                  )}

                  {error && (
                    <p className="mt-4 text-xs text-red-400">{error}</p>
                  )}

                  <button
                    onClick={inspectImage}
                    disabled={loading || !file}
                    className="mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-400 px-5 py-3.5 text-sm font-bold text-[#07111d] transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {loading ? (
                      <Activity size={18} className="animate-pulse" />
                    ) : (
                      <ScanSearch size={18} />
                    )}

                    {loading ? "Analysing image..." : "Run AI inspection"}
                  </button>
                </div>

                {/* RESULTS PANEL */}
                <div className="rounded-2xl border border-white/[0.08] bg-[#111927] p-6">
                  <div className="mb-6 flex items-center justify-between">
                    <div>
                      <h3 className="font-semibold text-white">
                        Visual analysis
                      </h3>
                      <p className="mt-1 text-xs text-slate-500">
                        Original image and anomaly heatmap
                      </p>
                    </div>

                    <span className="rounded-lg bg-white/5 px-3 py-1.5 text-xs text-slate-400">
                      LIVE VIEW
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <p className="mb-2 text-xs text-slate-400">
                        Original image
                      </p>

                      <div className="flex h-48 items-center justify-center overflow-hidden rounded-xl border border-white/10 bg-[#080d16]">
                        {preview ? (
                          <img
                            src={preview}
                            alt="Original"
                            className="h-full w-full object-contain"
                          />
                        ) : (
                          <FileImage size={35} className="text-slate-700" />
                        )}
                      </div>
                    </div>

                    <div>
                      <p className="mb-2 text-xs text-slate-400">
                        Anomaly heatmap
                      </p>

                      <div className="flex h-48 items-center justify-center overflow-hidden rounded-xl border border-white/10 bg-[#080d16]">
                        {heatmap ? (
                          <img
                            src={heatmap}
                            alt="Anomaly heatmap"
                            className="h-full w-full object-contain"
                          />
                        ) : (
                          <Gauge size={35} className="text-slate-700" />
                        )}
                      </div>
                    </div>
                  </div>

                  {result ? (
                    <div className="mt-5 rounded-xl border border-cyan-400/20 bg-cyan-400/[0.06] p-4">
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-semibold text-white">
                          Inspection completed
                        </span>

                        <CheckCircle2
                          className="text-emerald-400"
                          size={20}
                        />
                      </div>

                      <p className="mt-3 text-xs text-slate-400">
                        Anomaly score
                      </p>

                      <p className="mt-1 text-2xl font-bold text-cyan-300">
                        {Number(result.anomaly_score).toFixed(4)}
                      </p>

                      <p className="mt-2 text-xs text-slate-400">
                        {result.message ||
                          "Analysis completed successfully."}
                      </p>
                    </div>
                  ) : (
                    <div className="mt-5 rounded-xl border border-white/[0.06] bg-white/[0.025] p-4 text-center text-xs text-slate-500">
                      Upload an image and run an inspection to view the
                      analysis.
                    </div>
                  )}
                </div>
              </section>

              <footer className="flex flex-col justify-between gap-3 border-t border-white/[0.07] py-5 text-xs text-slate-600 sm:flex-row">
                <span>
                  INSPECTAI · Industrial Anomaly Detection Platform
                </span>
                <span>Powered by PatchCore · PyTorch</span>
              </footer>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

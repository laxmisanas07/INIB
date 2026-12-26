import { useCallback, useRef, useState, type DragEvent, type ChangeEvent } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  Flame,
  ImagePlus,
  Layers,
  Loader2,
  Upload,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  classifyFile,
  formatClassLabel,
  type ClassifyResponse,
  type SampleItem,
} from '../api';

interface ClassifyTabProps {
  samples: SampleItem[];
  isDark: boolean;
}

type ViewMode = 'overlay' | 'original' | 'heatmap';

const MAX_BYTES = 5 * 1024 * 1024;
const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/gif'];

export function ClassifyTab({ samples, isDark }: ClassifyTabProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ClassifyResponse | null>(null);
  const [activeSample, setActiveSample] = useState<string | null>(null);
  const [activeLabel, setActiveLabel] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>('overlay');
  const [gradcamEnabled, setGradcamEnabled] = useState(true);

  const runClassification = useCallback(async (file: File, sampleName: string | null, label: string) => {
    setError(null);
    if (file.type && !ALLOWED_TYPES.includes(file.type)) {
      setError(`Unsupported file type (${file.type}). Please upload a JPEG, PNG, WebP, BMP, or GIF image.`);
      return;
    }
    if (file.size === 0) {
      setError('The selected file is empty.');
      return;
    }
    if (file.size > MAX_BYTES) {
      setError('Image exceeds the 5 MB upload limit. Please choose a smaller file.');
      return;
    }

    setActiveSample(sampleName);
    setActiveLabel(label);
    setLoading(true);
    try {
      const data = await classifyFile(file);
      setResult(data);
      setViewMode(gradcamEnabled ? 'overlay' : 'original');
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : 'Classification failed.');
    } finally {
      setLoading(false);
    }
  }, [gradcamEnabled]);

  const handleFileSelect = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void runClassification(file, null, file.name);
    }
    e.target.value = '';
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void runClassification(file, null, file.name);
    }
  };

  const handleSampleClick = async (sample: SampleItem) => {
    setError(null);
    setActiveSample(sample.class_name);
    setActiveLabel(`Test sample: ${formatClassLabel(sample.class_name)}`);
    setLoading(true);
    try {
      const res = await fetch(sample.url);
      if (!res.ok) throw new Error('Could not load sample image.');
      const blob = await res.blob();
      const file = new File([blob], `${sample.class_name}.png`, { type: 'image/png' });
      const data = await classifyFile(file);
      setResult(data);
      setViewMode(gradcamEnabled ? 'overlay' : 'original');
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : 'Failed to classify sample image.');
    } finally {
      setLoading(false);
    }
  };

  const toggleGradcam = () => {
    setGradcamEnabled((prev) => {
      const next = !prev;
      setViewMode(next ? 'overlay' : 'original');
      return next;
    });
  };

  const chartData = result
    ? result.top5.map((item) => ({
        name: formatClassLabel(item.class_name),
        confidence: Number((item.confidence * 100).toFixed(2)),
      }))
    : [];

  const displayImageSrc = result
    ? viewMode === 'original'
      ? result.original_image
      : viewMode === 'heatmap'
        ? result.gradcam_heatmap
        : result.gradcam_overlay
    : null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Left column: Upload & one-click samples */}
      <section className="lg:col-span-5 space-y-5">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Upload an image
            </h2>
            <span className="text-xs text-slate-500 dark:text-slate-400">Max 5 MB</span>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click();
            }}
            className={`group flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-9 text-center cursor-pointer transition-all ${
              dragging
                ? 'border-indigo-500 bg-indigo-50/70 dark:bg-indigo-950/40 scale-[1.01]'
                : 'border-slate-300 dark:border-slate-700 hover:border-indigo-400 dark:hover:border-indigo-500 hover:bg-slate-50 dark:hover:bg-slate-800/50'
            }`}
          >
            <div className="mb-3 rounded-full bg-indigo-50 dark:bg-indigo-950/70 p-3 text-indigo-600 dark:text-indigo-400 group-hover:scale-105 transition-transform">
              <Upload className="h-6 w-6" />
            </div>
            <p className="text-sm font-medium text-slate-800 dark:text-slate-200">
              Drag &amp; drop an image here, or <span className="text-indigo-600 dark:text-indigo-400 underline">browse</span>
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              PNG, JPEG, WebP, BMP, or GIF · resized to 32×32 for inference
            </p>
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              onChange={handleFileSelect}
              className="hidden"
              aria-label="Upload image file"
            />
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Try a test sample
            </h2>
            <span className="text-xs text-slate-500 dark:text-slate-400">One-click classify</span>
          </div>
          {samples.length === 0 ? (
            <p className="text-sm text-slate-500 dark:text-slate-400">Loading sample images…</p>
          ) : (
            <div className="grid grid-cols-5 gap-2">
              {samples.map((sample) => {
                const selected = activeSample === sample.class_name;
                return (
                  <button
                    key={sample.class_name}
                    type="button"
                    onClick={() => void handleSampleClick(sample)}
                    disabled={loading}
                    className={`group flex flex-col items-center gap-1 rounded-xl border p-1.5 transition-all disabled:opacity-60 ${
                      selected
                        ? 'border-indigo-500 bg-indigo-50 dark:bg-indigo-950/60 ring-1 ring-indigo-500'
                        : 'border-slate-200 dark:border-slate-700/80 hover:border-indigo-300 dark:hover:border-indigo-600 bg-slate-50/60 dark:bg-slate-800/40'
                    }`}
                    title={`Classify ${formatClassLabel(sample.class_name)} test sample`}
                  >
                    <img
                      src={sample.url}
                      alt={formatClassLabel(sample.class_name)}
                      className="h-12 w-12 rounded-md object-cover pixelated"
                    />
                    <span className="text-[10px] sm:text-[11px] font-medium text-slate-700 dark:text-slate-300 truncate max-w-full">
                      {sample.class_name === 'automobile' ? (
                        <>
                          <span className="sm:hidden">Auto</span>
                          <span className="hidden sm:inline">Automobile</span>
                        </>
                      ) : (
                        formatClassLabel(sample.class_name)
                      )}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
          <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">
            Official 32×32 CIFAR-10 held-out test images (one per class).
          </p>
        </div>
      </section>

      {/* Right column: Prediction results & Grad-CAM */}
      <section className="lg:col-span-7">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 sm:p-6 shadow-sm min-h-[430px] flex flex-col">
          {error && (
            <div
              role="alert"
              className="mb-4 flex items-start gap-3 rounded-xl border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 p-3.5 text-sm text-rose-800 dark:text-rose-200"
            >
              <AlertCircle className="h-5 w-5 shrink-0 mt-0.5 text-rose-600 dark:text-rose-400" />
              <div>
                <p className="font-medium">Could not classify image</p>
                <p className="mt-0.5 text-rose-700 dark:text-rose-300">{error}</p>
              </div>
            </div>
          )}

          {loading ? (
            <div className="flex-1 flex flex-col items-center justify-center text-center py-14 px-4">
              <Loader2 className="h-10 w-10 text-indigo-600 dark:text-indigo-400 animate-spin mb-4" />
              <p className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Running ONNX inference &amp; Grad-CAM…
              </p>
              <p className="mt-2 max-w-md text-xs text-slate-500 dark:text-slate-400">
                On the free Render server tier, the first request after idle sleep may take up to a minute to wake up.
              </p>
            </div>
          ) : result ? (
            <div className="space-y-6">
              {/* Prediction header */}
              <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-200 dark:border-slate-800">
                <div>
                  <div className="flex items-center gap-2 text-xs font-medium text-emerald-600 dark:text-emerald-400">
                    <CheckCircle2 className="h-4 w-4" />
                    <span>{activeLabel || 'Prediction ready'}</span>
                  </div>
                  <h2 className="mt-1 text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 dark:text-slate-100">
                    {formatClassLabel(result.predicted_class)}
                  </h2>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <div className="rounded-xl bg-indigo-50 dark:bg-indigo-950/60 border border-indigo-100 dark:border-indigo-900 px-3.5 py-2 text-right">
                    <p className="text-[11px] font-medium uppercase tracking-wide text-indigo-600 dark:text-indigo-400">
                      Confidence
                    </p>
                    <p className="text-xl font-bold tabular-nums text-indigo-700 dark:text-indigo-300">
                      {(result.confidence * 100).toFixed(1)}%
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 px-3 py-2 text-right">
                    <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">
                      Latency
                    </p>
                    <p className="text-sm font-semibold tabular-nums text-slate-800 dark:text-slate-200">
                      {result.inference_ms.toFixed(1)} ms
                    </p>
                  </div>
                </div>
              </div>

              {/* Image + Grad-CAM controls */}
              <div className="grid grid-cols-1 sm:grid-cols-12 gap-5 items-start">
                <div className="sm:col-span-5 space-y-3">
                  <div className="relative overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-800 aspect-square">
                    {displayImageSrc && (
                      <img
                        src={displayImageSrc}
                        alt={`${viewMode} view for ${result.predicted_class}`}
                        className="h-full w-full object-contain"
                      />
                    )}
                    <span className="absolute bottom-2 left-2 rounded-md bg-slate-900/75 px-2 py-0.5 text-[11px] font-medium text-white backdrop-blur-sm">
                      {viewMode === 'overlay'
                        ? 'Grad-CAM Overlay'
                        : viewMode === 'heatmap'
                          ? 'Activation Heatmap'
                          : 'Original Input'}
                    </span>
                  </div>

                  {/* Grad-CAM Toggle */}
                  <div className="flex items-center justify-between rounded-xl border border-slate-200 dark:border-slate-700 px-3 py-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 dark:text-slate-300">
                      <Flame className="h-4 w-4 text-amber-500" />
                      Grad-CAM
                    </span>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={gradcamEnabled}
                      onClick={toggleGradcam}
                      className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                        gradcamEnabled ? 'bg-indigo-600' : 'bg-slate-300 dark:bg-slate-700'
                      }`}
                    >
                      <span
                        className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                          gradcamEnabled ? 'translate-x-6' : 'translate-x-1'
                        }`}
                      />
                    </button>
                  </div>

                  {/* View mode buttons */}
                  <div className="grid grid-cols-3 gap-1 rounded-xl bg-slate-100 dark:bg-slate-800 p-1">
                    {(
                      [
                        { id: 'original', label: 'Original', icon: Eye },
                        { id: 'overlay', label: 'Overlay', icon: Layers },
                        { id: 'heatmap', label: 'Heatmap', icon: Flame },
                      ] as const
                    ).map(({ id, label, icon: Icon }) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => {
                          setViewMode(id);
                          setGradcamEnabled(id !== 'original');
                        }}
                        className={`inline-flex items-center justify-center gap-1 rounded-lg py-1.5 text-xs font-medium transition-colors ${
                          viewMode === id
                            ? 'bg-white dark:bg-slate-900 text-indigo-600 dark:text-indigo-400 shadow-sm'
                            : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                        }`}
                      >
                        <Icon className="h-3.5 w-3.5" />
                        {label}
                      </button>
                    ))}
                  </div>
                  <p className="text-[11px] text-slate-500 dark:text-slate-400">
                    Original size: {result.input_size[0]}×{result.input_size[1]} px · Warm colors highlight regions that contributed most to the prediction.
                  </p>
                </div>

                {/* Top-5 Bar Chart */}
                <div className="sm:col-span-7 space-y-2">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Top-5 Predictions
                  </h3>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={chartData}
                        layout="vertical"
                        margin={{ top: 4, right: 48, left: 10, bottom: 4 }}
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          horizontal={false}
                          stroke={isDark ? '#1e293b' : '#e2e8f0'}
                        />
                        <XAxis
                          type="number"
                          domain={[0, 100]}
                          tickFormatter={(v) => `${v}%`}
                          tick={{ fill: isDark ? '#94a3b8' : '#64748b', fontSize: 11 }}
                        />
                        <YAxis
                          type="category"
                          dataKey="name"
                          width={84}
                          tick={{ fill: isDark ? '#e2e8f0' : '#1e293b', fontSize: 12, fontWeight: 500 }}
                        />
                        <Tooltip
                          formatter={(value: number) => [`${value.toFixed(2)}%`, 'Confidence']}
                          contentStyle={{
                            backgroundColor: isDark ? '#0f172a' : '#ffffff',
                            borderColor: isDark ? '#334155' : '#e2e8f0',
                            borderRadius: '0.75rem',
                            color: isDark ? '#f8fafc' : '#0f172a',
                          }}
                        />
                        <Bar
                          dataKey="confidence"
                          radius={[0, 6, 6, 0]}
                          barSize={26}
                          isAnimationActive={false}
                        >
                          {chartData.map((entry, idx) => (
                            <Cell
                              key={entry.name}
                              fill={
                                idx === 0
                                  ? '#4f46e5'
                                  : isDark
                                    ? '#475569'
                                    : '#cbd5e1'
                              }
                            />
                          ))}
                          <LabelList
                            dataKey="confidence"
                            position="right"
                            formatter={(v: number) => `${v.toFixed(1)}%`}
                            style={{
                              fill: isDark ? '#cbd5e1' : '#334155',
                              fontSize: 11,
                              fontWeight: 600,
                            }}
                          />
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Computed from softmax probabilities over the 10 CIFAR-10 classes.
                  </p>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex-1 flex flex-col items-center justify-center text-center py-14 px-4">
              <div className="mb-4 rounded-2xl bg-indigo-50 dark:bg-indigo-950/60 p-4 text-indigo-600 dark:text-indigo-400">
                <ImagePlus className="h-9 w-9" />
              </div>
              <h3 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
                Ready to classify
              </h3>
              <p className="mt-1.5 max-w-sm text-sm text-slate-500 dark:text-slate-400">
                Upload your own photo or click any of the 10 CIFAR-10 test samples on the left to view Top-5 probabilities and the Grad-CAM overlay.
              </p>
              <p className="mt-4 max-w-sm rounded-lg bg-slate-50 dark:bg-slate-800/60 px-3 py-2 text-xs text-slate-500 dark:text-slate-400">
                Note: The free server may take up to a minute to wake up after inactivity.
              </p>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}

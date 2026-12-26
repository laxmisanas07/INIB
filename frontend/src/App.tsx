import { useEffect, useState } from 'react';
import { Activity, Info, Moon, Sparkles, Sun } from 'lucide-react';
import { fetchMetrics, fetchSamples, type MetricsResponse, type SampleItem } from './api';
import { AboutTab } from './components/AboutTab';
import { ClassifyTab } from './components/ClassifyTab';
import { Footer } from './components/Footer';
import { PerformanceTab } from './components/PerformanceTab';

type TabId = 'classify' | 'performance' | 'about';

export default function App() {
  const [tab, setTab] = useState<TabId>('classify');
  const [isDark, setIsDark] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    const saved = window.localStorage.getItem('theme');
    if (saved) return saved === 'dark';
    return window.matchMedia('(prefers-color-scheme: dark)').matches;
  });
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [metricsError, setMetricsError] = useState<string | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);

  useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    window.localStorage.setItem('theme', isDark ? 'dark' : 'light');
  }, [isDark]);

  useEffect(() => {
    fetchMetrics()
      .then(setMetrics)
      .catch((err) => setMetricsError(err instanceof Error ? err.message : 'Failed to load metrics.'));
    fetchSamples()
      .then(setSamples)
      .catch(() => setSamples([]));
  }, []);

  const navItems: { id: TabId; label: string; icon: typeof Sparkles }[] = [
    { id: 'classify', label: 'Classify', icon: Sparkles },
    { id: 'performance', label: 'Model Performance', icon: Activity },
    { id: 'about', label: 'About', icon: Info },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      <header className="sticky top-0 z-30 border-b border-slate-200 dark:border-slate-800 bg-white/85 dark:bg-slate-950/85 backdrop-blur-md">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <div className="flex h-16 items-center justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-600 to-violet-600 text-white shadow-sm">
                <Sparkles className="h-5 w-5" />
              </div>
              <div className="min-w-0">
                <h1 className="text-base sm:text-lg font-bold tracking-tight truncate">
                  CIFAR-10 Classifier
                </h1>
                <p className="hidden sm:block text-xs text-slate-500 dark:text-slate-400 truncate">
                  {metrics
                    ? `${metrics.model_name} · ${(metrics.test_accuracy * 100).toFixed(1)}% test acc · ${(metrics.parameter_count / 1e6).toFixed(2)}M params`
                    : 'Compact ResNet · ONNX Runtime · Grad-CAM'}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setIsDark((prev) => !prev)}
                aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
                className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
              >
                {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
              </button>
            </div>
          </div>

          <nav aria-label="Primary tabs" className="flex gap-1 overflow-x-auto pb-2.5 -mx-1 px-1">
            {navItems.map(({ id, label, icon: Icon }) => {
              const active = tab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTab(id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3.5 py-2 text-sm font-medium transition-colors ${
                    active
                      ? 'bg-indigo-600 text-white shadow-sm'
                      : 'text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100'
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="flex-1 mx-auto w-full max-w-6xl px-4 sm:px-6 py-6 sm:py-8">
        {tab === 'classify' && <ClassifyTab samples={samples} isDark={isDark} />}
        {tab === 'performance' && (
          <PerformanceTab metrics={metrics} isDark={isDark} error={metricsError} />
        )}
        {tab === 'about' && <AboutTab metrics={metrics} />}
      </main>

      <Footer />
    </div>
  );
}

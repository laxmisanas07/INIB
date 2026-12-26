import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Activity, Award, Cpu, Database } from 'lucide-react';
import type { MetricsResponse } from '../api';
import { ConfusionMatrix } from './ConfusionMatrix';

interface PerformanceTabProps {
  metrics: MetricsResponse | null;
  isDark: boolean;
  error: string | null;
}

export function PerformanceTab({ metrics, isDark, error }: PerformanceTabProps) {
  if (error) {
    return (
      <div className="rounded-2xl border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 p-6 text-sm text-rose-800 dark:text-rose-200">
        {error}
      </div>
    );
  }
  if (!metrics) {
    return (
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-8 text-center text-sm text-slate-500 dark:text-slate-400">
        Loading model metrics…
      </div>
    );
  }

  const accData = metrics.history.train_acc.map((trainAcc, i) => ({
    epoch: i + 1,
    train: Number((trainAcc * 100).toFixed(2)),
    val: Number((metrics.history.val_acc[i] * 100).toFixed(2)),
  }));

  const lossData = metrics.history.train_loss.map((trainLoss, i) => ({
    epoch: i + 1,
    train: Number(trainLoss.toFixed(4)),
    val: Number(metrics.history.val_loss[i].toFixed(4)),
  }));

  const gridStroke = isDark ? '#1e293b' : '#e2e8f0';
  const tickColor = isDark ? '#94a3b8' : '#64748b';
  const tooltipStyle = {
    backgroundColor: isDark ? '#0f172a' : '#ffffff',
    borderColor: isDark ? '#334155' : '#e2e8f0',
    borderRadius: '0.75rem',
    color: isDark ? '#f8fafc' : '#0f172a',
  };

  return (
    <div className="space-y-6">
      {/* KPI cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500 dark:text-slate-400">
            <Award className="h-4 w-4 text-indigo-500" />
            Test Accuracy
          </div>
          <p className="mt-2 text-2xl sm:text-3xl font-bold tabular-nums text-indigo-600 dark:text-indigo-400">
            {(metrics.test_accuracy * 100).toFixed(2)}%
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Test loss: {metrics.test_loss.toFixed(4)}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500 dark:text-slate-400">
            <Activity className="h-4 w-4 text-emerald-500" />
            Best Val Accuracy
          </div>
          <p className="mt-2 text-2xl sm:text-3xl font-bold tabular-nums text-slate-900 dark:text-slate-100">
            {(metrics.best_val_accuracy * 100).toFixed(2)}%
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Epoch {metrics.best_val_epoch} of {metrics.training.epochs}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500 dark:text-slate-400">
            <Cpu className="h-4 w-4 text-amber-500" />
            Parameters
          </div>
          <p className="mt-2 text-2xl sm:text-3xl font-bold tabular-nums text-slate-900 dark:text-slate-100">
            {(metrics.parameter_count / 1_000_000).toFixed(2)}M
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            ONNX size: {metrics.onnx_size_mb.toFixed(2)} MB
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500 dark:text-slate-400">
            <Database className="h-4 w-4 text-sky-500" />
            Dataset Split
          </div>
          <p className="mt-2 text-2xl sm:text-3xl font-bold tabular-nums text-slate-900 dark:text-slate-100">
            45k/5k/10k
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Train / Val / Held-out Test
          </p>
        </div>
      </div>

      {/* Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 mb-4">
            Accuracy per Epoch
          </h3>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={accData} margin={{ top: 8, right: 16, left: 0, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                <XAxis
                  dataKey="epoch"
                  tick={{ fill: tickColor, fontSize: 11 }}
                  label={{ value: 'Epoch', position: 'insideBottom', offset: -10, fill: tickColor, fontSize: 11 }}
                />
                <YAxis
                  domain={['auto', 100]}
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fill: tickColor, fontSize: 11 }}
                />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)}%`]}
                  labelFormatter={(l) => `Epoch ${l}`}
                  contentStyle={tooltipStyle}
                />
                <Legend verticalAlign="top" wrapperStyle={{ fontSize: 12, paddingBottom: 8 }} />
                <Line
                  type="monotone"
                  dataKey="train"
                  name="Train Accuracy"
                  stroke="#6366f1"
                  strokeWidth={2.5}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="val"
                  name="Validation Accuracy"
                  stroke="#10b981"
                  strokeWidth={2.5}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 mb-4">
            Loss per Epoch
          </h3>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={lossData} margin={{ top: 8, right: 16, left: 0, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
                <XAxis
                  dataKey="epoch"
                  tick={{ fill: tickColor, fontSize: 11 }}
                  label={{ value: 'Epoch', position: 'insideBottom', offset: -10, fill: tickColor, fontSize: 11 }}
                />
                <YAxis tick={{ fill: tickColor, fontSize: 11 }} />
                <Tooltip
                  formatter={(v: number) => [v.toFixed(4)]}
                  labelFormatter={(l) => `Epoch ${l}`}
                  contentStyle={tooltipStyle}
                />
                <Legend verticalAlign="top" wrapperStyle={{ fontSize: 12, paddingBottom: 8 }} />
                <Line
                  type="monotone"
                  dataKey="train"
                  name="Train Loss"
                  stroke="#6366f1"
                  strokeWidth={2.5}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="val"
                  name="Validation Loss"
                  stroke="#f43f5e"
                  strokeWidth={2.5}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Confusion matrix */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 sm:p-6 shadow-sm">
        <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100 mb-3">
          10×10 Test Confusion Matrix
        </h3>
        <ConfusionMatrix
          matrix={metrics.confusion_matrix}
          classNames={metrics.class_names}
          isDark={isDark}
        />
      </div>
    </div>
  );
}

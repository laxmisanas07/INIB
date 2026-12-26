import { AlertTriangle, Cpu, Database, Flame, Layers } from 'lucide-react';
import { formatClassLabel, type MetricsResponse } from '../api';

interface AboutTabProps {
  metrics: MetricsResponse | null;
}

const DEFAULT_CLASSES = [
  'airplane',
  'automobile',
  'bird',
  'cat',
  'deer',
  'dog',
  'frog',
  'horse',
  'ship',
  'truck',
];

export function AboutTab({ metrics }: AboutTabProps) {
  const classes = metrics?.class_names ?? DEFAULT_CLASSES;

  return (
    <div className="space-y-6">
      {/* Limitation notice */}
      <div className="rounded-2xl border border-amber-200 dark:border-amber-900/70 bg-amber-50 dark:bg-amber-950/35 p-5 flex items-start gap-3.5">
        <AlertTriangle className="h-5 w-5 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
        <div className="space-y-1.5">
          <h2 className="text-sm font-semibold text-amber-900 dark:text-amber-200">
            Scope &amp; Known Limitation: Only 10 Classes
          </h2>
          <p className="text-sm text-amber-800 dark:text-amber-300/90 leading-relaxed">
            This classifier <strong>only knows the 10 CIFAR-10 classes</strong> listed below. If you upload an image of something outside these categories (such as a person, house, food, or flower), it will still map it to whichever of the 10 classes looks closest.
          </p>
          <div className="flex flex-wrap gap-1.5 pt-1">
            {classes.map((cls) => (
              <span
                key={cls}
                className="rounded-full bg-white/80 dark:bg-slate-900/70 border border-amber-200 dark:border-amber-800 px-2.5 py-0.5 text-xs font-medium text-amber-900 dark:text-amber-200"
              >
                {formatClassLabel(cls)}
              </span>
            ))}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Model architecture */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 sm:p-6 shadow-sm space-y-3">
          <div className="flex items-center gap-2 text-indigo-600 dark:text-indigo-400">
            <Layers className="h-5 w-5" />
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Model Architecture
            </h3>
          </div>
          <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
            <strong className="text-slate-900 dark:text-slate-200">
              {metrics?.model_name ?? 'CompactCIFARResNet'}
            </strong>{' '}
            is a compact CIFAR-10 residual CNN trained in PyTorch with{' '}
            <strong className="text-slate-900 dark:text-slate-200">
              {metrics ? `${metrics.parameter_count.toLocaleString()} trainable parameters` : 'under 3M parameters'}
            </strong>
            .
          </p>
          <ul className="space-y-1.5 text-sm text-slate-600 dark:text-slate-400 list-disc pl-5">
            <li>3×3 convolutional stem (stride 1, no max pooling) preserving 32×32 detail</li>
            <li>4 residual stages (32 → 64 → 128 → 256 channels, 2 BasicBlocks each)</li>
            <li>
              Final stage keeps stride 1 so last feature maps stay{' '}
              <code className="text-xs rounded bg-slate-100 dark:bg-slate-800 px-1 py-0.5">
                {metrics ? metrics.feature_map_shape.join('×') : '256×8×8'}
              </code>
            </li>
            <li>Global Average Pooling (GAP) followed by a single Linear(256, 10) layer</li>
            <li>Exported as one self-contained ONNX file returning both logits and feature maps</li>
          </ul>
        </div>

        {/* Dataset */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 sm:p-6 shadow-sm space-y-3">
          <div className="flex items-center gap-2 text-sky-600 dark:text-sky-400">
            <Database className="h-5 w-5" />
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Dataset &amp; Training
            </h3>
          </div>
          <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
            Trained on the official <strong>CIFAR-10</strong> dataset (60,000 color images of size 32×32 across 10 balanced classes).
          </p>
          <dl className="grid grid-cols-2 gap-3 text-sm pt-1">
            <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 p-3">
              <dt className="text-xs text-slate-500 dark:text-slate-400">Split</dt>
              <dd className="font-semibold text-slate-900 dark:text-slate-100">45k Train · 5k Val · 10k Test</dd>
            </div>
            <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 p-3">
              <dt className="text-xs text-slate-500 dark:text-slate-400">Fixed Seed</dt>
              <dd className="font-semibold text-slate-900 dark:text-slate-100">
                {metrics?.training.seed ?? 42}
              </dd>
            </div>
            <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 p-3">
              <dt className="text-xs text-slate-500 dark:text-slate-400">Optimizer</dt>
              <dd className="font-semibold text-slate-900 dark:text-slate-100">
                {metrics?.training.optimizer ?? 'SGD + Momentum'}
              </dd>
            </div>
            <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 p-3">
              <dt className="text-xs text-slate-500 dark:text-slate-400">Augmentation</dt>
              <dd className="font-semibold text-slate-900 dark:text-slate-100">
                RandomCrop, HorizontalFlip
              </dd>
            </div>
          </dl>
        </div>

        {/* Grad-CAM explanation */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 sm:p-6 shadow-sm space-y-3">
          <div className="flex items-center gap-2 text-amber-500">
            <Flame className="h-5 w-5" />
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              How GAP + Linear Grad-CAM Works
            </h3>
          </div>
          <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
            Because the model ends with Global Average Pooling directly into a single linear layer, the logit for class <em>c</em> is strictly linear in the spatial average of each feature map <em>Fₖ</em>:
          </p>
          <pre className="overflow-x-auto rounded-xl bg-slate-100 dark:bg-slate-800 p-3 text-xs text-slate-800 dark:text-slate-200">
{`y_c = Σ_k w_{c,k} · mean(F_k) + b_c
CAM_c(i, j) = normalize(ReLU(Σ_k w_{c,k} · F_k(i, j)))`}
          </pre>
          <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
            The gradient with respect to every spatial cell is proportional to the linear weight <em>w</em><sub>c,k</sub>, so no backward pass is needed at inference time.
          </p>
        </div>

        {/* Production runtime */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 sm:p-6 shadow-sm space-y-3">
          <div className="flex items-center gap-2 text-emerald-600 dark:text-emerald-400">
            <Cpu className="h-5 w-5" />
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Lightweight Production Stack
            </h3>
          </div>
          <ul className="space-y-1.5 text-sm text-slate-600 dark:text-slate-400 list-disc pl-5">
            <li>FastAPI + ONNX Runtime (zero PyTorch in production container)</li>
            <li>Pure NumPy + Pillow image preprocessing and Grad-CAM colormap rendering</li>
            <li>Designed to run comfortably within 512 MB RAM on Vercel Hobby or Docker</li>
            <li>React, Vite, Tailwind CSS, and Recharts served directly from FastAPI</li>
          </ul>
          <div className="pt-2 border-t border-slate-200 dark:border-slate-800 text-xs text-slate-500 dark:text-slate-400">
            INTERN INFOBYTE AI Internship — Task 1 · Laxmi Sanas (10 Nov 2026 – 10 Dec 2026)
          </div>
        </div>
      </div>
    </div>
  );
}

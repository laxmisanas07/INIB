import { useState } from 'react';
import { formatClassLabel } from '../api';

interface ConfusionMatrixProps {
  matrix: number[][];
  classNames: string[];
  isDark: boolean;
}

export function ConfusionMatrix({ matrix, classNames, isDark }: ConfusionMatrixProps) {
  const [hovered, setHovered] = useState<{ r: number; c: number } | null>(null);
  const rowTotals = matrix.map((row) => row.reduce((sum, val) => sum + val, 0));

  const getCellStyle = (value: number, rowTotal: number, isDiag: boolean) => {
    const ratio = rowTotal > 0 ? value / rowTotal : 0;
    if (isDiag) {
      const alpha = Math.max(0.18, Math.min(0.92, ratio));
      return {
        backgroundColor: isDark
          ? `rgba(99, 102, 241, ${alpha})`
          : `rgba(79, 70, 229, ${alpha})`,
        color: ratio > 0.45 ? '#ffffff' : isDark ? '#e2e8f0' : '#1e293b',
      };
    }
    if (value === 0) {
      return {
        backgroundColor: isDark ? 'rgba(30, 41, 59, 0.45)' : 'rgba(241, 245, 249, 0.8)',
        color: isDark ? '#64748b' : '#94a3b8',
      };
    }
    const alpha = Math.max(0.12, Math.min(0.85, ratio * 3.5));
    return {
      backgroundColor: isDark
        ? `rgba(244, 63, 94, ${alpha})`
        : `rgba(225, 29, 72, ${alpha})`,
      color: alpha > 0.5 ? '#ffffff' : isDark ? '#fecdd3' : '#881337',
    };
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 dark:text-slate-400">
        <span>Rows = True label · Columns = Predicted label (10,000 test images)</span>
        {hovered ? (
          <span className="rounded-md bg-indigo-50 dark:bg-indigo-950/60 px-2.5 py-1 font-medium text-indigo-700 dark:text-indigo-300">
            True: {formatClassLabel(classNames[hovered.r])} → Pred:{' '}
            {formatClassLabel(classNames[hovered.c])} ·{' '}
            {matrix[hovered.r][hovered.c]} / {rowTotals[hovered.r]} (
            {rowTotals[hovered.r] > 0
              ? ((matrix[hovered.r][hovered.c] / rowTotals[hovered.r]) * 100).toFixed(1)
              : '0.0'}
            %)
          </span>
        ) : (
          <span className="italic">Hover a cell for exact count and percentage</span>
        )}
      </div>

      <p className="text-[11px] text-slate-500 dark:text-slate-400 sm:hidden">
        Swipe or scroll horizontally to view all 10 columns →
      </p>

      <div className="overflow-x-auto pb-2">
        <div className="min-w-[680px]">
          <div
            className="grid gap-1"
            style={{ gridTemplateColumns: `92px repeat(${classNames.length}, minmax(48px, 1fr))` }}
          >
            <div />
            {classNames.map((name) => (
              <div
                key={`col-${name}`}
                className="text-center text-[11px] font-medium text-slate-600 dark:text-slate-400 pb-1 truncate"
                title={formatClassLabel(name)}
              >
                {name.slice(0, 4)}
              </div>
            ))}

            {matrix.map((row, r) => (
              <div key={`row-${classNames[r]}`} className="contents">
                <div className="flex items-center justify-end pr-2 text-xs font-medium text-slate-700 dark:text-slate-300 truncate">
                  {formatClassLabel(classNames[r])}
                </div>
                {row.map((val, c) => {
                  const isActive = hovered?.r === r && hovered?.c === c;
                  return (
                    <button
                      type="button"
                      key={`cell-${r}-${c}`}
                      onMouseEnter={() => setHovered({ r, c })}
                      onMouseLeave={() => setHovered(null)}
                      onFocus={() => setHovered({ r, c })}
                      onBlur={() => setHovered(null)}
                      style={getCellStyle(val, rowTotals[r], r === c)}
                      className={`h-10 rounded-md text-xs font-semibold tabular-nums transition-transform focus:outline-none ${
                        isActive ? 'ring-2 ring-amber-400 scale-105 z-10' : ''
                      }`}
                    >
                      {val}
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-4 text-xs text-slate-500 dark:text-slate-400">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-3 rounded bg-indigo-600 inline-block" />
          Correct predictions (diagonal)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-3 rounded bg-rose-500 inline-block" />
          Misclassifications (off-diagonal)
        </span>
      </div>
    </div>
  );
}

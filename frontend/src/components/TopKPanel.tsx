import { Activity, Clock, Sparkles } from "lucide-react";
import type { PredictionResponse } from "../types";
import { CountUp } from "./CountUp";

interface TopKPanelProps {
  result: PredictionResponse | null;
  loading?: boolean;
  emptyHint?: string;
}

export function TopKPanel({ result, loading = false, emptyHint }: TopKPanelProps) {
  if (!result) {
    return (
      <div className="glass-card flex min-h-[340px] flex-col items-center justify-center p-6 text-center">
        <div className="mb-3 rounded-full bg-blue-50 p-3 text-blue-600 dark:bg-blue-950/60 dark:text-blue-400">
          <Sparkles className="h-6 w-6" />
        </div>
        <h3 className="text-base font-semibold">Chưa có kết quả suy luận</h3>
        <p className="mt-1 max-w-sm text-sm text-slate-500 dark:text-slate-400">
          {emptyHint || "Tải lên hình ảnh, video hoặc bật Webcam để xem Top-5 ký hiệu dự đoán."}
        </p>
      </div>
    );
  }

  const confPct = result.confidence * 100;

  return (
    <div className="glass-card animate-fade-up space-y-5 p-5 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
            <span>Nhãn dự đoán ({result.model_name})</span>
            {loading && (
              <span className="inline-flex items-center gap-1 rounded-full bg-blue-100 px-2 py-0.5 text-[11px] font-semibold text-blue-700 dark:bg-blue-900/50 dark:text-blue-300">
                <Activity className="h-3 w-3 animate-pulse" /> Đang cập nhật
              </span>
            )}
          </div>
          <div className="mt-1 text-3xl font-bold tracking-tight text-blue-700 dark:text-cyan-400 sm:text-4xl">
            {result.predicted_label}
          </div>
        </div>

        <div className="flex flex-col items-end gap-1.5">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 font-mono text-sm font-semibold text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300">
            <CountUp value={confPct} decimals={2} durationMs={450} suffix="%" />
          </span>
          <span className="inline-flex items-center gap-1 text-xs text-slate-500 dark:text-slate-400">
            <Clock className="h-3.5 w-3.5" />
            {result.inference_time_ms.toFixed(2)} ms
          </span>
        </div>
      </div>

      <div className="space-y-3 border-t border-slate-200/80 pt-4 dark:border-slate-800">
        <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
          <span>Top-5 Độ tương khớp cao nhất</span>
          <span>Xác suất</span>
        </div>

        <div className="space-y-2.5">
          {result.top_k.slice(0, 5).map((item, idx) => {
            const pct = Math.min(Math.max(item.confidence * 100, 0), 100);
            const isTop1 = idx === 0;
            return (
              <div key={`${item.label}-${idx}`} className="space-y-1">
                <div className="flex items-center justify-between text-sm">
                  <div className="flex items-center gap-2">
                    <span
                      className={`inline-flex h-5 w-5 items-center justify-center rounded-md font-mono text-xs font-bold ${
                        isTop1
                          ? "bg-blue-600 text-white dark:bg-cyan-500 dark:text-slate-950"
                          : "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300"
                      }`}
                    >
                      {idx + 1}
                    </span>
                    <span className={isTop1 ? "font-semibold" : "text-slate-700 dark:text-slate-300"}>
                      {item.label}
                    </span>
                  </div>
                  <span className="font-mono text-xs font-semibold text-slate-600 dark:text-slate-300">
                    {pct.toFixed(2)}%
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ease-out ${
                      isTop1
                        ? "bg-gradient-to-r from-blue-600 to-cyan-500"
                        : "bg-blue-400/70 dark:bg-slate-600"
                    }`}
                    style={{ width: `${Math.max(pct, 2)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

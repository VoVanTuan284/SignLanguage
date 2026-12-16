import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award, Gauge, Layers, Zap } from "lucide-react";
import { fetchReports } from "../api";
import type { ModelBenchmark } from "../types";
import { CountUp } from "./CountUp";
import { ScrollReveal } from "./ScrollReveal";

export function BenchmarkPage() {
  const [models, setModels] = useState<ModelBenchmark[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchReports()
      .then((data) => setModels(data.models || []))
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="glass-card p-8 text-center text-sm text-slate-500 dark:text-slate-400">
        Đang tải dữ liệu benchmark từ backend...
      </div>
    );
  }

  if (error || models.length === 0) {
    return (
      <div className="glass-card p-8 text-center text-sm text-rose-600 dark:text-rose-400">
        {error || "Chưa có dữ liệu benchmark trong reports/metrics/."}
      </div>
    );
  }

  const bestAcc = models.reduce((a, b) => (b.accuracy > a.accuracy ? b : a));
  const bestUnseen = models.reduce((a, b) =>
    (b.unseen_video_accuracy ?? 0) > (a.unseen_video_accuracy ?? 0) ? b : a
  );
  const fastest = models.reduce((a, b) =>
    b.inference_latency_ms < a.inference_latency_ms ? b : a
  );

  const chartData = models.map((m) => ({
    model: m.model,
    Accuracy: Number((m.accuracy * 100).toFixed(2)),
    "Macro-F1": Number((m.f1_macro * 100).toFixed(2)),
    "Unseen Acc": Number(((m.unseen_video_accuracy ?? 0) * 100).toFixed(2)),
    "Latency (ms)": Number(m.inference_latency_ms.toFixed(4)),
  }));

  return (
    <div className="space-y-6">
      {/* Animated KPI Cards (replays every time scrolled into view) */}
      <ScrollReveal>
        {(replayKey) => (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="glass-card p-5">
              <div className="flex items-center justify-between text-xs font-semibold uppercase text-slate-500 dark:text-slate-400">
                <span>Accuracy Cao nhất</span>
                <Award className="h-4 w-4 text-blue-600 dark:text-cyan-400" />
              </div>
              <div className="mt-2 font-mono text-3xl font-bold text-blue-700 dark:text-cyan-400">
                <CountUp value={bestAcc.accuracy * 100} decimals={2} suffix="%" triggerKey={replayKey} />
              </div>
              <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">Model: {bestAcc.model}</div>
            </div>

            <div className="glass-card p-5">
              <div className="flex items-center justify-between text-xs font-semibold uppercase text-slate-500 dark:text-slate-400">
                <span>Unseen-Video Acc</span>
                <Gauge className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
              </div>
              <div className="mt-2 font-mono text-3xl font-bold text-emerald-600 dark:text-emerald-400">
                <CountUp
                  value={(bestUnseen.unseen_video_accuracy ?? 0) * 100}
                  decimals={2}
                  suffix="%"
                  triggerKey={replayKey}
                />
              </div>
              <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">Model: {bestUnseen.model}</div>
            </div>

            <div className="glass-card p-5">
              <div className="flex items-center justify-between text-xs font-semibold uppercase text-slate-500 dark:text-slate-400">
                <span>Suy luận Nhanh nhất</span>
                <Zap className="h-4 w-4 text-amber-500" />
              </div>
              <div className="mt-2 font-mono text-3xl font-bold text-amber-600 dark:text-amber-400">
                <CountUp value={fastest.inference_latency_ms} decimals={3} suffix=" ms" triggerKey={replayKey} />
              </div>
              <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">Model: {fastest.model}</div>
            </div>

            <div className="glass-card p-5">
              <div className="flex items-center justify-between text-xs font-semibold uppercase text-slate-500 dark:text-slate-400">
                <span>Số lớp Từ vựng</span>
                <Layers className="h-4 w-4 text-indigo-500" />
              </div>
              <div className="mt-2 font-mono text-3xl font-bold">
                <CountUp value={models[0].num_classes} decimals={0} triggerKey={replayKey} />
              </div>
              <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">4,362 video gốc</div>
            </div>
          </div>
        )}
      </ScrollReveal>

      {/* Animated Charts (replays bar growth every time scrolled into view) */}
      <ScrollReveal delayMs={100}>
        {(replayKey) => (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="glass-card p-5">
              <h3 className="mb-4 text-base font-semibold">
                So sánh Accuracy, Macro-F1 & Unseen-Video Acc (%)
              </h3>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart key={`acc-${replayKey}`} data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.2} />
                    <XAxis dataKey="model" tick={{ fontSize: 12 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Accuracy" fill="#2563EB" radius={[6, 6, 0, 0]} animationDuration={900} />
                    <Bar dataKey="Macro-F1" fill="#06B6D4" radius={[6, 6, 0, 0]} animationDuration={1100} />
                    <Bar dataKey="Unseen Acc" fill="#10B981" radius={[6, 6, 0, 0]} animationDuration={1300} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-card p-5">
              <h3 className="mb-4 text-base font-semibold">Độ trễ suy luận trung bình (ms / mẫu)</h3>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart key={`lat-${replayKey}`} data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.2} />
                    <XAxis dataKey="model" tick={{ fontSize: 12 }} />
                    <YAxis tick={{ fontSize: 12 }} />
                    <Tooltip />
                    <Bar
                      dataKey="Latency (ms)"
                      fill="#F59E0B"
                      radius={[6, 6, 0, 0]}
                      animationDuration={1000}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}
      </ScrollReveal>

      {/* Comparison Table */}
      <ScrollReveal delayMs={150}>
        <div className="glass-card overflow-hidden">
        <div className="border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <h3 className="text-base font-semibold">Bảng chi tiết Benchmark (3,315 lớp)</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-50 text-xs uppercase text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
              <tr>
                <th className="px-5 py-3">Mô hình</th>
                <th className="px-5 py-3">Nhóm</th>
                <th className="px-5 py-3">Accuracy</th>
                <th className="px-5 py-3">Macro-F1</th>
                <th className="px-5 py-3">Unseen Acc</th>
                <th className="px-5 py-3">Latency</th>
                <th className="px-5 py-3">Dung lượng</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {models.map((m) => (
                <tr key={m.model} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                  <td className="px-5 py-3 font-semibold">{m.model}</td>
                  <td className="px-5 py-3 text-slate-500 dark:text-slate-400">{m.family}</td>
                  <td className="px-5 py-3 font-mono">{(m.accuracy * 100).toFixed(2)}%</td>
                  <td className="px-5 py-3 font-mono">{(m.f1_macro * 100).toFixed(2)}%</td>
                  <td className="px-5 py-3 font-mono">
                    {m.unseen_video_accuracy != null
                      ? `${(m.unseen_video_accuracy * 100).toFixed(2)}%`
                      : "—"}
                  </td>
                  <td className="px-5 py-3 font-mono">{m.inference_latency_ms.toFixed(3)} ms</td>
                  <td className="px-5 py-3 font-mono">
                    {m.checkpoint_mb != null ? `${m.checkpoint_mb} MB` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      </ScrollReveal>
    </div>
  );
}

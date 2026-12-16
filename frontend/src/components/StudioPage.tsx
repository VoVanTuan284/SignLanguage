import { useState } from "react";
import { Cpu, Film, Image as ImageIcon, Upload, Video } from "lucide-react";
import { predictMedia } from "../api";
import type { PredictionResponse } from "../types";
import { TopKPanel } from "./TopKPanel";
import { WebcamStudio } from "./WebcamStudio";

interface StudioPageProps {
  availableModels: string[];
  apiOnline: boolean;
}

const MODEL_META: Record<string, { title: string; badge: string }> = {
  transformer: { title: "Transformer", badge: "0.021ms · 70% Unseen" },
  svm: { title: "LinearSVC", badge: "97.6% Acc · 73.8% Unseen" },
  mlp: { title: "MLP", badge: "97.2% Acc · 69.8% Unseen" },
  bilstm: { title: "BiLSTM", badge: "96.1% Acc · 60.4% Unseen" },
  random_forest: { title: "Random Forest", badge: "43.4% Acc · 980MB" },
};

type DemoTab = "webcam" | "video" | "image";

export function StudioPage({ availableModels, apiOnline }: StudioPageProps) {
  const models = availableModels.length > 0 ? availableModels : ["transformer", "svm", "mlp", "bilstm"];
  const [selectedModel, setSelectedModel] = useState<string>(
    models.includes("transformer") ? "transformer" : models[0]
  );
  const [activeTab, setActiveTab] = useState<DemoTab>("webcam");
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoPreview, setVideoPreview] = useState<string | null>(null);

  const handleUploadPredict = async (file: File | null) => {
    if (!file || !apiOnline) return;
    setLoading(true);
    setError(null);
    try {
      const res = await predictMedia(selectedModel, file, file.name, 5);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6 animate-fade-up">
      {/* Model Selector Strip */}
      <div className="glass-card p-4">
        <div className="mb-2.5 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
          <Cpu className="h-4 w-4 text-blue-600 dark:text-cyan-400" />
          <span>Chọn Kiến trúc Mô hình Suy luận (3,315 nhãn)</span>
        </div>
        <div className="flex flex-wrap gap-2">
          {models.map((m) => {
            const active = selectedModel === m;
            const meta = MODEL_META[m];
            return (
              <button
                key={m}
                type="button"
                onClick={() => setSelectedModel(m)}
                className={`flex min-h-[44px] flex-col items-start rounded-xl border px-3.5 py-2 text-left transition ${
                  active
                    ? "border-blue-600 bg-blue-600 text-white shadow-sm dark:border-cyan-500 dark:bg-cyan-500 dark:text-slate-950"
                    : "border-slate-200 bg-white text-slate-700 hover:border-blue-300 dark:border-slate-700 dark:bg-slate-800/70 dark:text-slate-200"
                }`}
              >
                <span className="text-sm font-semibold">{meta?.title ?? m}</span>
                {meta && (
                  <span
                    className={`font-mono text-[11px] ${
                      active ? "text-blue-100 dark:text-slate-900" : "text-slate-500 dark:text-slate-400"
                    }`}
                  >
                    {meta.badge}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* Mode Tabs */}
      <div className="inline-flex w-full overflow-x-auto rounded-2xl border border-slate-200 bg-white p-1.5 dark:border-slate-800 dark:bg-slate-900 sm:w-auto">
        {[
          { id: "webcam" as const, label: "Realtime Webcam", icon: Video },
          { id: "video" as const, label: "Upload Video", icon: Film },
          { id: "image" as const, label: "Upload Hình ảnh", icon: ImageIcon },
        ].map(({ id, label, icon: Icon }) => {
          const active = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => {
                setActiveTab(id);
                setError(null);
              }}
              className={`inline-flex min-h-[42px] flex-1 items-center justify-center gap-2 whitespace-nowrap rounded-xl px-4 py-2 text-sm font-semibold transition sm:flex-initial ${
                active
                  ? "bg-blue-600 text-white shadow-sm dark:bg-cyan-500 dark:text-slate-950"
                  : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"
              }`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </button>
          );
        })}
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700 dark:border-rose-900/60 dark:bg-rose-950/50 dark:text-rose-300">
          {error}
        </div>
      )}

      {/* Main Responsive 2-Column Workspace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="glass-card p-5 lg:col-span-7">
          {activeTab === "webcam" && (
            <WebcamStudio
              modelName={selectedModel}
              apiOnline={apiOnline}
              onResult={setResult}
              onLoadingChange={setLoading}
              onError={setError}
            />
          )}

          {activeTab === "video" && (
            <div className="space-y-4">
              <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-300 bg-slate-50/70 p-6 text-center transition hover:border-blue-500 dark:border-slate-700 dark:bg-slate-800/40">
                <Upload className="mb-2 h-7 w-7 text-blue-600 dark:text-cyan-400" />
                <span className="text-sm font-semibold">Chọn video ký hiệu (.mp4, .avi, .mov, .webm)</span>
                <span className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                  Hệ thống tự động lấy mẫu đều 30 khung hình để suy luận
                </span>
                <input
                  type="file"
                  accept="video/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    setVideoFile(f);
                    setVideoPreview(f ? URL.createObjectURL(f) : null);
                  }}
                />
              </label>

              {videoPreview && (
                <video src={videoPreview} controls className="aspect-video w-full rounded-xl bg-black" />
              )}

              <button
                type="button"
                disabled={!videoFile || !apiOnline || loading}
                onClick={() => handleUploadPredict(videoFile)}
                className="inline-flex min-h-[44px] w-full items-center justify-center rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loading ? "Đang trích xuất 30 khung hình & suy luận..." : "Nhận diện từ Video"}
              </button>
            </div>
          )}

          {activeTab === "image" && (
            <div className="space-y-4">
              <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-300 bg-slate-50/70 p-6 text-center transition hover:border-blue-500 dark:border-slate-700 dark:bg-slate-800/40">
                <Upload className="mb-2 h-7 w-7 text-blue-600 dark:text-cyan-400" />
                <span className="text-sm font-semibold">Chọn hình ảnh ký hiệu (.jpg, .png, .bmp)</span>
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    setImageFile(f);
                    setImagePreview(f ? URL.createObjectURL(f) : null);
                  }}
                />
              </label>

              {imagePreview && (
                <img
                  src={imagePreview}
                  alt="Preview"
                  className="mx-auto max-h-72 rounded-xl border border-slate-200 object-contain dark:border-slate-700"
                />
              )}

              <button
                type="button"
                disabled={!imageFile || !apiOnline || loading}
                onClick={() => handleUploadPredict(imageFile)}
                className="inline-flex min-h-[44px] w-full items-center justify-center rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loading ? "Đang trích xuất landmarks & suy luận..." : "Nhận diện từ Hình ảnh"}
              </button>
            </div>
          )}
        </div>

        <div className="lg:col-span-5">
          <TopKPanel result={result} loading={loading} />
        </div>
      </div>
    </div>
  );
}

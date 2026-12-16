import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, FlipHorizontal2, Hand, Play, RefreshCw, Sliders, Square, Video, VideoOff } from "lucide-react";
import { fetchPreviewLandmarks, predictFrameBatch } from "../api";
import type { PredictionResponse, PreviewLandmarks } from "../types";

interface WebcamStudioProps {
  modelName: string;
  apiOnline: boolean;
  onResult: (res: PredictionResponse) => void;
  onLoadingChange: (loading: boolean) => void;
  onError: (msg: string | null) => void;
}

const WINDOW_SIZE = 30;
const STEP_SIZE = 10;
const MIN_HAND_FRAME_RATIO = 0.35;

const POSE_EDGES: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
];

const HAND_EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

function drawSkeletonOverlay(
  canvas: HTMLCanvasElement | null,
  landmarks: PreviewLandmarks | null | undefined,
  mirror: boolean
) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!landmarks) return;

  const mapX = (x: number) => (mirror ? (1 - x) * canvas.width : x * canvas.width);
  const mapY = (y: number) => y * canvas.height;

  if (landmarks.pose.length > 0) {
    ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
    ctx.lineWidth = 2.5;
    for (const [a, b] of POSE_EDGES) {
      const pa = landmarks.pose[a];
      const pb = landmarks.pose[b];
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo(mapX(pa[0]), mapY(pa[1]));
      ctx.lineTo(mapX(pb[0]), mapY(pb[1]));
      ctx.stroke();
    }
    ctx.fillStyle = "#38BDF8";
    for (const pt of landmarks.pose) {
      ctx.beginPath();
      ctx.arc(mapX(pt[0]), mapY(pt[1]), 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  for (const hand of landmarks.hands) {
    ctx.strokeStyle = "rgba(16, 185, 129, 0.95)";
    ctx.lineWidth = 2.5;
    for (const [a, b] of HAND_EDGES) {
      const pa = hand[a];
      const pb = hand[b];
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo(mapX(pa[0]), mapY(pa[1]));
      ctx.lineTo(mapX(pb[0]), mapY(pb[1]));
      ctx.stroke();
    }
    ctx.fillStyle = "#34D399";
    for (const pt of hand) {
      ctx.beginPath();
      ctx.arc(mapX(pt[0]), mapY(pt[1]), 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

export function WebcamStudio({
  modelName,
  apiOnline,
  onResult,
  onLoadingChange,
  onError,
}: WebcamStudioProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const bufferRef = useRef<Blob[]>([]);
  const framesSinceInferRef = useRef(0);
  const inFlightPredictRef = useRef(false);
  const inFlightPreviewRef = useRef(false);

  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [isRecognizing, setIsRecognizing] = useState(false);
  const [mirror, setMirror] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [minConfidence, setMinConfidence] = useState(0.15);
  const [bufferCount, setBufferCount] = useState(0);
  const [statusMessage, setStatusMessage] = useState<{
    kind: "idle" | "ok" | "warn";
    text: string;
  }>({ kind: "idle", text: "Đang chờ camera..." });

  const stopStream = useCallback(() => {
    bufferRef.current = [];
    framesSinceInferRef.current = 0;
    setBufferCount(0);
    setIsRecognizing(false);
    onLoadingChange(false);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    drawSkeletonOverlay(overlayRef.current, null, mirror);
    setIsStreaming(false);
    setStatusMessage({ kind: "idle", text: "Camera đã tắt" });
  }, [mirror, onLoadingChange]);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const all = await navigator.mediaDevices.enumerateDevices();
    const cams = all.filter((d) => d.kind === "videoinput");
    setDevices(cams);
    if (cams.length > 0 && !selectedDeviceId) {
      setSelectedDeviceId(cams[0].deviceId);
    }
  }, [selectedDeviceId]);

  const startStream = useCallback(
    async (deviceId?: string) => {
      if (!navigator.mediaDevices?.getUserMedia) {
        onError("Trình duyệt không hỗ trợ truy cập Camera (yêu cầu HTTPS hoặc localhost).");
        return;
      }
      stopStream();
      onError(null);
      try {
        const constraints: MediaStreamConstraints = {
          video: deviceId
            ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
            : { width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        };
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        setIsStreaming(true);
        setStatusMessage({
          kind: "idle",
          text: "Camera sẵn sàng — Nhấn 'Bắt đầu nhận diện' để phân tích liên tục",
        });
        await refreshDevices();
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        onError(`Không thể mở Camera: ${message}. Hãy cấp quyền Camera trên trình duyệt.`);
      }
    },
    [onError, refreshDevices, stopStream]
  );

  const toggleRecognition = useCallback(() => {
    if (!isStreaming) return;
    bufferRef.current = [];
    framesSinceInferRef.current = 0;
    setBufferCount(0);
    onError(null);
    setIsRecognizing((prev) => {
      const next = !prev;
      if (next) {
        setStatusMessage({ kind: "warn", text: `Đang nạp cửa sổ trượt (0/${WINDOW_SIZE})...` });
      } else {
        onLoadingChange(false);
        setStatusMessage({
          kind: "idle",
          text: "Đã tạm dừng — Nhấn 'Bắt đầu nhận diện' để phân tích liên tục",
        });
      }
      return next;
    });
  }, [isStreaming, onError, onLoadingChange]);
  useEffect(() => {
    startStream();
    return () => stopStream();
  }, [startStream, stopStream]);

  const evaluateResponse = useCallback(
    (res: PredictionResponse) => {
      const handRatio = res.hand_frame_ratio ?? (res.hands_detected ? 1 : 0);
      const hasEnoughLandmarks = res.hands_detected && handRatio >= MIN_HAND_FRAME_RATIO;

      if (!hasEnoughLandmarks) {
        setStatusMessage({
          kind: "warn",
          text: `Không đủ điểm khớp bàn tay (${Math.round(handRatio * 100)}% < ${Math.round(
            MIN_HAND_FRAME_RATIO * 100
          )}%) — Hãy đưa tay rõ vào khung hình`,
        });
        return;
      }

      if (res.confidence < minConfidence) {
        setStatusMessage({
          kind: "warn",
          text: `Độ tin cậy thấp (${(res.confidence * 100).toFixed(1)}% < ngưỡng ${Math.round(
            minConfidence * 100
          )}%) — Hãy làm rõ động tác hơn`,
        });
        return;
      }

      setStatusMessage({
        kind: "ok",
        text: `Đủ điểm khớp (${Math.round(handRatio * 100)}% tay · Pose ${
          res.pose_detected ? "OK" : "Thiếu"
        }) · Đang nhận diện liên tục`,
      });
      onResult(res);
    },
    [minConfidence, onResult]
  );

  // Continuous live skeleton preview loop (~5 FPS) + Sliding Window inference loop
  useEffect(() => {
    if (!isStreaming || !apiOnline) return;

    const captureCanvas = document.createElement("canvas");
    captureCanvas.width = 320;
    captureCanvas.height = 240;
    const ctx = captureCanvas.getContext("2d");

    let tickCount = 0;
    const intervalId = window.setInterval(async () => {
      const video = videoRef.current;
      if (!video || !ctx || video.videoWidth === 0) return;

      ctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      const blob = await new Promise<Blob | null>((resolve) =>
        captureCanvas.toBlob(resolve, "image/jpeg", 0.75)
      );
      if (!blob) return;

      tickCount += 1;

      // 1) Continuous live skeleton overlay every ~250ms (every 3 ticks)
      if (showSkeleton) {
        if (tickCount % 3 === 0 && !inFlightPreviewRef.current) {
          inFlightPreviewRef.current = true;
          fetchPreviewLandmarks(blob)
            .then((lms) => drawSkeletonOverlay(overlayRef.current, lms, mirror))
            .catch(() => {})
            .finally(() => {
              inFlightPreviewRef.current = false;
            });
        }
      } else {
        drawSkeletonOverlay(overlayRef.current, null, mirror);
      }

      // 2) Continuous Sliding Window buffer (30 frames, infer every 10 frames)
      if (!isRecognizing) return;

      const buf = bufferRef.current;
      buf.push(blob);
      if (buf.length > WINDOW_SIZE) buf.shift();
      setBufferCount(buf.length);
      framesSinceInferRef.current += 1;

      if (buf.length < WINDOW_SIZE) {
        setStatusMessage({
          kind: "warn",
          text: `Đang nạp cửa sổ trượt (${buf.length}/${WINDOW_SIZE} khung hình)...`,
        });
        return;
      }

      if (framesSinceInferRef.current >= STEP_SIZE && !inFlightPredictRef.current) {
        framesSinceInferRef.current = 0;
        inFlightPredictRef.current = true;
        onLoadingChange(true);
        const windowSnapshot = [...buf];
        try {
          const res = await predictFrameBatch(modelName, windowSnapshot, 5);
          evaluateResponse(res);
          onError(null);
        } catch (err) {
          onError(err instanceof Error ? err.message : String(err));
        } finally {
          inFlightPredictRef.current = false;
          onLoadingChange(false);
        }
      }
    }, 85);

    return () => window.clearInterval(intervalId);
  }, [apiOnline, evaluateResponse, isRecognizing, isStreaming, mirror, modelName, onError, onLoadingChange, showSkeleton]);

  return (
    <div className="space-y-4">
      {/* Camera Device Controls */}
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex min-w-[200px] flex-1 items-center gap-2">
          <select
            aria-label="Chọn thiết bị Camera"
            value={selectedDeviceId}
            onChange={(e) => {
              setSelectedDeviceId(e.target.value);
              startStream(e.target.value);
            }}
            className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm font-medium text-slate-800 outline-none transition focus:border-blue-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
          >
            {devices.length === 0 ? (
              <option value="">Camera mặc định</option>
            ) : (
              devices.map((cam, idx) => (
                <option key={cam.deviceId || idx} value={cam.deviceId}>
                  {cam.label || `Camera ${idx + 1}`}
                </option>
              ))
            )}
          </select>
          <button
            type="button"
            onClick={() => refreshDevices()}
            title="Quét lại danh sách Camera"
            className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
          >
            <RefreshCw className="h-4 w-4" />
          </button>
        </div>

        <button
          type="button"
          onClick={() => setMirror((m) => !m)}
          className={`inline-flex min-h-[42px] items-center gap-1.5 rounded-xl border px-3 py-2 text-sm font-semibold transition ${
            mirror
              ? "border-blue-600 bg-blue-50 text-blue-700 dark:border-cyan-500 dark:bg-cyan-950/50 dark:text-cyan-300"
              : "border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
          }`}
        >
          <FlipHorizontal2 className="h-4 w-4" />
          Lật gương
        </button>

        <button
          type="button"
          onClick={toggleRecognition}
          disabled={!isStreaming || !apiOnline}
          className={`inline-flex min-h-[42px] items-center gap-1.5 rounded-xl px-4 py-2 text-sm font-semibold transition disabled:cursor-not-allowed disabled:opacity-50 ${
            isRecognizing
              ? "bg-amber-500 text-slate-950 hover:bg-amber-600"
              : "bg-emerald-600 text-white hover:bg-emerald-700"
          }`}
        >
          {isRecognizing ? <Square className="h-4 w-4 fill-current" /> : <Play className="h-4 w-4 fill-current" />}
          {isRecognizing ? "Dừng nhận diện" : "Bắt đầu nhận diện"}
        </button>

        <button
          type="button"
          onClick={() => (isStreaming ? stopStream() : startStream(selectedDeviceId))}
          className={`inline-flex min-h-[42px] items-center gap-1.5 rounded-xl px-4 py-2 text-sm font-semibold transition ${
            isStreaming
              ? "bg-rose-50 text-rose-700 hover:bg-rose-100 dark:bg-rose-950/60 dark:text-rose-300"
              : "bg-blue-600 text-white hover:bg-blue-700"
          }`}
        >
          {isStreaming ? <VideoOff className="h-4 w-4" /> : <Video className="h-4 w-4" />}
          {isStreaming ? "Tắt Camera" : "Bật Camera"}
        </button>
      </div>

      {/* Live Video Preview + Synchronized 4:3 Skeleton Canvas */}
      <div className="relative overflow-hidden rounded-2xl border border-slate-200 bg-slate-950 dark:border-slate-800">
        <video
          ref={videoRef}
          playsInline
          muted
          className={`aspect-[4/3] w-full object-fill transition-transform duration-200 ${
            mirror ? "-scale-x-100" : ""
          }`}
        />
        <canvas
          ref={overlayRef}
          width={640}
          height={480}
          className="pointer-events-none absolute inset-0 h-full w-full"
        />

        <div className="absolute left-3 right-3 top-3 flex flex-wrap items-center justify-between gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold backdrop-blur-md ${
              statusMessage.kind === "ok"
                ? "bg-emerald-500/90 text-white"
                : statusMessage.kind === "warn"
                ? "bg-amber-500/90 text-slate-950"
                : "bg-slate-800/80 text-slate-200"
            }`}
          >
            {statusMessage.kind === "warn" ? (
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            ) : (
              <Hand className="h-3.5 w-3.5 shrink-0" />
            )}
            <span>{statusMessage.text}</span>
          </span>

          {isStreaming && (
            <span className="rounded-full bg-slate-900/75 px-2.5 py-1 font-mono text-[11px] font-semibold text-cyan-300 backdrop-blur-md">
              {isRecognizing ? `Sliding Window: ${bufferCount}/${WINDOW_SIZE}` : "Chế độ chờ"}
            </span>
          )}
        </div>
      </div>

      {/* Controls: Skeleton Overlay Toggle + Confidence Threshold */}
      <div className="space-y-3 rounded-xl bg-slate-100/80 p-4 dark:bg-slate-800/60">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="flex cursor-pointer items-center gap-2 text-sm font-medium">
            <input
              type="checkbox"
              checked={showSkeleton}
              onChange={(e) => setShowSkeleton(e.target.checked)}
              className="h-4 w-4 rounded border-slate-300 text-emerald-600 focus:ring-emerald-500"
            />
            <span>Hiển thị khung xương liên tục (mặc định bật)</span>
          </label>
          <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
            Nhận diện tự động mỗi {STEP_SIZE} frames
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3 border-t border-slate-200/80 pt-3 dark:border-slate-700/80">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-600 dark:text-slate-300">
            <Sliders className="h-3.5 w-3.5" />
            <span>Ngưỡng tin cậy tối thiểu:</span>
          </div>
          <input
            type="range"
            min={5}
            max={80}
            step={5}
            value={Math.round(minConfidence * 100)}
            onChange={(e) => setMinConfidence(Number(e.target.value) / 100)}
            className="h-2 flex-1 cursor-pointer accent-blue-600"
          />
          <span className="w-12 text-right font-mono text-xs font-bold text-blue-700 dark:text-cyan-400">
            {Math.round(minConfidence * 100)}%
          </span>
        </div>
      </div>
    </div>
  );
}

import type { HealthResponse, PredictionResponse, PreviewLandmarks, ReportsPayload } from "./types";

const API_BASE = "/api/v1";

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json();
}

export async function fetchReports(): Promise<ReportsPayload> {
  const res = await fetch(`${API_BASE}/reports`);
  if (!res.ok) {
    throw new Error(`Reports fetch failed (${res.status})`);
  }
  return res.json();
}

export async function predictMedia(
  modelName: string,
  file: Blob,
  filename: string,
  topK = 5
): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("model_name", modelName);
  formData.append("top_k", String(topK));
  formData.append("file", file, filename);

  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `Prediction failed (${res.status})`);
  }
  return res.json();
}

export async function predictFrameBatch(
  modelName: string,
  frames: Blob[],
  topK = 5
): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("model_name", modelName);
  formData.append("top_k", String(topK));
  frames.forEach((blob, idx) => {
    formData.append("files", blob, `frame_${idx}.jpg`);
  });

  const res = await fetch(`${API_BASE}/predict_frames`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `Batch prediction failed (${res.status})`);
  }
  return res.json();
}

export async function fetchPreviewLandmarks(frame: Blob): Promise<PreviewLandmarks> {
  const formData = new FormData();
  formData.append("file", frame, "preview.jpg");
  const res = await fetch(`${API_BASE}/landmarks_preview`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    throw new Error(`Preview failed (${res.status})`);
  }
  return res.json();
}

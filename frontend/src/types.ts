export interface TopKItem {
  label: string;
  confidence: number;
}

export interface PreviewLandmarks {
  pose: [number, number][];
  hands: [number, number][][];
}

export interface PredictionResponse {
  model_name: string;
  predicted_label: string;
  confidence: number;
  inference_time_ms: number;
  landmarks_detected: boolean;
  hands_detected: boolean;
  pose_detected?: boolean;
  hand_frame_ratio?: number;
  preview_landmarks?: PreviewLandmarks | null;
  top_k: TopKItem[];
}

export interface HealthResponse {
  status: string;
  available_models: string[];
}

export interface ModelBenchmark {
  model: string;
  family: string;
  num_classes: number;
  evaluation_mode?: string;
  accuracy: number;
  unseen_video_accuracy?: number | null;
  f1_macro: number;
  precision_macro: number;
  recall_macro: number;
  inference_latency_ms: number;
  checkpoint_mb?: number | null;
}

export interface ReportsPayload {
  eda_summary: Record<string, unknown>;
  models: ModelBenchmark[];
}

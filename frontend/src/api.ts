export interface PredictionItem {
  class_name: string;
  class_index: number;
  confidence: number;
}

export interface ClassifyResponse {
  predicted_class: string;
  predicted_index: number;
  confidence: number;
  top5: PredictionItem[];
  original_image: string;
  gradcam_overlay: string;
  gradcam_heatmap: string;
  input_size: [number, number];
  inference_ms: number;
}

export interface SampleItem {
  class_name: string;
  label: number;
  url: string;
  test_index?: number | null;
}

export interface MetricsResponse {
  model_name: string;
  parameter_count: number;
  feature_map_shape: number[];
  input_size: number;
  mean: number[];
  std: number[];
  class_names: string[];
  dataset: {
    name: string;
    train_size: number;
    val_size: number;
    test_size: number;
  };
  training: {
    seed: number;
    epochs: number;
    batch_size: number;
    optimizer: string;
    weight_decay: number;
    scheduler: string;
    learning_rate: number;
    augmentation: string[];
    device: string;
    training_seconds: number;
  };
  best_val_epoch: number;
  best_val_accuracy: number;
  test_accuracy: number;
  test_loss: number;
  onnx_size_mb: number;
  onnx_parity_max_diff: number;
  history: {
    train_loss: number[];
    val_loss: number[];
    train_acc: number[];
    val_acc: number[];
    lr?: number[];
  };
  confusion_matrix: number[][];
  samples?: {
    class_name: string;
    label: number;
    test_index: number;
    file: string;
  }[];
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const res = await fetch('/api/metrics');
  if (!res.ok) {
    throw new Error('Could not load model metrics from the server.');
  }
  return res.json();
}

export async function fetchSamples(): Promise<SampleItem[]> {
  const res = await fetch('/api/samples');
  if (!res.ok) {
    throw new Error('Could not load sample images.');
  }
  return res.json();
}

export async function classifyFile(file: File): Promise<ClassifyResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch('/api/classify', {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) {
    let message = `Request failed (${res.status}).`;
    try {
      const payload = await res.json();
      if (payload?.detail) {
        message = payload.detail;
      }
    } catch {
      // Keep fallback message
    }
    throw new Error(message);
  }
  return res.json();
}

export function formatClassLabel(name: string): string {
  return name.charAt(0).toUpperCase() + name.slice(1);
}

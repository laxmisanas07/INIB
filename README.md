# CIFAR-10 Image Classification Web App

A production-ready image classification web application built for **Task 1 (Image Classification)** of the **INTERN INFOBYTE Artificial Intelligence Internship**.

It pairs a compact PyTorch residual CNN (`CompactCIFARResNet`, **2.80M parameters**, **91.25% test accuracy**) exported as a single self-contained ONNX file with a slim **FastAPI + ONNX Runtime** backend (no PyTorch in production, runs within 512 MB RAM) and a responsive **React + Vite + Tailwind CSS + Recharts** frontend featuring **Grad-CAM** visual explanations.

- **Live Demo**: https://inib-sage.vercel.app/
- **GitHub Repository**: https://github.com/laxmisanas07/INIB

> **Scope note:** This model is trained exclusively on **CIFAR-10** and only knows 10 classes: `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, and `truck`. Any uploaded image outside these classes will be mapped to the closest of the 10 classes.

---

## Features

- **Classify Tab**:
  - Drag-and-drop or file picker upload (JPEG, PNG, WebP, BMP, GIF; max **4 MB**; validated by MIME type, size, and Pillow image decode).
  - 10 one-click official CIFAR-10 test samples (one per class).
  - **Top-5 confidence bar chart** (Recharts) and latency/input-size summary.
  - Interactive **Grad-CAM toggle** (`Original` / `Overlay` / `Heatmap` views).
  - Loading and error states (includes notice about free-tier cold starts).
- **Model Performance Tab**:
  - Real per-epoch **train vs. validation accuracy & loss** line charts.
  - Summary KPIs (test accuracy, best validation accuracy, parameter count, ONNX file size, dataset split).
  - Interactive **10×10 test confusion matrix** heatmap with hover counts and row percentages.
- **About Tab**:
  - Model architecture, dataset split, training configuration, GAP Grad-CAM explanation, and 10-class scope notice.
- **UI & UX**:
  - Responsive layout tested on desktop and mobile widths.
  - Persisted **dark/light mode** toggle.
  - Persistent footer on every page with GitHub and LinkedIn links.

---

## Model Architecture & Training

`CompactCIFARResNet` is designed for `32×32` CIFAR-10 images and keeps the final residual stage at `8×8` spatial resolution for sharper Grad-CAM localization:

| Component | Details |
| :--- | :--- |
| Stem | `Conv2d(3 → 32, 3×3, stride=1, padding=1)` + BatchNorm + ReLU (no max pooling) |
| Stage 1 | 2 × `BasicBlock(32 → 32, stride=1)` → `32×32` |
| Stage 2 | 2 × `BasicBlock(32 → 64, stride=2)` → `16×16` |
| Stage 3 | 2 × `BasicBlock(64 → 128, stride=2)` → `8×8` |
| Stage 4 | 2 × `BasicBlock(128 → 256, stride=1)` → `8×8` (preserves spatial detail for Grad-CAM) |
| Head | `AdaptiveAvgPool2d(1×1)` → `Linear(256 → 10)` |
| **Trainable Parameters** | **2,797,610** (< 3M limit) |

### Dataset & Training Configuration

- **Dataset**: Official CIFAR-10 (`45,000` stratified train / `5,000` stratified validation / `10,000` held-out test; test set used **only once** after selecting the best validation checkpoint).
- **Seed**: `42`
- **Augmentation (train only)**: `RandomCrop(32, padding=4)` + `RandomHorizontalFlip()`
- **Normalization**: `mean = (0.4914, 0.4822, 0.4465)`, `std = (0.2470, 0.2435, 0.2616)`
- **Optimizer & Scheduler**: `SGD (momentum=0.9, nesterov=True, weight_decay=5e-4)` + `OneCycleLR (max_lr=0.15)` for `20` epochs (`batch_size=256`) on an NVIDIA GeForce RTX 3050 6GB Laptop GPU (`415.8s`).
- **ONNX Export**: Single self-contained `ml/artifacts/model.onnx` (`10.67 MB`, opset 17, IR v8) with two outputs: `logits` and `feature_maps` (`[B, 256, 8, 8]`). Verified against PyTorch with max absolute numerical difference **`1.67e-06`**.

---

## Real Results

All metrics below are generated directly from `ml/artifacts/metrics.json` (no fabricated numbers):

| Metric | Value |
| :--- | :--- |
| **Best Validation Accuracy** | **91.88%** (epoch 20) |
| **Held-Out Test Accuracy** | **91.25%** (`9,125 / 10,000`) |
| **Held-Out Test Loss** | **0.2713** |
| **Trainable Parameters** | `2,797,610` |
| **ONNX Model Size** | `10.67 MB` |
| **PyTorch ↔ ONNX Max Diff** | `1.67e-06` |

### Per-Class Test Accuracy (1,000 test images per class)

| Class | Correct / 1000 | Accuracy |
| :--- | :---: | :---: |
| Airplane | 927 / 1000 | 92.7% |
| Automobile | 964 / 1000 | 96.4% |
| Bird | 871 / 1000 | 87.1% |
| Cat | 810 / 1000 | 81.0% |
| Deer | 930 / 1000 | 93.0% |
| Dog | 864 / 1000 | 86.4% |
| Frog | 944 / 1000 | 94.4% |
| Horse | 919 / 1000 | 91.9% |
| Ship | 953 / 1000 | 95.3% |
| Truck | 943 / 1000 | 94.3% |

---

## How GAP + Linear Grad-CAM Works

Because `CompactCIFARResNet` ends in **Global Average Pooling (GAP)** directly followed by a **single linear layer**, the class logit $y_c$ is strictly linear in the spatial average of the final convolutional feature maps $F_k \in \mathbb{R}^{H \times W}$:

$$y_c = \sum_{k=1}^{C} w_{c,k} \left( \frac{1}{HW} \sum_{i,j} F_k(i,j) \right) + b_c$$

Differentiating with respect to each feature map gives:

$$\frac{\partial y_c}{\partial F_k(i,j)} = \frac{w_{c,k}}{HW}$$

The gradient weights are constant across spatial positions and proportional to the linear layer weights $w_{c,k}$ saved in `ml/artifacts/classifier_weights.npz`. Therefore, exact Grad-CAM can be computed purely in NumPy at inference time without PyTorch or backpropagation:

$$\text{CAM}_c(i,j) = \text{normalize}\!\left(\operatorname{ReLU}\!\left(\sum_{k=1}^{C} w_{c,k} \cdot F_k(i,j)\right)\right)$$

The resulting `8×8` activation map is upsampled with bicubic interpolation, colored with a jet ramp in pure NumPy, and alpha-blended onto the input image.

---

## Project Structure

```text
INIB/
├── ml/
│   ├── train_cifar10.py            # Training, held-out eval, ONNX & sample export
│   └── artifacts/                  # Tracked in git
│       ├── model.onnx              # Self-contained ONNX (logits + feature_maps)
│       ├── classifier_weights.npz  # Linear weights & bias for GAP Grad-CAM
│       ├── metrics.json            # Real curves, test acc, 10x10 matrix
│       └── samples/                # 10 CIFAR-10 test images (1 per class)
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI endpoints + SPA static serving
│   │   ├── model.py                # ONNX Runtime inference + GAP Grad-CAM
│   │   └── schemas.py              # Pydantic response schemas
│   └── tests/
│       └── test_api.py             # pytest suite (9 tests)
├── frontend/                       # React + Vite + Tailwind + Recharts SPA
├── docs/screenshots/               # Local verification screenshots
├── api/
│   └── index.py                    # Vercel Python serverless entrypoint
├── vercel.json                     # Vercel config (Vite build + FastAPI /api/*)
├── .vercelignore                   # Excludes training data/venv from Vercel bundle
├── Dockerfile                      # Multi-stage build (runs on ${PORT:-7860})
├── requirements.txt                # Slim runtime deps (no PyTorch)
└── requirements-train.txt          # Training/export deps
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check and model-loaded status |
| `GET` | `/api/metrics` | Returns `ml/artifacts/metrics.json` |
| `GET` | `/api/samples` | Lists the 10 CIFAR-10 test sample images |
| `GET` | `/api/samples/{class_name}` | Returns the PNG sample image for a class |
| `POST` | `/api/classify` | Accepts multipart `file` (max 4 MB), returns Top-5 predictions + base64 Grad-CAM images |

---

## Local Setup

### 1. Run Backend & Frontend (Production Integrated Mode)

```bash
# Create virtual environment and install slim runtime dependencies
python -m venv .venv
.venv\Scripts\activate      # Windows (or: source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

# Build frontend
cd frontend
npm ci
npm run build
cd ..

# Start FastAPI server (serves both API and built React SPA)
uvicorn backend.app.main:app --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860`.

### 2. Run Tests

```bash
pip install pytest httpx
pytest -v backend/tests/test_api.py
```

### 3. Re-train Model (Optional)

```bash
pip install -r requirements-train.txt
python ml/train_cifar10.py --epochs 20 --batch-size 256 --lr 0.15 --seed 42
```

### 4. Run with Docker

```bash
docker build -t cifar10-classifier .
docker run -p 7860:7860 cifar10-classifier
```

---

## Screenshots

### Classify Tab (Dark & Light Mode)
![Classify tab in dark mode showing Frog prediction with Grad-CAM overlay and Top-5 chart](docs/screenshots/classify-dark.png)
![Classify tab in light mode showing Automobile prediction with Grad-CAM overlay and Top-5 chart](docs/screenshots/classify-light.png)

### Model Performance Tab (Curves & 10×10 Confusion Matrix)
![Model Performance tab in dark mode](docs/screenshots/performance-dark.png)
![Model Performance tab in light mode](docs/screenshots/performance-light.png)

### About Tab & Mobile Responsive View
![About tab in dark mode](docs/screenshots/about-dark.png)

<p align="center">
  <img src="docs/screenshots/mobile-classify.png" alt="Mobile view of Classify tab (390x844)" width="280" />
  <img src="docs/screenshots/mobile-performance.png" alt="Mobile view of Model Performance tab (390x844)" width="280" />
</p>

---

## Author & Internship

**Laxmi Sanas** | Artificial Intelligence Intern — **INTERN INFOBYTE** (`10 Nov 2026 – 10 Dec 2026`)
Task 1: Image Classification (CIFAR-10)

- **GitHub**: https://github.com/laxmisanas07
- **LinkedIn**: https://linkedin.com/in/laxmisanas07

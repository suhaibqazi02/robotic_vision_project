# Real-Time Object Detection for Basic Robotic Vision

A full-stack, enterprise-grade AI-powered robotic vision system that detects and classifies indoor objects in real-time using a live webcam feed. Built with YOLOv8 for detection, Flask for the web backend, and a Grafana-inspired monitoring dashboard with live system diagnostics, telemetry logging, and runtime configuration controls.

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| **Language** | Python 3.13 |
| **ML Framework** | Ultralytics YOLOv8 (Nano) |
| **Computer Vision** | OpenCV (`cv2`) |
| **Web Server** | Flask |
| **Frontend** | HTML5, Vanilla CSS, JavaScript, Chart.js |
| **System Monitoring** | psutil |
| **Dataset** | [Indoor Object Detection — Kaggle](https://www.kaggle.com/datasets/thepbordin/indoor-object-detection) |
| **GPU Training** | Google Colab (NVIDIA T4 GPU) |

---

## 📂 Project Structure

```
robotic_vision_project/
│
├── 01_preprocess.py          # Dataset download, extraction, YAML path patching
├── 02_train.py               # YOLOv8 Nano local training (CPU, 5 epochs)
├── 03_inference.py           # Standalone OpenCV webcam inference (no web UI)
├── 04_dashboard.py           # Flask web server: video stream + diagnostics + settings
├── best.pt                   # Trained YOLOv8 model weights (from Google Colab)
├── requirements.txt          # All Python dependencies
│
├── templates/
│   └── index.html            # SPA dashboard with 3 tab views
│
├── static/
│   ├── styles.css            # Corporate dark-mode glassmorphic design system
│   └── app.js                # Chart.js graphs, tab routing, API polling, settings
│
└── data/                     # YOLO-format dataset (auto-downloaded by 01_preprocess.py)
    ├── train/                # Training images + labels
    ├── valid/                # Validation images + labels
    ├── test/                 # Test images + labels
    └── data.yaml             # Dataset config (class names, paths)
```

---

## ✨ Features

### 1. Live Telemetry View
- Real-time MJPEG video stream from the webcam with AI bounding box overlays
- Dynamic detection log showing object names, timestamps, and confidence percentages
- Live "LIVE" badge indicator and animated scanline overlay

### 2. Grafana-Style Diagnostics Dashboard
- **6 KPI Cards**: Avg FPS, Avg Inference (ms), Total Frames, Total Detections, API Calls, Active Model
- **6 Live Charts** (powered by Chart.js, 60-second rolling window):
  - CPU Usage (%)
  - RAM Usage (%)
  - Inference Latency (ms) — per-frame timing
  - Frames Per Second — real-time throughput
  - API Response Latency (ms) — endpoint performance
  - Detection Class Distribution — cumulative bar chart
- **TTL Counter**: System uptime displayed live in the header bar

### 3. Runtime Settings Panel
- **Confidence Threshold Slider**: Adjust detection sensitivity (10%–100%) live without restarting
- **Toggle Bounding Boxes**: Show/hide detection rectangles on the video stream
- **Toggle Class Labels**: Show/hide class name text overlays
- **System Info Panel**: Read-only display of model path, uptime, CPU/RAM usage

### 4. REST API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main dashboard HTML page |
| GET | `/video_feed` | MJPEG video stream |
| GET | `/api/telemetry` | Last 8 detections (JSON) |
| GET | `/api/diagnostics` | Full system metrics payload (JSON) |
| GET | `/api/settings` | Current runtime config (JSON) |
| POST | `/api/settings` | Update runtime config (JSON body) |

---

## 🚀 Complete Setup Guide

### Prerequisites
- Python 3.10 or higher
- A working laptop webcam
- A [Kaggle account](https://www.kaggle.com/) with an API token

### Step 1: Install All Dependencies
Open PowerShell/Terminal in the project root directory:
```powershell
pip install -r requirements.txt
```
This installs: `ultralytics`, `opencv-python`, `numpy`, `pandas`, `kaggle`, `flask`, `psutil`

### Step 2: Configure Kaggle API Authentication
1. Go to [Kaggle.com → Settings → API](https://www.kaggle.com/settings)
2. Click **"Create New Token"** — this downloads a `kaggle.json` file
3. Place `kaggle.json` into `C:\Users\YOUR_NAME\.kaggle\`

### Step 3: Download & Preprocess Dataset
```powershell
python 01_preprocess.py
```
This automatically downloads the 1,000+ image indoor-object dataset from Kaggle, extracts it, and patches the `data.yaml` with your local filesystem paths.

### Step 4: Train the Model

**Option A — Local CPU Training (quick test, lower accuracy)**
```powershell
python 02_train.py
```
Runs 5 epochs with reduced settings (batch=4, imgsz=320) to fit within 8GB RAM.

**Option B — Google Colab GPU Training (recommended for best results)**
1. Open [Google Colab](https://colab.research.google.com/) and create a new notebook
2. Go to **Runtime → Change runtime type → T4 GPU**
3. Run these cells in order:

```python
# Cell 1: Install & Authenticate
import os
os.environ["KAGGLE_API_TOKEN"] = "YOUR_KAGGLE_API_TOKEN_HERE"
!pip install ultralytics kaggle

# Cell 2: Download Dataset
!kaggle datasets download -d thepbordin/indoor-object-detection
!unzip -q indoor-object-detection.zip -d data

# Cell 3: Train (50 epochs, GPU accelerated)
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.train(data='/content/data/data.yaml', epochs=50, imgsz=640, batch=32, device=0,
            project='robotic_vision_runs', name='yolov8n_perfected')

# Cell 4: Download trained weights to your PC
from google.colab import files
files.download('/content/runs/detect/robotic_vision_runs/yolov8n_perfected/weights/best.pt')
```

4. Place the downloaded `best.pt` file into your project root directory on your laptop.

### Step 5: Launch the Web Dashboard
```powershell
python 04_dashboard.py
```
Open your browser to: **http://127.0.0.1:5000**

The dashboard gives you three tabs:
- **Live Telemetry** — Watch the AI detect objects in real-time
- **Diagnostics** — Monitor system performance with animated charts
- **Settings** — Adjust detection sensitivity on-the-fly

### Step 5 (Alternative): Standalone Inference
If you just want a simple OpenCV popup window without the web dashboard:
```powershell
python 03_inference.py
```
Press `q` on the video window to quit.

---

## 🌐 Sharing the Dashboard Over the Internet

To let teammates or professors view the live dashboard from their own devices (even outside your local network), use **localtunnel** to create a public URL:

### Method 1: localtunnel (Recommended — No signup required)
1. Make sure the dashboard is running (`python 04_dashboard.py`)
2. Open a **second terminal** in the project directory and run:
```powershell
npx localtunnel --port 5000
```
3. It will output a public URL like:
```
your url is: https://some-random-words.loca.lt
```
4. **Share that URL** with anyone — they can open it in their browser from anywhere in the world!

> **Note:** The first time someone visits the URL, they may see a "Friendly Reminder" page from localtunnel. They just need to click **"Click to Continue"** to access the dashboard.

### Method 2: Same Wi-Fi / Local Network
If your teammate is on the same Wi-Fi network:
1. Find your local IP by running `ipconfig` in PowerShell (look for the IPv4 address)
2. Share the URL: `http://<your-ip>:5000` (e.g., `http://192.168.18.74:5000`)

> **Important:** Both methods require your laptop to be running `04_dashboard.py` in the background. If you close the terminal or shut down your laptop, the link will go offline.

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `ultralytics` | Latest | YOLOv8 model training and inference engine |
| `opencv-python` | Latest | Webcam capture and image frame processing |
| `numpy` | Latest | Numerical array operations for image tensors |
| `pandas` | Latest | Data manipulation utilities |
| `kaggle` | Latest | Kaggle API for automated dataset download |
| `flask` | Latest | Lightweight WSGI web server for the dashboard |
| `psutil` | Latest | Cross-platform CPU/RAM system resource monitoring |

---

## 📝 Additional Documentation

For a comprehensive, line-by-line explanation of every script, UI component, and API endpoint in this project, see:
**`PROJECT_EXPLANATION.txt`**

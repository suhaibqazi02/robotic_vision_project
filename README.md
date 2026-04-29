# 🤖 Robotic Vision & Machine Learning Command Center

An end-to-end robotic vision pipeline featuring real-time object detection (YOLOv8), a MJPEG streaming dashboard, and a comprehensive suite of classical Machine Learning evaluations.

## 🌟 Key Features
- **Real-Time Detection**: Powered by YOLOv8 (Nano/Small) for low-latency indoor object recognition.
- **Web Dashboard**: Modern, glassmorphism-style Flask interface with live telemetry, diagnostics, and charts.
- **Automated Pipeline**: One-click scripts for dataset acquisition, augmentation (20k images), and training.
- **Academic ML Module**: Implementation and comparison of KNN, SVM, Decision Trees, K-Means, and Q-Learning.
- **Cloud Integration**: Specialized workflow for training on Google Colab with NVIDIA GPUs.
- **Regression Testing**: Automated quality checks to prevent model performance drops.

## 🏗️ Project Architecture
```text
├── 📂 artifacts/       # Trained model weights (best.pt)
├── 📂 reports/         # Scientific metrics, JSON logs, and PNG graphs
├── 📂 static/          # CSS (Glassmorphism), JS (Chart.js), and UI assets
├── 📂 templates/       # Flask HTML templates
├── 📂 tests/           # Unit tests for core logic
├── 🐍 vision_pipeline.py # Central hub for model logic & telemetry
└── 🐍 01 - 08 Scripts  # Functional pipeline from data to metrics
```

## 🚀 Quick Start (Local Setup)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Initialize & Train (Skip if using pre-trained weights)
```bash
python 01_preprocess.py     # Download & Augment Data
python 02_train.py          # Train on local CPU
```

### 3. Launch the System
```bash
python 04_dashboard.py      # Main Entry Point
```
Visit `http://127.0.0.1:5000` in your browser.

## 📊 Evaluation & Metrics
Run the evaluation suite to generate the academic project reports:
```bash
python 05_evaluate.py       # YOLO Quality Metrics
python 08_metrics.py        # Classic ML & RL Comparison
```
Latest results are automatically saved to `reports/PROJECT_REPORT.md`.

## 🛠️ Technology Stack
- **AI/ML**: PyTorch, Ultralytics (YOLOv8), Scikit-Learn
- **Web**: Flask, Jinja2, MJPEG Streaming
- **UI/UX**: Chart.js, Vanilla CSS (Glassmorphism), Google Fonts
- **Data**: Kaggle API, Pandas, NumPy, Matplotlib

## 📜 Documentation
- [PROJECT_REPORT.md](reports/PROJECT_REPORT.md): Detailed academic methodology and performance analysis.
- [COLAB_TRAINING.ipynb](COLAB_TRAINING.ipynb): GPU-accelerated training notebook.
- [PROJECT_GUIDE.md](PROJECT_GUIDE.md): Technical implementation deep-dive.

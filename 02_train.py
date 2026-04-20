"""
02_train.py — YOLOv8 Nano Model Training Script
================================================
Loads a pretrained YOLOv8 Nano model (yolov8n.pt) and performs transfer
learning on the local Indoor Object Detection dataset. Configured with
aggressive memory constraints (batch=4, imgsz=320, workers=0) to run
safely on an 8GB RAM CPU-only laptop without crashing.

For high-accuracy training, use Google Colab with a T4 GPU instead.
See the README.md for the Colab training instructions.

Usage:
    python 02_train.py

Output:
    Trained weights are saved to:
    robotic_vision_runs/yolov8n_indoor/weights/best.pt
"""

import os
from ultralytics import YOLO


def train_yolo_model():
    """
    Initializes the YOLOv8 Nano pretrained model and trains it on the
    local indoor-object-detection dataset for 5 epochs.
    """
    print("Initializing YOLOv8 Nano Model...")
    model = YOLO('yolov8n.pt')

    # Resolve the absolute path to data.yaml (must be patched by 01_preprocess.py first)
    data_yaml_path = os.path.abspath(os.path.join("data", "data.yaml")).replace("\\", "/")

    if not os.path.exists(data_yaml_path):
        print(f"Error: Could not find {data_yaml_path}. Run 01_preprocess.py first.")
        return

    print("\n--- Starting YOLO Local Training Sequence ---")
    print("Notice: Training on CPU will be slower. Restricting to 5 epochs.\n")

    # Training configuration optimized for low-memory environments:
    #   batch=4      → Only 4 images loaded per iteration (prevents OOM crashes)
    #   imgsz=320    → Smaller input resolution (saves ~75% memory vs 640)
    #   workers=0    → Disables multiprocessing (prevents Windows memory leaks)
    #   patience=3   → Early stopping if no improvement for 3 consecutive epochs
    model.train(
        data=data_yaml_path,
        epochs=5,
        imgsz=320,
        batch=4,
        device='cpu',
        workers=0,
        patience=3,
        project='robotic_vision_runs',
        name='yolov8n_indoor'
    )

    print("\nTraining complete! Weights saved to 'robotic_vision_runs/yolov8n_indoor/weights/'.")


if __name__ == "__main__":
    train_yolo_model()

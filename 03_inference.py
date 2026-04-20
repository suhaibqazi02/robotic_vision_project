"""
03_inference.py — Standalone Webcam Inference (No Web UI)
=========================================================
A lightweight, standalone script that opens a native OpenCV window and
runs real-time YOLOv8 object detection on the laptop's webcam feed.

This script does NOT require Flask or a browser. It is an alternative
to 04_dashboard.py for quick local testing without the web dashboard.

Controls:
    Press 'q' on the video window to quit.

Usage:
    python 03_inference.py
"""

import cv2
import os
from ultralytics import YOLO


def run_real_time_inference():
    """
    Captures live webcam frames and passes each one through the YOLOv8
    model. Detected objects are annotated with bounding boxes, class
    labels, and confidence scores directly on the video feed.
    """
    # Attempt to load the custom trained model (from Colab or local training)
    custom_model_path = "best.pt"

    if not os.path.exists(custom_model_path):
        print(f"Warning: Custom model '{custom_model_path}' not found.")
        print("Ensure you have run '02_train.py' or downloaded weights from Colab.")
        print("Falling back to the default pretrained YOLOv8n model...\n")
        model_path = "yolov8n.pt"
    else:
        model_path = custom_model_path

    print(f"Loading YOLOv8 model from -> {model_path}")
    model = YOLO(model_path)

    print("Accessing local webcam feed...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Failed to start the camera. Ensure your laptop webcam is not blocked or in use.")
        return

    print("Beginning Robotic Vision Stream. Press 'q' on the video window to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Dropped frame, continuing...")
            continue

        # YOLOv8 handles resizing and BGR-to-RGB conversion internally.
        # It accepts raw OpenCV frames directly.
        results = model(frame, verbose=False)

        # The Results object provides a .plot() method that draws all
        # bounding boxes, labels, and confidence scores onto the frame.
        annotated_frame = results[0].plot()

        cv2.imshow("Robotic Vision Object Detection - Live Stream", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("Releasing camera and safely exiting...")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_real_time_inference()

"""
03_inference.py - Standalone Webcam Inference
=============================================
Runs live object detection in a native OpenCV window without Flask.

This script now shows a lightweight decision banner so the output is easier
to explain during a demo:
  - which class was detected
  - the confidence score
  - the threshold used
  - the suggested action, if any
"""

from __future__ import annotations

import argparse

import cv2

from vision_pipeline import EnsembleDetector, recommended_action_for_class, resolve_model_weights


def draw_banner(frame, title: str, subtitle: str) -> None:
    cv2.rectangle(frame, (12, 12), (frame.shape[1] - 12, 92), (15, 23, 42), -1)
    cv2.rectangle(frame, (12, 12), (frame.shape[1] - 12, 92), (59, 130, 246), 2)
    cv2.putText(frame, title, (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (28, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (148, 163, 184), 1, cv2.LINE_AA)


def run_real_time_inference(model_id: str | None = None) -> None:
    weights = resolve_model_weights(model_id)
    print("Loading detector ensemble from -> " + ", ".join(str(weight) for weight in weights))
    detector = EnsembleDetector(weights)

    print("Accessing local webcam feed...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to start the camera. Check that the webcam is available.")
        return

    confidence_threshold = 0.25
    print("Beginning Robotic Vision Stream. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Dropped frame, continuing...")
            continue

        annotated_frame, detections = detector.predict(frame, conf=confidence_threshold, show_labels=True, show_boxes=True)

        banner_title = "No detections"
        banner_subtitle = f"Threshold: {confidence_threshold:.2f}"

        if detections:
            best_box = max(detections, key=lambda box: float(box["confidence_score"]))
            conf = float(best_box["confidence_score"])
            class_name = str(best_box["object"])
            action = recommended_action_for_class(class_name)
            banner_title = f"{class_name} | {conf * 100:.1f}%"
            banner_subtitle = f"Threshold: {confidence_threshold:.2f} | Suggested action: {action}"
            print(f"{class_name} ({conf * 100:.1f}%) -> {action}")

        draw_banner(annotated_frame, banner_title, banner_subtitle)
        cv2.imshow("Robotic Vision Object Detection - Live Stream", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    print("Releasing camera and safely exiting...")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run standalone webcam inference.")
    parser.add_argument("--model-id", type=str, default="", help="Optional model registry id to load.")
    args = parser.parse_args()
    run_real_time_inference(model_id=args.model_id or None)

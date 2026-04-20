import cv2
import os
from ultralytics import YOLO

def run_real_time_inference():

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

        results = model(frame, verbose=False)

        annotated_frame = results[0].plot()

        cv2.imshow("Robotic Vision Object Detection - Live Stream", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("Releasing camera and safely exiting...")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_real_time_inference()

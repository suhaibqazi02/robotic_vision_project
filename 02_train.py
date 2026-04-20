import os
from ultralytics import YOLO

def train_yolo_model():
    
    print("Initializing YOLOv8 Nano Model...")
    model = YOLO('yolov8n.pt')

    data_yaml_path = os.path.abspath(os.path.join("data", "data.yaml")).replace("\\", "/")

    if not os.path.exists(data_yaml_path):
        print(f"Error: Could not find {data_yaml_path}. Run 01_preprocess.py first.")
        return

    print("\n--- Starting YOLO Local Training Sequence ---")
    print("Notice: Training on CPU will be slower. Restricting to 5 epochs.\n")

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

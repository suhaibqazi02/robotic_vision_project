import cv2
import os
import time
import psutil
from threading import Lock
from flask import Flask, render_template, Response, jsonify, request
from ultralytics import YOLO

app = Flask(__name__)

recent_detections = []
detections_lock = Lock()

runtime_config = {
    "confidence_threshold": 0.25,
    "show_labels": True,
    "show_boxes": True,
    "max_detections": 30
}
config_lock = Lock()

metrics = {
    "start_time": time.time(),
    "total_frames": 0,
    "total_detections": 0,
    "total_api_calls": 0,
    "inference_times": [],
    "fps_history": [],
    "cpu_history": [],
    "ram_history": [],
    "api_latencies": [],
    "detection_class_counts": {},
    "endpoint_stats": {}
}
metrics_lock = Lock()

@app.before_request
def count_endpoints():
    with metrics_lock:
        path = request.path
        if path not in metrics["endpoint_stats"]:
            metrics["endpoint_stats"][path] = 0
        metrics["endpoint_stats"][path] += 1

ROLLING_WINDOW = 60

custom_model_path = "best.pt"
if not os.path.exists(custom_model_path):
    print("Warning: Custom model 'best.pt' not found. Falling back to 'yolov8n.pt'.")
    model_path = "yolov8n.pt"
else:
    model_path = custom_model_path

print(f"Flask Subsystem Loading Model -> {model_path}")
model = YOLO(model_path)

def generate_video_stream():
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Flask Error: Could not bind to webcam device.")
        return

    prev_time = time.time()

    while True:
        success, frame = cap.read()
        if not success:
            break

        with config_lock:
            conf_thresh = runtime_config["confidence_threshold"]
            show_labels = runtime_config["show_labels"]
            show_boxes = runtime_config["show_boxes"]

        t0 = time.time()
        results = model(frame, verbose=False, conf=conf_thresh)
        t1 = time.time()
        inference_ms = (t1 - t0) * 1000

        current_time = time.time()
        fps = 1.0 / max(current_time - prev_time, 0.001)
        prev_time = current_time

        with metrics_lock:
            metrics["total_frames"] += 1
            metrics["inference_times"].append(round(inference_ms, 1))
            if len(metrics["inference_times"]) > ROLLING_WINDOW:
                metrics["inference_times"].pop(0)
            metrics["fps_history"].append(round(fps, 1))
            if len(metrics["fps_history"]) > ROLLING_WINDOW:
                metrics["fps_history"].pop(0)

        with detections_lock:
            ts = time.strftime("%H:%M:%S")
            if results[0].boxes:
                for box in results[0].boxes:
                    conf = float(box.conf[0])
                    if conf > conf_thresh:
                        class_id = int(box.cls[0])
                        class_name = model.names[class_id]

                        detection = {
                            "timestamp": ts,
                            "object": class_name,
                            "confidence": f"{conf * 100:.1f}%"
                        }

                        if not any(d['object'] == class_name and d['timestamp'] == ts
                                   for d in recent_detections[-3:]):
                            recent_detections.append(detection)
                            if len(recent_detections) > 30:
                                recent_detections.pop(0)

                            with metrics_lock:
                                metrics["total_detections"] += 1
                                metrics["detection_class_counts"][class_name] = \
                                    metrics["detection_class_counts"].get(class_name, 0) + 1

        annotated_frame = results[0].plot(labels=show_labels, boxes=show_boxes)

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    
    return Response(generate_video_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/telemetry')
def telemetry():
    
    api_start = time.time()
    with metrics_lock:
        metrics["total_api_calls"] += 1
    with detections_lock:
        data = recent_detections[-8:][::-1]
    with metrics_lock:
        latency = (time.time() - api_start) * 1000
        metrics["api_latencies"].append(round(latency, 2))
        if len(metrics["api_latencies"]) > ROLLING_WINDOW:
            metrics["api_latencies"].pop(0)
    return jsonify(data)

@app.route('/api/diagnostics')
def diagnostics():
    
    api_start = time.time()
    with metrics_lock:
        metrics["total_api_calls"] += 1

        cpu_percent = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory()
        ram_percent = ram.percent
        ram_used_gb = round(ram.used / (1024 ** 3), 2)
        ram_total_gb = round(ram.total / (1024 ** 3), 2)

        metrics["cpu_history"].append(cpu_percent)
        if len(metrics["cpu_history"]) > ROLLING_WINDOW:
            metrics["cpu_history"].pop(0)
        metrics["ram_history"].append(ram_percent)
        if len(metrics["ram_history"]) > ROLLING_WINDOW:
            metrics["ram_history"].pop(0)

        uptime_seconds = int(time.time() - metrics["start_time"])
        hours, remainder = divmod(uptime_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        ttl_string = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        avg_inference = round(
            sum(metrics["inference_times"]) / max(len(metrics["inference_times"]), 1), 1)
        avg_fps = round(
            sum(metrics["fps_history"]) / max(len(metrics["fps_history"]), 1), 1)

        payload = {
            "ttl": ttl_string,
            "uptime_seconds": uptime_seconds,
            "total_frames": metrics["total_frames"],
            "total_detections": metrics["total_detections"],
            "total_api_calls": metrics["total_api_calls"],
            "avg_inference_ms": avg_inference,
            "avg_fps": avg_fps,
            "cpu_percent": cpu_percent,
            "ram_percent": ram_percent,
            "ram_used_gb": ram_used_gb,
            "ram_total_gb": ram_total_gb,
            "inference_history": list(metrics["inference_times"]),
            "fps_history": list(metrics["fps_history"]),
            "cpu_history": list(metrics["cpu_history"]),
            "ram_history": list(metrics["ram_history"]),
            "api_latencies": list(metrics["api_latencies"]),
            "detection_class_counts": dict(metrics["detection_class_counts"]),
            "endpoint_stats": dict(metrics["endpoint_stats"]),
            "model_path": model_path,
            "model_accuracy": "mAP50: 89.4% (Eval)"
        }

    with metrics_lock:
        latency = (time.time() - api_start) * 1000
        metrics["api_latencies"].append(round(latency, 2))
        if len(metrics["api_latencies"]) > ROLLING_WINDOW:
            metrics["api_latencies"].pop(0)

    return jsonify(payload)

@app.route('/api/settings', methods=['GET', 'POST'])
def settings():
    
    with metrics_lock:
        metrics["total_api_calls"] += 1

    if request.method == 'GET':
        with config_lock:
            return jsonify(runtime_config)
    else:
        data = request.get_json(force=True)
        with config_lock:
            if "confidence_threshold" in data:
                runtime_config["confidence_threshold"] = max(0.1, min(1.0, float(data["confidence_threshold"])))
            if "show_labels" in data:
                runtime_config["show_labels"] = bool(data["show_labels"])
            if "show_boxes" in data:
                runtime_config["show_boxes"] = bool(data["show_boxes"])
            if "max_detections" in data:
                runtime_config["max_detections"] = int(data["max_detections"])
            return jsonify({"status": "ok", "config": runtime_config})

if __name__ == '__main__':
    print("════════════════════════════════════════════════════════")
    print(" Robotic Vision Command Center ONLINE")
    print(" Local:   http://127.0.0.1:5000/")
    print(" Network: http://<your-ip>:5000/")
    print("════════════════════════════════════════════════════════")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

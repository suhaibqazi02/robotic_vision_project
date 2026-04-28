"""
04_dashboard.py - Flask Dashboard, Live Telemetry, and Diagnostics
===================================================================
This is the main web entry point for the robotic vision system.

Compared with the earlier version, this dashboard now exposes:
  - richer detection logs with decision summaries and recommended actions
  - model-quality metrics from the evaluation report
  - a diagnostics payload that can support regression checks
"""

from __future__ import annotations

import time
from threading import Lock
from pathlib import Path

import cv2
import psutil
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from vision_pipeline import (
    available_model_options,
    append_detection_log,
    compare_metrics,
    REPORTS_DIR,
    ROLLING_LOG_LIMIT,
    TELEMETRY_WINDOW,
    EnsembleDetector,
    build_decision_summary,
    detection_event,
    ensure_dir,
    load_json,
    load_training_history,
    metric_snapshot,
    regression_status,
    get_model_option,
    load_selected_model_id,
    save_selected_model_id,
    resolve_model_weights,
)


app = Flask(__name__)

recent_detections: list[dict[str, object]] = []
detections_lock = Lock()

runtime_config = {
    "confidence_threshold": 0.40,
    "show_labels": True,
    "show_boxes": True,
    "max_detections": 12,
    "selected_model_id": load_selected_model_id(),
    "selected_model_label": "",
}
config_lock = Lock()
detector_lock = Lock()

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
}
metrics_lock = Lock()

model_metrics_path = REPORTS_DIR / "model_metrics.json"
regression_report_path = REPORTS_DIR / "regression_report.json"


def _current_model_option() -> dict[str, object]:
    with config_lock:
        model_id = runtime_config.get("selected_model_id")
    option = get_model_option(str(model_id) if model_id else None)
    return option or {}


def reload_detector(model_id: str | None = None) -> dict[str, object]:
    global detector, model_path

    option = get_model_option(model_id or runtime_config.get("selected_model_id"))
    selected_id = option.get("id") if option else None
    weights = resolve_model_weights(str(selected_id) if selected_id else None)
    print("Flask subsystem loading detector ensemble -> " + ", ".join(path.name for path in weights))

    with detector_lock:
        detector = EnsembleDetector(weights)
        model_path = detector.description

    with config_lock:
        runtime_config["selected_model_id"] = selected_id
        runtime_config["selected_model_label"] = option.get("label", "") if option else ""

    if selected_id:
        save_selected_model_id(str(selected_id))

    return option or {}


detector = None  # initialized below
model_path = ""
reload_detector()


def read_model_reports() -> tuple[dict[str, object], dict[str, object]]:
    option = _current_model_option()
    report_path = option.get("report")
    model_report = load_json(Path(report_path), default={}) if isinstance(report_path, str) and report_path else {}
    model_report = model_report or {}

    regression_report = {}
    if isinstance(model_report, dict):
        regression_report = model_report.get("regression", {}) or model_report.get("comparison", {}) or {}

    if not regression_report and isinstance(model_report, dict):
        quality = model_report.get("quality", {})
        baseline = load_json(REPORTS_DIR / "baseline_metrics.json", default=None)
        if isinstance(quality, dict) and baseline:
            comparison = {"checks": compare_metrics(current=quality, baseline=baseline)}
            regression_report = regression_status(comparison["checks"])

    return model_report, regression_report


def overlay_banner(frame, headline: str, subtitle: str) -> None:
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (12, 12), (min(width - 12, 850), 92), (15, 23, 42), -1)
    cv2.rectangle(frame, (12, 12), (min(width - 12, 850), 92), (59, 130, 246), 2)
    cv2.putText(frame, headline, (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (28, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (148, 163, 184), 1, cv2.LINE_AA)


@app.route("/reports/<path:filename>")
def report_asset(filename: str):
    return send_from_directory(REPORTS_DIR, filename)


def generate_video_stream():
    """
    Capture webcam frames, run YOLO inference, and stream MJPEG bytes.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Flask error: could not bind to webcam device.")
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)

    prev_time = time.time()
    frame_index = 0
    last_annotated_frame = None

    while True:
        success, frame = cap.read()
        if not success:
            break

        height, width = frame.shape[:2]
        if width > 800:
            target_width = 800
            target_height = int(height * (target_width / float(width)))
            frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)

        with config_lock:
            conf_thresh = runtime_config["confidence_threshold"]
            show_labels = runtime_config["show_labels"]
            show_boxes = runtime_config["show_boxes"]
            max_detections = runtime_config["max_detections"]

        with detector_lock:
            current_detector = detector

        detections = []
        annotated_frame = frame
        inference_ms = 0.0
        run_inference = frame_index % 2 == 0 or last_annotated_frame is None
        frame_index += 1

        if run_inference and current_detector is not None:
            t0 = time.time()
            annotated_frame, detections = current_detector.predict(
                frame,
                conf=conf_thresh,
                max_det=50,
                show_labels=show_labels,
                show_boxes=show_boxes,
            )
            inference_ms = (time.time() - t0) * 1000
            last_annotated_frame = annotated_frame.copy()
        elif last_annotated_frame is not None:
            annotated_frame = last_annotated_frame.copy()

        current_time = time.time()
        fps = 1.0 / max(current_time - prev_time, 0.001)
        prev_time = current_time

        with metrics_lock:
            metrics["total_frames"] += 1
            metrics["inference_times"].append(round(inference_ms, 1))
            if len(metrics["inference_times"]) > TELEMETRY_WINDOW:
                metrics["inference_times"].pop(0)
            metrics["fps_history"].append(round(fps, 1))
            if len(metrics["fps_history"]) > TELEMETRY_WINDOW:
                metrics["fps_history"].pop(0)

        top_event = None
        with detections_lock:
            ts = time.strftime("%H:%M:%S")
            if detections:
                for det in detections:
                    conf = float(det["confidence_score"])
                    class_name = str(det["object"])
                    xyxy = [float(value) for value in det.get("xyxy", [])]
                    event = detection_event(
                        timestamp=ts,
                        class_name=class_name,
                        confidence=conf,
                        threshold=conf_thresh,
                        box=xyxy,
                        class_id=int(det.get("class_id", -1)),
                    )

                    if top_event is None or event["confidence_score"] > top_event["confidence_score"]:
                        top_event = event

                    # Avoid redundant entries when the same object is seen in the same second.
                    if not any(
                        d.get("object") == class_name and d.get("timestamp") == ts
                        for d in recent_detections[-3:]
                    ):
                        recent_detections.append(event)
                        if len(recent_detections) > max_detections:
                            recent_detections.pop(0)

                        with metrics_lock:
                            metrics["total_detections"] += 1
                            metrics["detection_class_counts"][class_name] = (
                                metrics["detection_class_counts"].get(class_name, 0) + 1
                            )

                        model_option = _current_model_option()
                        append_detection_log(
                            {
                                "timestamp": ts,
                                "model_id": model_option.get("id", ""),
                                "model_label": model_option.get("label", model_path),
                                "object": class_name,
                                "confidence": event["confidence"],
                                "confidence_score": event["confidence_score"],
                                "threshold": event["threshold"],
                                "accepted": event["accepted"],
                                "recommended_action": event["recommended_action"],
                                "decision_summary": event["decision_summary"],
                                "box": event["box"],
                                "model_quality": metric_snapshot(read_model_reports()[0]),
                            }
                        )

        if top_event:
            headline = f"{top_event['object']} | {top_event['confidence']}"
            subtitle = "AI decision: " + build_decision_summary(
                str(top_event["object"]),
                float(top_event["confidence_score"]),
                float(top_event["threshold"]),
            )
            overlay_banner(annotated_frame, headline, subtitle)
        else:
            overlay_banner(
                annotated_frame,
                "No detections",
                f"AI decision: monitoring for indoor objects | Threshold {conf_thresh:.2f}",
            )

        ok, buffer = cv2.imencode(".jpg", annotated_frame)
        if not ok:
            continue
        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

    cap.release()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_video_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/telemetry")
def telemetry():
    api_start = time.time()
    with metrics_lock:
        metrics["total_api_calls"] += 1
    with detections_lock:
        data = recent_detections[-TELEMETRY_WINDOW:][::-1]
    with metrics_lock:
        latency = (time.time() - api_start) * 1000
        metrics["api_latencies"].append(round(latency, 2))
        if len(metrics["api_latencies"]) > 60:
            metrics["api_latencies"].pop(0)
    return jsonify(data)


@app.route("/api/diagnostics")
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
        if len(metrics["cpu_history"]) > 60:
            metrics["cpu_history"].pop(0)
        metrics["ram_history"].append(ram_percent)
        if len(metrics["ram_history"]) > 60:
            metrics["ram_history"].pop(0)

        uptime_seconds = int(time.time() - metrics["start_time"])
        hours, remainder = divmod(uptime_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        ttl_string = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        avg_inference = round(
            sum(metrics["inference_times"]) / max(len(metrics["inference_times"]), 1), 1
        )
        avg_fps = round(sum(metrics["fps_history"]) / max(len(metrics["fps_history"]), 1), 1)
        model_report, regression_report = read_model_reports()
        option = _current_model_option()
        model_quality = metric_snapshot(model_report)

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
            "model_path": model_path,
            "model_id": option.get("id", ""),
            "model_label": option.get("label", model_path),
            "model_quality": model_quality,
            "regression_report": regression_report,
            "model_options": available_model_options(),
        }

    with metrics_lock:
        latency = (time.time() - api_start) * 1000
        metrics["api_latencies"].append(round(latency, 2))
        if len(metrics["api_latencies"]) > 60:
            metrics["api_latencies"].pop(0)

    return jsonify(payload)


@app.route("/api/model_metrics")
def api_model_metrics():
    with metrics_lock:
        metrics["total_api_calls"] += 1
    model_report, _ = read_model_reports()
    return jsonify(metric_snapshot(model_report))


@app.route("/api/models")
def api_models():
    with metrics_lock:
        metrics["total_api_calls"] += 1
    with config_lock:
        active_id = runtime_config.get("selected_model_id")
    return jsonify(
        {
            "active_model_id": active_id,
            "models": available_model_options(),
        }
    )


@app.route("/api/training_history")
def api_training_history():
    with metrics_lock:
        metrics["total_api_calls"] += 1
    return jsonify(load_training_history())


@app.route("/api/settings", methods=["GET", "POST"])
def settings():
    with metrics_lock:
        metrics["total_api_calls"] += 1

    if request.method == "GET":
        with config_lock:
            return jsonify(runtime_config)

    data = request.get_json(force=True) or {}
    with config_lock:
        if "confidence_threshold" in data:
            runtime_config["confidence_threshold"] = max(0.1, min(1.0, float(data["confidence_threshold"])))
        if "show_labels" in data:
            runtime_config["show_labels"] = bool(data["show_labels"])
        if "show_boxes" in data:
            runtime_config["show_boxes"] = bool(data["show_boxes"])
        if "max_detections" in data:
            runtime_config["max_detections"] = int(data["max_detections"])
    if "model_id" in data:
        selected_option = reload_detector(str(data["model_id"]))
    else:
        selected_option = _current_model_option()

    with config_lock:
        payload = dict(runtime_config)
        payload["selected_model_label"] = selected_option.get("label", payload.get("selected_model_label", ""))
    return jsonify({"status": "ok", "config": payload, "selected_model": selected_option})


if __name__ == "__main__":
    ensure_dir(REPORTS_DIR)
    append_detection_log(
        {
            "timestamp": time.strftime("%H:%M:%S"),
            "event": "dashboard_start",
            "model_id": runtime_config.get("selected_model_id", ""),
            "model_label": runtime_config.get("selected_model_label", model_path),
            "message": "Dashboard started and logging initialized.",
        }
    )
    print("=" * 79)
    print(" Robotic Vision Command Center ONLINE")
    print(" Local:   http://127.0.0.1:5000/")
    print(" Network: http://<your-ip>:5000/")
    print("=" * 79)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)

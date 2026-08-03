import os
import threading
import time
import uuid

import cv2
from flask import Flask, Response, jsonify, render_template, request, url_for
from ultralytics import YOLO
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "output", "runs", "detect", "train", "weights", "best.pt")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
RESULT_DIR = os.path.join(BASE_DIR, "static", "results")
CONF_THRESHOLD = 0.6

DEVICE = "cuda"
MAX_LOG_LINES = 200

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app = Flask(__name__)
model = YOLO(MODEL_PATH)

jobs = {}
jobs_lock = threading.Lock()


def log_job(job_id, message):
    with jobs_lock:
        job = jobs[job_id]
        job["logs"].append(message)
        if len(job["logs"]) > MAX_LOG_LINES:
            job["logs"] = job["logs"][-MAX_LOG_LINES:]


def annotate(frame):
    result = model.predict(frame, conf=CONF_THRESHOLD, device=DEVICE, verbose=False)[0]
    return result.plot(), result


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    def generate():
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, _ = annotate(frame)
                ok, buffer = cv2.imencode(".jpg", annotated)
                if not ok:
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
        finally:
            cap.release()

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/predict_image", methods=["POST"])
def predict_image():
    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify({"error": "No file uploaded"}), 400

    filename = secure_filename(file.filename)
    stem = f"{uuid.uuid4().hex}_{filename}"
    upload_path = os.path.join(UPLOAD_DIR, stem)
    file.save(upload_path)

    frame = cv2.imread(upload_path)
    if frame is None:
        return jsonify({"error": "Invalid image file"}), 400

    annotated, result = annotate(frame)
    result_name = f"{uuid.uuid4().hex}.jpg"
    result_path = os.path.join(RESULT_DIR, result_name)
    cv2.imwrite(result_path, annotated)

    detections = [
        {"class": model.names[int(box.cls)], "confidence": round(float(box.conf), 3)}
        for box in result.boxes
    ]

    return jsonify(
        {
            "image_url": url_for("static", filename=f"results/{result_name}"),
            "detections": detections,
        }
    )


def process_video_job(job_id, upload_path, result_path, result_name):
    cap = cv2.VideoCapture(upload_path)
    if not cap.isOpened():
        with jobs_lock:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = "Invalid video file"
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, total // 30) if total else 15

    log_job(job_id, f"Bắt đầu xử lý video ({total or '?'} frame, {width}x{height} @ {fps:.0f}fps)")

    # VP8/webm plays natively in browsers, unlike the mp4v/avi output OpenCV
    # falls back to on Windows without a licensed H.264 encoder available.
    writer = cv2.VideoWriter(result_path, cv2.VideoWriter_fourcc(*"VP80"), fps, (width, height))

    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, result = annotate(frame)
            writer.write(annotated)
            idx += 1

            counts = {}
            for box in result.boxes:
                cls = model.names[int(box.cls)]
                counts[cls] = counts.get(cls, 0) + 1

            if idx % step == 0 or idx == total:
                pct = int(idx / total * 100) if total else 0
                detail = ", ".join(f"{v} {k}" for k, v in counts.items()) or "không phát hiện"
                log_job(job_id, f"Frame {idx}/{total or '?'} ({pct}%) - {detail}")

            with jobs_lock:
                jobs[job_id]["processed"] = idx
                jobs[job_id]["total"] = total
    except Exception as exc:
        log_job(job_id, f"Lỗi: {exc}")
        with jobs_lock:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(exc)
        return
    finally:
        cap.release()
        writer.release()

    log_job(job_id, "Hoàn tất, video đã sẵn sàng.")
    # url_for() needs a request/app context, which doesn't exist in this
    # background thread, so build the static URL manually instead.
    video_url = f"{app.static_url_path}/results/{result_name}"
    with jobs_lock:
        jobs[job_id]["video_url"] = video_url
        jobs[job_id]["status"] = "done"


@app.route("/predict_video", methods=["POST"])
def predict_video():
    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify({"error": "No file uploaded"}), 400

    filename = secure_filename(file.filename)
    stem = f"{uuid.uuid4().hex}_{filename}"
    upload_path = os.path.join(UPLOAD_DIR, stem)
    file.save(upload_path)

    result_name = f"vid_{int(time.time())}_{uuid.uuid4().hex[:8]}.webm"
    result_path = os.path.join(RESULT_DIR, result_name)

    job_id = uuid.uuid4().hex
    jobs[job_id] = {
        "status": "processing",
        "processed": 0,
        "total": 0,
        "logs": [],
        "video_url": None,
        "error": None,
    }
    thread = threading.Thread(
        target=process_video_job, args=(job_id, upload_path, result_path, result_name), daemon=True
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/video_status/<job_id>")
def video_status(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown job"}), 404
        return jsonify(job)


if __name__ == "__main__":
    # use_reloader=False: video jobs live in an in-memory dict, so an
    # auto-restart (triggered by editing *any* .py file, even unrelated
    # ones) would wipe in-progress jobs and orphan the frontend's polling.
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False, threaded=True)

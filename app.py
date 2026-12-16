import os
import time
import threading
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import requests
from flask import Flask, jsonify, request, Response, render_template_string

# =========================================================
# CONFIGURATION
# =========================================================

app = Flask(__name__)

HOST = "0.0.0.0"
PORT = 5000

# ESP32 must POST to http://YOUR_PC_IP:5000/api/telemetry
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))

# Optional Telegram configuration
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

ALERT_COOLDOWN = 30

MODERATE_THRESHOLD = 0.20
SEVERE_THRESHOLD = 0.60

# Fallback only: Vijayawada, Andhra Pradesh
DEFAULT_LATITUDE = 16.4992
DEFAULT_LONGITUDE = 80.4991

# =========================================================
# SHARED STATE
# =========================================================

data_lock = threading.Lock()
camera_lock = threading.Lock()
alert_lock = threading.Lock()

latest = {
    "ax": 0.0,
    "ay": 0.0,
    "az": 1.0,
    "vibration": 0.0,
    "severity": "WAITING",
    "mpu_valid": False,
    "gps_valid": False,
    "using_default_location": True,
    "latitude": DEFAULT_LATITUDE,
    "longitude": DEFAULT_LONGITUDE,
    "map_url": (
        f"https://www.google.com/maps?q="
        f"{DEFAULT_LATITUDE},{DEFAULT_LONGITUDE}"
    ),
    "robot_ip": "Unknown",
    "camera_crack": False,
    "camera_label": "Waiting for camera",
    "camera_confidence": 0.0,
    "updated_at": "No telemetry received",
}

history = deque(maxlen=120)

camera = None
camera_frame = None
camera_status = "Camera starting"
model_status = "YOLO not loaded"
model = None

last_alert_time = {}
running = True
last_telemetry_time = 0.0
TELEMETRY_TIMEOUT_SECONDS = 5

# =========================================================
# LOAD OPTIONAL YOLO MODEL
# =========================================================

try:
    from ultralytics import YOLO

    if os.path.isfile(MODEL_PATH):
        model = YOLO(MODEL_PATH)
        model_status = f"Loaded model: {MODEL_PATH}"
    else:
        model_status = (
            f"{MODEL_PATH} not found. "
            "Webcam will run without YOLO."
        )
except Exception as exc:
    model_status = f"YOLO unavailable: {exc}"

print("Model:", model_status)

# =========================================================
# HELPERS
# =========================================================

def as_float(value, default=0.0):
    try:
        value = float(value)
        if not np.isfinite(value):
            return default
        return value
    except (TypeError, ValueError):
        return default


def as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)


def classify_vibration(value, mpu_valid=True):
    if not mpu_valid:
        return "SENSOR_ERROR"

    if value >= SEVERE_THRESHOLD:
        return "SEVERE"

    if value >= MODERATE_THRESHOLD:
        return "MODERATE"

    return "NORMAL"


# =========================================================
# TELEGRAM
# =========================================================

def telegram_enabled():
    return bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)


def send_telegram_message(message):
    if not telegram_enabled():
        return

    url = (
        f"https://api.telegram.org/bot"
        f"{TELEGRAM_BOT_TOKEN}/sendMessage"
    )

    try:
        requests.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": message,
            },
            timeout=5,
        )
    except Exception as exc:
        print("Telegram message error:", exc)


def send_telegram_photo(frame, caption):
    if not telegram_enabled() or frame is None:
        return

    try:
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            return

        url = (
            f"https://api.telegram.org/bot"
            f"{TELEGRAM_BOT_TOKEN}/sendPhoto"
        )

        requests.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "caption": caption[:1000],
            },
            files={
                "photo": (
                    "railway_alert.jpg",
                    encoded.tobytes(),
                    "image/jpeg",
                )
            },
            timeout=10,
        )
    except Exception as exc:
        print("Telegram photo error:", exc)


def send_alert_once(key, message, frame=None):
    now = time.time()

    with alert_lock:
        previous = last_alert_time.get(key, 0)

        if now - previous < ALERT_COOLDOWN:
            return

        last_alert_time[key] = now

    send_telegram_message(message)

    if frame is not None:
        send_telegram_photo(frame, message)


# =========================================================
# ESP32 TELEMETRY
# =========================================================

@app.route("/api/telemetry", methods=["POST"])
def receive_telemetry():
    global last_telemetry_time
    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return jsonify({
            "ok": False,
            "error": "Expected JSON telemetry",
        }), 400

    # Support both ESP32 naming conventions
    ax = as_float(payload.get("ax", payload.get("ax_g")), 0.0)
    ay = as_float(payload.get("ay", payload.get("ay_g")), 0.0)
    az = as_float(payload.get("az", payload.get("az_g")), 1.0)

    vibration = as_float(
        payload.get("vibration", payload.get("vibration_g")),
        0.0,
    )

    mpu_valid = as_bool(payload.get("mpu_valid"), True)
    gps_valid = as_bool(payload.get("gps_valid"), False)

    # Invalid GPS always uses fallback coordinates.
    using_default = as_bool(
        payload.get("using_default_location"),
        not gps_valid,
    )

    if gps_valid:
        latitude = as_float(
            payload.get("latitude"), DEFAULT_LATITUDE
        )
        longitude = as_float(
            payload.get("longitude"), DEFAULT_LONGITUDE
        )

        if (
            not -90 <= latitude <= 90
            or not -180 <= longitude <= 180
        ):
            gps_valid = False
            using_default = True
    else:
        using_default = True

    if not gps_valid or using_default:
        latitude = DEFAULT_LATITUDE
        longitude = DEFAULT_LONGITUDE
        using_default = True

    severity = classify_vibration(vibration, mpu_valid)

    map_url = (
        f"https://www.google.com/maps?q="
        f"{latitude:.6f},{longitude:.6f}"
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with data_lock:
        last_telemetry_time = time.monotonic()
        latest.update({
            "ax": ax,
            "ay": ay,
            "az": az,
            "vibration": vibration,
            "severity": severity,
            "mpu_valid": mpu_valid,
            "gps_valid": gps_valid,
            "using_default_location": using_default,
            "latitude": latitude,
            "longitude": longitude,
            "map_url": map_url,
            "robot_ip": str(payload.get("robot_ip", "Unknown")),
            "updated_at": timestamp,
        })

        history.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "vibration": vibration,
            "severity": severity,
        })

    if severity == "SEVERE":
        message = (
            "RAILWAY VIBRATION ALERT\n"
            f"Severity: {severity}\n"
            f"Vibration: {vibration:.3f} g\n"
            f"GPS valid: {gps_valid}\n"
            f"Location: {latitude:.6f}, {longitude:.6f}\n"
            f"Map: {map_url}"
        )
        send_alert_once("vibration_severe", message)

    elif severity == "SENSOR_ERROR":
        send_alert_once(
            "mpu_error",
            "RAILWAY ROBOT ALERT\nMPU6050 sensor data is invalid.",
        )

    return jsonify({
        "ok": True,
        "severity": severity,
        "gps_valid": gps_valid,
        "using_default_location": using_default,
    })


# =========================================================
# STATUS API
# =========================================================

@app.route("/api/status")
def api_status():
    with data_lock:
        result = dict(latest)
        result["history"] = list(history)

    age = (time.monotonic() - last_telemetry_time) if last_telemetry_time else None
    result["telemetry_age_seconds"] = round(age, 1) if age is not None else None
    result["esp32_connected"] = age is not None and age <= TELEMETRY_TIMEOUT_SECONDS
    result["camera_status"] = camera_status
    result["model_status"] = model_status
    result["telegram_enabled"] = telegram_enabled()

    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "service": "Railway monitoring dashboard",
        "model_status": model_status,
        "camera_status": camera_status,
    })


# =========================================================
# CAMERA MANAGEMENT
# =========================================================

def open_camera():
    global camera, camera_status

    with camera_lock:
        if camera is not None and camera.isOpened():
            return True

        if camera is not None:
            camera.release()
            camera = None

        # Windows backend first, then OpenCV default backend.
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(CAMERA_INDEX)

        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera_status = "Webcam connected"
            return True

        camera.release()
        camera = None
        camera_status = "Webcam unavailable"
        return False


def create_placeholder(text):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    cv2.putText(
        frame,
        text,
        (35, 230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (230, 230, 230),
        2,
    )

    return frame


def camera_worker():
    global camera_frame, camera_status

    while True:
        if not open_camera():
            with data_lock:
                latest["camera_crack"] = False
                latest["camera_label"] = "Camera unavailable"
                latest["camera_confidence"] = 0.0

            camera_frame = create_placeholder(
                "Camera unavailable - check connection"
            )
            time.sleep(2)
            continue

        # Only this worker reads from the physical camera.
        with camera_lock:
            if camera is None:
                continue

            ok, frame = camera.read()

        if not ok or frame is None:
            camera_status = "Unable to read camera"
            time.sleep(0.5)
            continue

        camera_status = "Webcam connected"
        annotated = frame.copy()

        crack_detected = False
        detected_labels = []
        highest_confidence = 0.0

        if model is not None:
            try:
                results = model.predict(
                    source=frame,
                    conf=0.35,
                    verbose=False,
                )

                if results:
                    result = results[0]
                    names = result.names

                    if result.boxes is not None:
                        for box in result.boxes:
                            class_id = int(box.cls[0].item())
                            confidence = float(box.conf[0].item())
                            class_name = str(
                                names.get(class_id, class_id)
                            )

                            x1, y1, x2, y2 = [
                                int(v)
                                for v in box.xyxy[0].tolist()
                            ]

                            lower_name = class_name.lower()

                            is_crack = (
                                "crack" in lower_name
                                or "defect" in lower_name
                            )

                            if is_crack:
                                crack_detected = True
                                highest_confidence = max(
                                    highest_confidence,
                                    confidence,
                                )
                                detected_labels.append(class_name)

                            color = (
                                (0, 0, 255)
                                if is_crack
                                else (0, 220, 100)
                            )

                            cv2.rectangle(
                                annotated,
                                (x1, y1),
                                (x2, y2),
                                color,
                                2,
                            )

                            cv2.putText(
                                annotated,
                                f"{class_name} {confidence:.2f}",
                                (x1, max(22, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                color,
                                2,
                            )

            except Exception as exc:
                print("YOLO inference error:", exc)

        if crack_detected:
            label = ", ".join(sorted(set(detected_labels)))
        elif model is None:
            label = "YOLO model unavailable"
        else:
            label = "No crack detected"

        cv2.putText(
            annotated,
            "CRACK DETECTED" if crack_detected else "NO CRACK DETECTED",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255) if crack_detected else (0, 220, 100),
            2,
        )

        with data_lock:
            latest["camera_crack"] = crack_detected
            latest["camera_label"] = label
            latest["camera_confidence"] = highest_confidence
            sensor_snapshot = dict(latest)

        if crack_detected:
            message = (
                "RAILWAY CAMERA CRACK ALERT\n"
                f"Detection: {label}\n"
                f"Confidence: {highest_confidence:.1%}\n"
                f"Vibration: {sensor_snapshot['vibration']:.3f} g\n"
                f"Severity: {sensor_snapshot['severity']}\n"
                f"GPS valid: {sensor_snapshot['gps_valid']}\n"
                f"Map: {sensor_snapshot['map_url']}"
            )

            send_alert_once(
                "camera_crack",
                message,
                annotated,
            )

        camera_frame = annotated
        time.sleep(0.05)


# =========================================================
# VIDEO STREAM
# =========================================================

@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            frame = camera_frame

            if frame is None:
                frame = create_placeholder("Starting camera...")

            ok, encoded = cv2.imencode(".jpg", frame)

            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + encoded.tobytes()
                    + b"\r\n"
                )

            time.sleep(0.05)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# =========================================================
# DASHBOARD HTML
# =========================================================

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Railway AI Monitoring Dashboard</title>
<style>
:root {
  --bg:#08111f;
  --panel:#111e32;
  --panel2:#192b46;
  --text:#eef5ff;
  --muted:#9bb0cc;
  --cyan:#40dfff;
  --green:#40e0a0;
  --yellow:#ffd166;
  --red:#ff5c79;
}
* { box-sizing:border-box; }
body {
  margin:0;
  color:var(--text);
  background:radial-gradient(ellipse at top,#1a3150,var(--bg) 65%);
  font-family:Segoe UI,Arial,sans-serif;
}
header {
  display:flex;
  justify-content:space-between;
  align-items:center;
  flex-wrap:wrap;
  gap:15px;
  padding:22px 28px;
  background:#091322;
  border-bottom:1px solid #29405e;
}
h1 { margin:0; font-size:25px; }
.sub { color:var(--muted); margin-top:7px; font-size:13px; }
.live {
  color:var(--green);
  border:1px solid #286b5c;
  border-radius:20px;
  padding:9px 13px;
  font-size:12px;
}
main { max-width:1500px; margin:auto; padding:22px; }
.grid {
  display:grid;
  grid-template-columns:repeat(4,minmax(0,1fr));
  gap:15px;
}
.card {
  background:linear-gradient(140deg,var(--panel),var(--panel2));
  border:1px solid #2b4261;
  border-radius:17px;
  padding:19px;
  min-width:0;
  box-shadow:0 12px 32px #0002;
}
.card h3 {
  margin:0 0 15px;
  font-size:13px;
  color:var(--muted);
  letter-spacing:.5px;
  text-transform:uppercase;
}
.value { font-size:29px; font-weight:750; overflow-wrap:anywhere; }
.small { color:var(--muted); font-size:13px; line-height:1.7; }
.pill {
  display:inline-block;
  padding:8px 12px;
  background:#253651;
  border-radius:25px;
  font-size:12px;
}
.NORMAL { color:var(--green); }
.MODERATE { color:var(--yellow); }
.SEVERE,.SENSOR_ERROR { color:var(--red); }
.two {
  display:grid;
  grid-template-columns:1.3fr 1fr;
  gap:15px;
  margin-top:15px;
}
.camera {
  width:100%;
  min-height:250px;
  object-fit:contain;
  background:#03070e;
  border-radius:12px;
  display:block;
}
.maplink {
  display:inline-block;
  margin-top:13px;
  background:var(--cyan);
  color:#04131e;
  padding:11px 15px;
  border-radius:9px;
  font-weight:750;
  text-decoration:none;
}
.maplink:hover { filter:brightness(1.1); }
.statusline { margin:10px 0; }
.section { margin:23px 0 12px; font-size:18px; }
table { width:100%; border-collapse:collapse; }
td,th {
  padding:10px 6px;
  text-align:left;
  border-bottom:1px solid #2a3c56;
  font-size:13px;
}
th { color:var(--muted); }
canvas { width:100%; height:210px; display:block; }
footer {
  text-align:center;
  color:var(--muted);
  padding:25px;
  font-size:12px;
}
.warning {
  padding:10px;
  border-radius:9px;
  background:#3b2c19;
  color:#ffe2a1;
  margin-top:12px;
  font-size:12px;
}
@media(max-width:900px) {
  .grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .two { grid-template-columns:1fr; }
}
@media(max-width:520px) {
  main { padding:12px; }
  header { padding:17px; }
  h1 { font-size:20px; }
  .grid { gap:9px; }
  .card { padding:13px; }
  .value { font-size:22px; }
}
</style>
</head>
<body>
<header>
  <div>
    <h1>🚆 Railway AI Monitoring</h1>
    <div class="sub">
      ESP32 · MPU6050 vibration · GPS · Webcam crack detection
    </div>
  </div>
  <div class="live">● LIVE DASHBOARD</div>
</header>

<main>
  <div class="grid">
    <div class="card">
      <h3>Vibration magnitude</h3>
      <div class="value" id="vibration">--</div>
      <div class="small">g · approximate dynamic magnitude</div>
    </div>

    <div class="card">
      <h3>Severity</h3>
      <div class="value">
        <span id="severity" class="pill">WAITING</span>
      </div>
      <div class="small" id="mpuStatus">Waiting for MPU6050</div>
    </div>

    <div class="card">
      <h3>Camera detection</h3>
      <div class="value" id="cameraResult">Waiting</div>
      <div class="small" id="cameraConfidence">--</div>
    </div>

    <div class="card">
      <h3>ESP32 connection</h3>
      <div class="value" style="font-size:19px" id="robotIP">Unknown</div>
      <div class="small" id="updatedAt">No telemetry received</div>
    </div>
  </div>

  <div class="two">
    <div class="card">
      <h3>Live webcam / YOLO detection</h3>
      <img class="camera" src="/video_feed" alt="Live camera">
      <div class="small" id="cameraStatus">Starting camera...</div>
      <div class="small" id="modelStatus">Loading model...</div>
      <div class="small" id="telegramStatus"></div>
    </div>

    <div class="card">
      <h3>GPS and map location</h3>
      <div class="statusline">GPS status: <b id="gpsStatus">Waiting</b></div>
      <div class="statusline">Latitude: <b id="latitude">--</b></div>
      <div class="statusline">Longitude: <b id="longitude">--</b></div>
      <div class="small" id="locationNote"></div>
      <a id="mapLink" class="maplink"
         href="https://www.google.com/maps"
         target="_blank" rel="noopener">Open location in Google Maps</a>

      <div class="warning">
        If GPS is invalid, the map uses a fallback marker in Vijayawada.
        This is not the robot's verified location.
      </div>

      <h3 style="margin-top:24px">Accelerometer axes</h3>
      <table>
        <tr><th>Axis</th><th>Reading</th></tr>
        <tr><td>AX</td><td id="ax">--</td></tr>
        <tr><td>AY</td><td id="ay">--</td></tr>
        <tr><td>AZ</td><td id="az">--</td></tr>
      </table>
    </div>
  </div>

  <div class="section">Live vibration history</div>
  <div class="card">
    <canvas id="chart" width="1000" height="240"></canvas>
    <div class="small">
      NORMAL &lt; 0.20 g · MODERATE ≥ 0.20 g · SEVERE ≥ 0.60 g
    </div>
  </div>
</main>

<footer>
  Railway monitoring prototype · Model accuracy depends on training data.
</footer>

<script>
const $ = id => document.getElementById(id);

function setText(id, value) {
  $(id).textContent = value;
}

function numberText(value, digits=4) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : "--";
}

function drawChart(points) {
  const canvas = $("chart");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  ctx.font = "12px Segoe UI";
  ctx.fillStyle = "#9bb0cc";
  ctx.strokeStyle = "#2a3c56";
  ctx.lineWidth = 1;

  const maxValue = Math.max(
    0.8,
    ...(points || []).map(p => Number(p.vibration) || 0)
  );

  for (let i = 0; i <= 4; i++) {
    const y = 18 + i * (h - 38) / 4;

    ctx.beginPath();
    ctx.moveTo(45, y);
    ctx.lineTo(w - 12, y);
    ctx.stroke();

    const value = maxValue * (1 - i / 4);
    ctx.fillText(value.toFixed(2), 3, y + 4);
  }

  if (!points || points.length < 2) {
    ctx.fillText("Waiting for vibration samples...", 60, 35);
    return;
  }

  function yFor(value) {
    return h - 20 - (value / maxValue) * (h - 40);
  }

  // Threshold lines
  [
    {value:0.20, color:"#ffd166"},
    {value:0.60, color:"#ff5c79"}
  ].forEach(t => {
    ctx.save();
    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = t.color;
    ctx.beginPath();
    ctx.moveTo(45, yFor(t.value));
    ctx.lineTo(w - 12, yFor(t.value));
    ctx.stroke();
    ctx.restore();
  });

  ctx.strokeStyle = "#40dfff";
  ctx.lineWidth = 2.5;
  ctx.beginPath();

  points.forEach((p, i) => {
    const x = 45 + i * (w - 60) / (points.length - 1);
    const y = yFor(Number(p.vibration) || 0);

    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });

  ctx.stroke();
}

async function updateDashboard() {
  try {
    const response = await fetch("/api/status", {cache:"no-store"});

    if (!response.ok) throw new Error("Status API error");

    const d = await response.json();

    setText("vibration", numberText(d.vibration, 3) + " g");

    setText("severity", d.severity || "WAITING");
    $("severity").className = "pill " + (d.severity || "");

    setText(
      "mpuStatus",
      d.mpu_valid
        ? "MPU6050 connected"
        : "MPU6050 invalid / disconnected"
    );

    setText(
      "cameraResult",
      d.camera_crack ? "CRACK DETECTED" :
      (d.camera_label === "YOLO model unavailable"
        ? "YOLO unavailable"
        : "No crack detected")
    );

    setText(
      "cameraConfidence",
      (d.camera_label || "Waiting") +
      " · " + (100 * (Number(d.camera_confidence) || 0)).toFixed(1) +
      "% confidence"
    );

    setText(
      "robotIP",
      d.esp32_connected ? ("Connected · " + (d.robot_ip || "IP unknown")) : "Disconnected"
    );
    setText(
      "updatedAt",
      d.updated_at === "No telemetry received"
        ? "Waiting for ESP32 telemetry"
        : (d.updated_at || "No telemetry received") +
          (d.telemetry_age_seconds != null ? " · " + d.telemetry_age_seconds + "s ago" : "")
    );
    setText("cameraStatus", d.camera_status || "Unknown");
    setText("modelStatus", d.model_status || "Unknown");

    setText(
      "telegramStatus",
      d.telegram_enabled
        ? "Telegram alerts enabled"
        : "Telegram alerts disabled — configure credentials in Python"
    );

    setText("ax", numberText(d.ax) + " g");
    setText("ay", numberText(d.ay) + " g");
    setText("az", numberText(d.az) + " g");

    setText("latitude", numberText(d.latitude, 6));
    setText("longitude", numberText(d.longitude, 6));

    if (d.gps_valid && !d.using_default_location) {
      setText("gpsStatus", "VALID GPS FIX");
      setText("locationNote", "Showing recent GPS coordinates.");
    } else {
      setText("gpsStatus", "INVALID GPS — DEFAULT LOCATION");
      setText(
        "locationNote",
        "Fallback: Vijayawada, Andhra Pradesh. " +
        "Not the robot's confirmed position."
      );
    }

    $("mapLink").href = d.map_url || "https://www.google.com/maps";
    drawChart(d.history || []);

  } catch (error) {
    console.error("Dashboard status request failed:", error);
    setText("robotIP", "Dashboard API error");
    setText("updatedAt", error.message || "Could not reach /api/status");
  }
}

updateDashboard();
setInterval(updateDashboard, 1000);
</script>
</body>
</html>
"""


@app.route("/")
def dashboard():
    return render_template_string(HTML)


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":
    print("=" * 58)
    print("RAILWAY AI MONITORING DASHBOARD")
    print("=" * 58)
    print(f"Dashboard: http://127.0.0.1:{PORT}")
    print(f"ESP32 endpoint: http://YOUR_PC_IP:{PORT}/api/telemetry")
    print(f"YOLO model path: {MODEL_PATH}")
    print(f"YOLO status: {model_status}")
    print(f"Camera index: {CAMERA_INDEX}")
    print(f"Telegram alerts enabled: {telegram_enabled()}")
    print("Press CTRL+C to stop.")
    print("=" * 58)

    threading.Thread(
        target=camera_worker,
        daemon=True,
    ).start()

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
    )

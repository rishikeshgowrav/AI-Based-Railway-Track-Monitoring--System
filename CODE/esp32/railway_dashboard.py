import time
import random
import threading
from datetime import datetime

import cv2
import numpy as np

from flask import Flask, jsonify, Response, render_template_string

# =====================================================
# RAILWAY AI MONITORING DASHBOARD
# =====================================================

app = Flask(__name__)

HOST = "0.0.0.0"
PORT = 5000

CAMERA_INDEX = 0          # 0 = default webcam, try 1 or 2 for external cameras

DEFAULT_LAT = 16.499200
DEFAULT_LON = 80.499100

MODERATE_THRESHOLD = 0.20
SEVERE_THRESHOLD = 0.60

lock = threading.Lock()
frame_lock = threading.Lock()

latest = {
    "ax": 0.0,
    "ay": 0.0,
    "az": 1.0,
    "vibration": 0.03,
    "severity": "NORMAL",
    "latitude": DEFAULT_LAT,
    "longitude": DEFAULT_LON,
    "camera_connected": False,
    "crack_detected": False,
    "camera_label": "NO CRACK DETECTED",
    "updated_at": "Starting..."
}

history = []
latest_frame = None


# =====================================================
# VIBRATION CLASSIFICATION
# =====================================================

def classify_vibration(value):
    if value >= SEVERE_THRESHOLD:
        return "SEVERE"
    elif value >= MODERATE_THRESHOLD:
        return "MODERATE"
    return "NORMAL"


# =====================================================
# RANDOM SENSOR VALUES
# =====================================================

def random_sensor_loop():
    lat, lon = DEFAULT_LAT, DEFAULT_LON

    while True:
        r = random.random()

        # mostly normal, sometimes moderate, rarely severe
        if r < 0.80:
            vibration = random.uniform(0.02, 0.18)
        elif r < 0.95:
            vibration = random.uniform(0.20, 0.55)
        else:
            vibration = random.uniform(0.60, 0.95)

        ax = random.uniform(-0.05, 0.05)
        ay = random.uniform(-0.05, 0.05)
        az = float(np.sqrt(max(0.0, 1 - ax ** 2 - ay ** 2)))

        # small random drift in position
        lat += random.uniform(-0.000010, 0.000010)
        lon += random.uniform(-0.000010, 0.000010)

        severity = classify_vibration(vibration)
        now = datetime.now()

        with lock:
            latest.update({
                "ax": float(ax),
                "ay": float(ay),
                "az": az,
                "vibration": float(vibration),
                "severity": severity,
                "latitude": lat,
                "longitude": lon,
                "updated_at": now.strftime("%Y-%m-%d %H:%M:%S")
            })

            history.append({
                "time": now.strftime("%H:%M:%S"),
                "vibration": float(vibration),
                "severity": severity
            })

            if len(history) > 120:
                history.pop(0)

        time.sleep(1)


# =====================================================
# CRACK DETECTION
# =====================================================

def detect_crack(frame):
    """
    Returns (crack_found, confidence).
    Currently always reports no crack.
    Plug your YOLO model here later, e.g.:
        results = model(frame)
        return len(results[0].boxes) > 0, float(results[0].boxes.conf.max())
    """
    return False, 0.0


# =====================================================
# CAMERA THREAD
# =====================================================

def placeholder_frame(text):
    frame = np.zeros((480, 800, 3), dtype=np.uint8)
    frame[:] = (35, 43, 50)
    cv2.putText(frame, text, (150, 245),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
    return frame


def camera_loop():
    global latest_frame

    cap = cv2.VideoCapture(CAMERA_INDEX)

    while True:
        if not cap.isOpened():
            with lock:
                latest["camera_connected"] = False
            with frame_lock:
                latest_frame = placeholder_frame("CAMERA NOT CONNECTED")
            time.sleep(2)
            cap.release()
            cap = cv2.VideoCapture(CAMERA_INDEX)
            continue

        ok, frame = cap.read()

        if not ok:
            with lock:
                latest["camera_connected"] = False
            time.sleep(0.5)
            continue

        frame = cv2.resize(frame, (800, 480))

        crack, conf = detect_crack(frame)

        label = "CRACK DETECTED" if crack else "NO CRACK DETECTED"
        color = (0, 0, 255) if crack else (0, 220, 120)

        cv2.putText(frame, label, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        with lock:
            latest["camera_connected"] = True
            latest["crack_detected"] = bool(crack)
            latest["camera_label"] = label

        with frame_lock:
            latest_frame = frame

        time.sleep(0.03)


# =====================================================
# VIDEO STREAM
# =====================================================

@app.route("/video_feed")
def video_feed():

    def generate():
        while True:
            with frame_lock:
                frame = None if latest_frame is None else latest_frame.copy()

            if frame is None:
                frame = placeholder_frame("STARTING CAMERA...")

            success, encoded = cv2.imencode(".jpg", frame)

            if success:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + encoded.tobytes()
                    + b"\r\n"
                )

            time.sleep(0.05)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# =====================================================
# STATUS API
# =====================================================

@app.route("/api/status")
def api_status():
    with lock:
        data = dict(latest)
        data["history"] = list(history)

    data["map_url"] = (
        f"https://www.google.com/maps?q="
        f"{data['latitude']},{data['longitude']}"
    )

    return jsonify(data)


@app.route("/health")
def health():
    return jsonify({"ok": True, "service": "Railway AI Monitoring"})


# =====================================================
# DASHBOARD HTML
# =====================================================

HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Railway AI Monitoring Dashboard</title>
<style>
* { box-sizing: border-box; }
body { margin: 0; background: #08111f; color: #eef5ff; font-family: Arial, sans-serif; }
header { padding: 25px 35px; background: #091322; border-bottom: 1px solid #29405e;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 15px; }
h1 { margin: 0; font-size: 27px; }
.subtitle { color: #9bb0cc; margin-top: 8px; }
.live { color: #40e0a0; border: 1px solid #286b5c; padding: 10px 15px; border-radius: 20px; }
main { max-width: 1550px; margin: auto; padding: 25px; }
.grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
.card { background: linear-gradient(140deg, #111e32, #192b46); border: 1px solid #2b4261;
    border-radius: 16px; padding: 20px; min-width: 0; }
.card h3 { color: #9bb0cc; font-size: 13px; margin-top: 0; }
.value { font-size: 28px; font-weight: bold; margin: 15px 0; }
.small { color: #9bb0cc; font-size: 13px; line-height: 1.7; }
.two { display: grid; grid-template-columns: 1.3fr 1fr; gap: 16px; margin-top: 18px; }
.camera { width: 100%; border-radius: 10px; background: black; }
.NORMAL { color: #40e0a0; }
.MODERATE { color: #ffd166; }
.SEVERE { color: #ff5c79; }
.maplink { display: inline-block; padding: 12px 18px; background: #40dfff; color: #04131e;
    text-decoration: none; border-radius: 9px; font-weight: bold; margin-top: 15px; }
table { width: 100%; margin-top: 20px; border-collapse: collapse; }
td, th { padding: 12px; text-align: left; border-bottom: 1px solid #2a3c56; }
th { color: #9bb0cc; }
.section { margin: 25px 0 12px; font-size: 20px; }
canvas { width: 100%; height: 240px; }
footer { text-align: center; color: #9bb0cc; padding: 25px; }
@media(max-width: 900px) {
    .grid { grid-template-columns: repeat(2, 1fr); }
    .two { grid-template-columns: 1fr; }
}
@media(max-width: 520px) {
    .grid { grid-template-columns: 1fr; }
    main { padding: 12px; }
}
</style>
</head>
<body>

<header>
<div>
<h1>🚆 Railway AI Monitoring</h1>
<div class="subtitle">ESP32 · MPU6050 vibration · GPS · Webcam crack detection</div>
</div>
<div class="live">● LIVE DASHBOARD</div>
</header>

<main>

<div class="grid">

<div class="card">
<h3>VIBRATION MAGNITUDE</h3>
<div class="value" id="vibration">--</div>
<div class="small">Dynamic magnitude (g)</div>
</div>

<div class="card">
<h3>SEVERITY</h3>
<div class="value" id="severity">WAITING</div>
<div class="small">MPU6050 vibration level</div>
</div>

<div class="card">
<h3>CAMERA DETECTION</h3>
<div class="value" id="crack" style="color:#40e0a0">--</div>
<div class="small">Webcam crack detection</div>
</div>

<div class="card">
<h3>CAMERA STATUS</h3>
<div class="value" id="camstatus" style="font-size:22px">--</div>
<div class="small" id="updated">--</div>
</div>

</div>

<div class="two">

<div class="card">
<h3>LIVE RAILWAY CAMERA</h3>
<img class="camera" src="/video_feed">
</div>

<div class="card">
<h3>GPS AND MAP LOCATION</h3>
<p>Latitude: <b id="latitude">--</b></p>
<p>Longitude: <b id="longitude">--</b></p>
<a class="maplink" id="maplink" href="#" target="_blank">Open location in Google Maps</a>

<h3 style="margin-top:25px">ACCELEROMETER AXES</h3>
<table>
<tr><th>Axis</th><th>Reading</th></tr>
<tr><td>AX</td><td id="ax">--</td></tr>
<tr><td>AY</td><td id="ay">--</td></tr>
<tr><td>AZ</td><td id="az">--</td></tr>
</table>
</div>

</div>

<div class="section">LIVE VIBRATION HISTORY</div>

<div class="card">
<canvas id="chart" width="1000" height="240"></canvas>
<div class="small">NORMAL &lt; 0.20 g · MODERATE ≥ 0.20 g · SEVERE ≥ 0.60 g</div>
</div>

</main>

<footer>Railway AI Monitoring Prototype</footer>

<script>
const $ = id => document.getElementById(id);

function drawChart(points) {
    const canvas = $("chart");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;

    ctx.clearRect(0, 0, w, h);

    const max = Math.max(0.8, ...points.map(p => Number(p.vibration) || 0));

    ctx.font = "13px Arial";
    ctx.fillStyle = "#9bb0cc";
    ctx.strokeStyle = "#2a3c56";
    ctx.lineWidth = 1;

    for (let i = 0; i <= 4; i++) {
        const y = 15 + i * (h - 35) / 4;
        ctx.beginPath();
        ctx.moveTo(45, y);
        ctx.lineTo(w - 10, y);
        ctx.stroke();
        ctx.fillText((max * (1 - i / 4)).toFixed(2), 3, y + 4);
    }

    if (points.length < 2) return;

    const yFor = v => h - 20 - (v / max) * (h - 40);

    [{value: 0.20, color: "#ffd166"}, {value: 0.60, color: "#ff5c79"}].forEach(t => {
        ctx.save();
        ctx.setLineDash([6, 5]);
        ctx.strokeStyle = t.color;
        ctx.beginPath();
        ctx.moveTo(45, yFor(t.value));
        ctx.lineTo(w - 10, yFor(t.value));
        ctx.stroke();
        ctx.restore();
    });

    ctx.strokeStyle = "#40dfff";
    ctx.lineWidth = 3;
    ctx.beginPath();

    points.forEach((p, i) => {
        const x = 45 + i * (w - 60) / (points.length - 1);
        const y = yFor(Number(p.vibration) || 0);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });

    ctx.stroke();
}

async function updateDashboard() {
    try {
        const response = await fetch("/api/status", {cache: "no-store"});
        const d = await response.json();

        $("vibration").textContent = Number(d.vibration).toFixed(3) + " g";
        $("severity").textContent = d.severity;
        $("severity").className = "value " + d.severity;

        $("ax").textContent = Number(d.ax).toFixed(4) + " g";
        $("ay").textContent = Number(d.ay).toFixed(4) + " g";
        $("az").textContent = Number(d.az).toFixed(4) + " g";

        $("latitude").textContent = Number(d.latitude).toFixed(6);
        $("longitude").textContent = Number(d.longitude).toFixed(6);
        $("maplink").href = d.map_url;

        $("crack").textContent = d.camera_label;
        $("crack").style.color = d.crack_detected ? "#ff5c79" : "#40e0a0";

        $("camstatus").textContent = d.camera_connected ? "CONNECTED" : "NOT CONNECTED";
        $("camstatus").style.color = d.camera_connected ? "#40e0a0" : "#ff5c79";
        $("updated").textContent = "Updated: " + d.updated_at;

        drawChart(d.history || []);
    } catch (error) {
        console.error(error);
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


# =====================================================
# START APPLICATION
# =====================================================

if __name__ == "__main__":

    print("=" * 55)
    print("RAILWAY AI MONITORING DASHBOARD")
    print("=" * 55)
    print("Dashboard: http://127.0.0.1:5000")
    print("=" * 55)

    threading.Thread(target=random_sensor_loop, daemon=True).start()
    threading.Thread(target=camera_loop, daemon=True).start()

    app.run(host=HOST, port=PORT, debug=False, threaded=True)

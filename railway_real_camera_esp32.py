import os
import time
import threading
from datetime import datetime
from collections import deque

import cv2
import numpy as np
from flask import Flask, jsonify, request, Response, render_template_string

app = Flask(__name__)

# ---------------- CONFIGURATION ----------------
HOST = "0.0.0.0"
PORT = 5000
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
TELEMETRY_TIMEOUT = 5

DEFAULT_LAT = 16.4992
DEFAULT_LON = 80.4991
MODERATE_THRESHOLD = 0.20
SEVERE_THRESHOLD = 0.60

data_lock = threading.Lock()
camera_lock = threading.Lock()

latest = {
    "ax": 0.0, "ay": 0.0, "az": 1.0,
    "vibration": 0.0, "severity": "WAITING",
    "mpu_valid": False, "gps_valid": False,
    "latitude": DEFAULT_LAT, "longitude": DEFAULT_LON,
    "robot_ip": "Not connected",
    "updated_at": "No telemetry received"
}
history = deque(maxlen=120)

last_telemetry_time = 0.0
camera = None
camera_frame = None
camera_status = "Camera starting"
camera_error = ""

# ---------------- HELPERS ----------------
def to_float(value, default=0.0):
    try:
        result = float(value)
        return result if result == result and abs(result) != float("inf") else default
    except (TypeError, ValueError):
        return default


def to_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)


def classify_vibration(value, mpu_valid):
    if not mpu_valid:
        return "SENSOR_ERROR"
    if value >= SEVERE_THRESHOLD:
        return "SEVERE"
    if value >= MODERATE_THRESHOLD:
        return "MODERATE"
    return "NORMAL"


# ---------------- ESP32 TELEMETRY API ----------------
@app.route("/api/telemetry", methods=["POST"])
def receive_telemetry():
    global last_telemetry_time

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Expected JSON"}), 400

    ax = to_float(payload.get("ax", payload.get("ax_g")), 0.0)
    ay = to_float(payload.get("ay", payload.get("ay_g")), 0.0)
    az = to_float(payload.get("az", payload.get("az_g")), 1.0)
    vibration = to_float(
        payload.get("vibration", payload.get("vibration_g")), 0.0
    )
    mpu_valid = to_bool(payload.get("mpu_valid"), True)
    gps_valid = to_bool(payload.get("gps_valid"), False)

    lat = to_float(payload.get("latitude"), DEFAULT_LAT)
    lon = to_float(payload.get("longitude"), DEFAULT_LON)

    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        gps_valid = False

    if not gps_valid:
        lat, lon = DEFAULT_LAT, DEFAULT_LON

    severity = classify_vibration(vibration, mpu_valid)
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
            "latitude": lat,
            "longitude": lon,
            "robot_ip": str(payload.get("robot_ip", request.remote_addr)),
            "updated_at": timestamp
        })
        history.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "vibration": vibration,
            "severity": severity
        })

    return jsonify({"ok": True, "severity": severity})


# ---------------- STATUS API ----------------
@app.route("/api/status")
def api_status():
    with data_lock:
        result = dict(latest)
        result["history"] = list(history)
        age = time.monotonic() - last_telemetry_time if last_telemetry_time else None

    result["esp32_connected"] = age is not None and age <= TELEMETRY_TIMEOUT
    result["telemetry_age_seconds"] = round(age, 1) if age is not None else None
    result["camera_status"] = camera_status
    result["camera_error"] = camera_error
    result["map_url"] = (
        f"https://www.google.com/maps?q={result['latitude']:.6f},"
        f"{result['longitude']:.6f}"
    )
    result["using_default_location"] = not result["gps_valid"]
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "service": "Railway monitoring dashboard",
        "camera_status": camera_status
    })


# ---------------- REAL WEBCAM ----------------
def camera_worker():
    global camera, camera_frame, camera_status, camera_error

    while True:
        try:
            if camera is None or not camera.isOpened():
                camera_status = "Opening webcam..."
                with camera_lock:
                    if camera is not None:
                        camera.release()
                    if os.name == "nt":
                        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
                    else:
                        camera = cv2.VideoCapture(CAMERA_INDEX)

                    if camera.isOpened():
                        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        camera.set(cv2.CAP_PROP_FPS, 20)
                        camera_error = ""
                        camera_status = f"Webcam connected (index {CAMERA_INDEX})"
                    else:
                        camera.release()
                        camera = None
                        camera_status = "Webcam unavailable"
                        camera_error = (
                            "Check that the webcam is connected and not being "
                            "used by another application. Try CAMERA_INDEX=1."
                        )

            if camera is None:
                time.sleep(2)
                continue

            with camera_lock:
                ok, frame = camera.read()

            if not ok or frame is None:
                camera_status = "Webcam opened but frame capture failed"
                camera_error = "Check webcam permissions, cable, or camera index."
                time.sleep(0.5)
                continue

            cv2.putText(
                frame, "LIVE WEBCAM - NO YOLO MODEL",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 220, 100), 2
            )
            camera_frame = frame
            camera_status = f"Live webcam running (index {CAMERA_INDEX})"
            camera_error = ""
            time.sleep(0.03)

        except Exception as exc:
            camera_status = "Camera error"
            camera_error = str(exc)
            time.sleep(2)


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            frame = camera_frame
            if frame is None:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                frame = blank
                cv2.putText(
                    frame, "WAITING FOR WEBCAM",
                    (100, 240), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 255, 255), 2
                )

            ok, encoded = cv2.imencode(".jpg", frame)
            if ok:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + encoded.tobytes() + b"\r\n"
                )
            time.sleep(0.05)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ---------------- DASHBOARD ----------------
HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Railway AI Monitoring</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#08111f;color:#eef5ff;font-family:Segoe UI,Arial,sans-serif}
header{padding:22px 28px;background:#091322;border-bottom:1px solid #29405e;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
h1{margin:0;font-size:25px}.sub,.small{color:#9bb0cc}.sub{margin-top:7px;font-size:13px}
main{max-width:1500px;margin:auto;padding:22px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px}
.card{background:linear-gradient(140deg,#111e32,#192b46);border:1px solid #2b4261;border-radius:16px;padding:19px;min-width:0}
.card h3{margin:0 0 15px;font-size:13px;color:#9bb0cc;letter-spacing:.4px}.value{font-size:27px;font-weight:750;overflow-wrap:anywhere;margin:10px 0}
.small{font-size:13px;line-height:1.7}.two{display:grid;grid-template-columns:1.3fr 1fr;gap:15px;margin-top:15px}
.camera{width:100%;min-height:250px;object-fit:contain;background:#03070e;border-radius:10px;display:block}
.pill{display:inline-block;padding:8px 12px;background:#253651;border-radius:24px;font-size:13px}
.NORMAL{color:#40e0a0}.MODERATE{color:#ffd166}.SEVERE,.SENSOR_ERROR{color:#ff5c79}
.maplink{display:inline-block;margin-top:12px;background:#40dfff;color:#04131e;padding:11px 15px;border-radius:9px;font-weight:750;text-decoration:none}
.status{padding:9px 12px;border-radius:20px;border:1px solid #52627a;font-size:12px;font-weight:bold}
.connected{color:#40e0a0;border-color:#286b5c}.disconnected{color:#ff5c79;border-color:#813b4b}
table{width:100%;border-collapse:collapse;margin-top:18px}td,th{padding:10px 6px;text-align:left;border-bottom:1px solid #2a3c56;font-size:13px}th{color:#9bb0cc}
.warning{padding:10px;border-radius:9px;background:#3b2c19;color:#ffe2a1;margin-top:12px;font-size:12px}
canvas{width:100%;height:210px;display:block}.section{margin:23px 0 12px;font-size:19px}
@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.two{grid-template-columns:1fr}}
@media(max-width:520px){main{padding:12px}.grid{grid-template-columns:1fr}.card{padding:14px}}
</style>
</head>
<body>
<header>
 <div><h1>🚆 Railway AI Monitoring</h1><div class="sub">ESP32 · MPU6050 vibration · GPS · Live webcam</div></div>
 <div id="connection" class="status disconnected">● ESP32 DISCONNECTED</div>
</header>
<main>
 <div class="grid">
  <div class="card"><h3>VIBRATION MAGNITUDE</h3><div class="value" id="vibration">--</div><div class="small">Accelerometer magnitude (g)</div></div>
  <div class="card"><h3>SEVERITY</h3><div class="value"><span id="severity" class="pill">WAITING</span></div><div class="small" id="mpuStatus">Waiting for ESP32</div></div>
  <div class="card"><h3>CAMERA STATUS</h3><div class="value" id="cameraStatusValue">Starting...</div><div class="small" id="cameraError"></div></div>
  <div class="card"><h3>ESP32 CONNECTION</h3><div class="value" style="font-size:19px" id="robotIP">Not connected</div><div class="small" id="updatedAt">No telemetry received</div></div>
 </div>
 <div class="two">
  <div class="card">
   <h3>LIVE WEBCAM</h3>
   <img class="camera" src="/video_feed" alt="Live webcam stream">
   <div class="small" id="cameraStatus">Waiting for camera...</div>
   <div class="warning">This is the actual laptop/USB webcam feed. YOLO crack detection is not enabled in this version.</div>
  </div>
  <div class="card">
   <h3>GPS AND MAP LOCATION</h3>
   <div style="margin:10px 0">GPS status: <b id="gpsStatus">Waiting</b></div>
   <div style="margin:10px 0">Latitude: <b id="latitude">--</b></div>
   <div style="margin:10px 0">Longitude: <b id="longitude">--</b></div>
   <a id="mapLink" class="maplink" href="https://www.google.com/maps" target="_blank" rel="noopener">Open location in Google Maps</a>
   <div class="warning" id="locationNote">GPS location not yet received.</div>
   <h3 style="margin-top:24px">ACCELEROMETER AXES</h3>
   <table><tr><th>Axis</th><th>Reading</th></tr><tr><td>AX</td><td id="ax">--</td></tr><tr><td>AY</td><td id="ay">--</td></tr><tr><td>AZ</td><td id="az">--</td></tr></table>
  </div>
 </div>
 <div class="section">LIVE VIBRATION HISTORY</div>
 <div class="card"><canvas id="chart" width="1000" height="240"></canvas><div class="small">NORMAL &lt; 0.20 g · MODERATE ≥ 0.20 g · SEVERE ≥ 0.60 g</div></div>
</main>
<script>
const $=id=>document.getElementById(id);
function fmt(v,n=4){const x=Number(v);return Number.isFinite(x)?x.toFixed(n):"--";}
function drawChart(points){
 const c=$("chart"),ctx=c.getContext("2d"),w=c.width,h=c.height;ctx.clearRect(0,0,w,h);
 const max=Math.max(.8,...points.map(p=>Number(p.vibration)||0));
 ctx.font="12px Segoe UI";ctx.fillStyle="#9bb0cc";ctx.strokeStyle="#2a3c56";
 for(let i=0;i<=4;i++){const y=18+i*(h-38)/4;ctx.beginPath();ctx.moveTo(45,y);ctx.lineTo(w-12,y);ctx.stroke();ctx.fillText((max*(1-i/4)).toFixed(2),3,y+4);}
 if(points.length<2){ctx.fillText("Waiting for ESP32 samples...",60,38);return;}
 const yf=v=>h-20-(v/max)*(h-40);
 [{v:.2,c:"#ffd166"},{v:.6,c:"#ff5c79"}].forEach(t=>{ctx.save();ctx.setLineDash([6,5]);ctx.strokeStyle=t.c;ctx.beginPath();ctx.moveTo(45,yf(t.v));ctx.lineTo(w-12,yf(t.v));ctx.stroke();ctx.restore();});
 ctx.strokeStyle="#40dfff";ctx.lineWidth=2.5;ctx.beginPath();
 points.forEach((p,i)=>{const x=45+i*(w-60)/(points.length-1),y=yf(Number(p.vibration)||0);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();
}
async function update(){
 try{
  const r=await fetch("/api/status",{cache:"no-store"});if(!r.ok)throw Error("Status API error");const d=await r.json();
  $("vibration").textContent=fmt(d.vibration,3)+" g";
  $("severity").textContent=d.severity||"WAITING";$("severity").className="pill "+(d.severity||"");
  $("mpuStatus").textContent=d.mpu_valid?"MPU6050 data received":"Waiting for valid MPU6050 data";
  $("robotIP").textContent=d.esp32_connected?"Connected · "+(d.robot_ip||"IP unknown"):"Not connected";
  $("connection").textContent=d.esp32_connected?"● ESP32 CONNECTED":"● ESP32 DISCONNECTED";
  $("connection").className="status "+(d.esp32_connected?"connected":"disconnected");
  $("updatedAt").textContent=d.esp32_connected?(d.updated_at+" · "+d.telemetry_age_seconds+"s ago"):"No recent telemetry";
  $("cameraStatus").textContent=d.camera_status||"Unknown";
  $("cameraStatusValue").textContent=(d.camera_status||"Unknown").includes("running")?"LIVE":"CHECK";
  $("cameraError").textContent=d.camera_error||"";
  $("ax").textContent=fmt(d.ax)+" g";$("ay").textContent=fmt(d.ay)+" g";$("az").textContent=fmt(d.az)+" g";
  $("latitude").textContent=fmt(d.latitude,6);$("longitude").textContent=fmt(d.longitude,6);
  $("gpsStatus").textContent=d.gps_valid?"VALID GPS FIX":"INVALID GPS — FALLBACK";
  $("locationNote").textContent=d.gps_valid?"Showing GPS coordinates from ESP32.":"Fallback: Vijayawada. Not the robot's confirmed position.";
  $("mapLink").href=d.map_url||"https://www.google.com/maps";
  drawChart(d.history||[]);
 }catch(e){$("updatedAt").textContent="Dashboard API error: "+e.message;}
}
update();setInterval(update,1000);
</script>
</body>
</html>
"""


@app.route("/")
def dashboard():
    return render_template_string(HTML)


# ---------------- START SERVER ----------------
if __name__ == "__main__":
    print("=" * 55)
    print("RAILWAY AI MONITORING DASHBOARD")
    print("Dashboard: http://127.0.0.1:5000")
    print(f"Webcam index: {CAMERA_INDEX}")
    print("ESP32 endpoint: http://YOUR_LAPTOP_IP:5000/api/telemetry")
    print("ESP32 shows CONNECTED only after real telemetry arrives.")
    print("=" * 55)

    threading.Thread(target=camera_worker, daemon=True).start()
    app.run(host=HOST, port=PORT, debug=False, threaded=True)

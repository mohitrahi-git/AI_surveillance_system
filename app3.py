import cv2
import time
import os
import threading
import webview
import numpy as np
import pandas as pd
from ultralytics import YOLO
from datetime import datetime
import winsound
import torch
import requests
from collections import defaultdict
from flask import Flask, render_template, Response, jsonify, send_file

app = Flask(__name__)

# ============================= TELEGRAM CONFIG =============================
TELEGRAM_TOKEN = "9180281214:AAFtixxFzP3vSNCatqZEpB_t47Y4Lu3FD04"
TELEGRAM_CHAT_ID = "5026388409"

def send_telegram_alert(message):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
        response = requests.post(url, json=payload, timeout=8)
        if response.status_code == 200:
            print(" Telegram Alert Sent!")
    except Exception:
        pass

# ============================= GPU SETUP =============================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f" Using Device: {device}")

torch.set_num_threads(4)

# ============================= CONFIG =============================
USE_VIDEO = False
VIDEO_PATH = "demo_surveillance.mp4"
log_file = "surveillance_log.csv"

# Cooldown for alerts
last_alert = {"zone 1": 0, "zone 2": 0, "zone 3": 0, "zone 4": 0}
COOLDOWN = 10

camera_lock = threading.Lock()
frame_lock = threading.Lock()
latest_dashboard_frame = None

def get_capture():
    global USE_VIDEO
    if USE_VIDEO:
        cap = cv2.VideoCapture(VIDEO_PATH)
        if not cap.isOpened():
            print(" Video file not found! Switching to Live...")
            USE_VIDEO = False
            return cv2.VideoCapture(0)
        print(" VIDEO DEMO Mode")
        return cap
    else:
        print(" LIVE CAMERA Mode")
        return cv2.VideoCapture(0)

cap = get_capture()

# ============================= MODELS =============================
fire_model = YOLO("fire.pt").to(device)
object_model = YOLO("yolo11m.pt").to(device)
weapon_model = YOLO("best_weapon.pt").to(device)

object_trackers = defaultdict(lambda: {"start_time": None, "last_pos": None, "stationary_time": 0})
abandoned_alerted = set()
crowd_start_time = None
fire_streak = 0

last_beep = 0
fps_start_time = time.time()
frame_count = 0
fps = 0

if not os.path.exists(log_file):
    pd.DataFrame(columns=["Time", "Zone", "Event", "Confidence"]).to_csv(log_file, index=False)

# ============================= HELPER FUNCTIONS =============================
def log_event(zone, event, confidence=0.0):
    current_time = time.time()
    alert_type = zone.lower()
    if current_time - last_alert.get(alert_type, 0) < COOLDOWN:
        return

    last_alert[alert_type] = current_time

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_data = pd.DataFrame([[now, zone, event, round(confidence, 2)]],
                            columns=["Time", "Zone", "Event", "Confidence"])
    try:
        old = pd.read_csv(log_file)
        new_data = pd.concat([old, new_data], ignore_index=True)
    except Exception:
        pass
    new_data.to_csv(log_file, index=False)

    alert_text = f" SURVEILLANCE ALERT!\nZone: {zone}\nEvent: {event}\nTime: {now}"
    if confidence > 0:
        alert_text += f"\nConfidence: {confidence:.2f}"
    threading.Thread(target=send_telegram_alert, args=(alert_text,), daemon=True).start()

def beep():
    global last_beep
    if time.time() - last_beep > 1.5:
        try:
            winsound.Beep(1300, 500)
        except Exception:
            pass
        last_beep = time.time()

def calculate_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

# ============================= SURVEILLANCE LOOP =============================
def run_surveillance():
    global cap, USE_VIDEO, latest_dashboard_frame, crowd_start_time, fire_streak
    global fps_start_time, frame_count, fps

    while True:
        with camera_lock:
            ret, frame = cap.read()
            if not ret:
                if USE_VIDEO:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.05)
                continue

        frame = cv2.resize(frame, (640, 480))
        original = frame.copy()

        frame_count += 1
        if time.time() - fps_start_time >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_start_time = time.time()

        # ==================== ZONE 1: FIRE ====================
        fire_frame = original.copy()
        fire_results = fire_model(fire_frame, imgsz=640, verbose=False, conf=0.55)
        fire_conf = 0.0
        fire_detected = False

        for r in fire_results:
            for box in r.boxes:
                c = float(box.conf[0])
                if c > fire_conf:
                    fire_conf = c
                fire_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(fire_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

        if fire_detected and fire_conf >= 0.65:
            fire_streak += 1
        else:
            fire_streak = 0

        if fire_streak >= 3:
            cv2.rectangle(fire_frame, (180, 80), (460, 130), (0, 0, 255), -1)
            cv2.putText(fire_frame, "FIRE ALERT", (200, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            beep()
            log_event("Zone 1", "Fire Detected", fire_conf)

        cv2.putText(fire_frame, "ZONE 1: FIRE", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    
        # ==================== OBJECT DETECTION ====================
        obj_frame = original.copy()
        weapon_frame = original.copy()
        activity_frame = original.copy()

        results = object_model.track(original, persist=True, tracker="bytetrack.yaml",
                                     imgsz=640, verbose=False, conf=0.22, device=device)

        current_persons = []
        person_count = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = object_model.names[cls]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                track_id = int(box.id[0]) if box.id is not None else None

                if label == "person" and conf >=0.40:
                    person_count += 1
                    current_persons.append((cx, cy))
                    cv2.rectangle(obj_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # ==================== ZONE 2: ABANDONED ====================
                if label in ["backpack", "handbag", "suitcase", "sports ball", "box", "laptop", "briefcase", "chair", "bench"]:
                    cv2.rectangle(obj_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(obj_frame, label.upper(), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

                    if track_id:
                        t = object_trackers[track_id]
                        if t["start_time"] is None:
                            t["start_time"] = time.time()
                            t["last_pos"] = (cx, cy)

                        dist = calculate_distance(t["last_pos"], (cx, cy))

                        if dist < 35:
                            t["stationary_time"] = time.time() - t["start_time"]
                        else:
                            t["start_time"] = time.time()
                            t["stationary_time"] = 0
                        t["last_pos"] = (cx, cy)

                        if t["stationary_time"] > 2.0:
                            is_abandoned = True
                            for px, py in current_persons:
                                if calculate_distance((cx, cy), (px, py)) < 220:
                                    is_abandoned = False
                                    break
                            if is_abandoned and track_id not in abandoned_alerted:
                                abandoned_alerted.add(track_id)
                                cv2.rectangle(obj_frame, (100, 80), (540, 140), (0, 0, 255), -1)
                                cv2.putText(obj_frame, "ABANDONED OBJECT!", (140, 115),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
                                beep()
                                log_event("Zone 2", f"Abandoned {label} (ID:{track_id})", conf)

                # ==================== ZONE 4: WEAPON ====================
                if label in ["knife", "scissors"] and conf >= 0.22 and person_count > 0:
                    cv2.rectangle(weapon_frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
                    cv2.putText(weapon_frame, "WEAPON DETECTED", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 255), 3)
                    beep()
                    log_event("Zone 4", f"Weapon: {label}", conf)

        # ==================== ZONE 3: ACTIVITY ====================
        cv2.putText(activity_frame, f"PERSON COUNT: {person_count}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if person_count >= 3:
            if crowd_start_time is None:
                crowd_start_time = time.time()
            if time.time() - crowd_start_time > 2.0:
                cv2.rectangle(activity_frame, (150, 90), (490, 140), (0, 165, 255), -1)
                cv2.putText(activity_frame, "CROWD GATHERING ALERT!", (170, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 3)
                beep()
                log_event("Zone 3", f"Crowd Gathering ({person_count} persons)")
        else:
            crowd_start_time = None

        cv2.putText(activity_frame, "ZONE 3: ACTIVITY", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

       
        # ==================== FIXED 4 GRID DASHBOARD ====================
        zone_h = 360
        zone_w = 640

        fire_frame = cv2.resize(fire_frame, (zone_w, zone_h))
        obj_frame = cv2.resize(obj_frame, (zone_w, zone_h))
        activity_frame = cv2.resize(activity_frame, (zone_w, zone_h))
        weapon_frame = cv2.resize(weapon_frame, (zone_w, zone_h))

        cv2.putText(obj_frame, "ZONE 2: ABANDONED", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.putText(weapon_frame, "ZONE 4: WEAPON", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 255), 2)

        top = np.hstack((fire_frame, obj_frame))
        bottom = np.hstack((activity_frame, weapon_frame))
        dashboard = np.vstack((top, bottom))

        with frame_lock:
            latest_dashboard_frame = dashboard.copy()

# ============================= FLASK STREAMING & ROUTES =============================
def generate_frames():
    while True:
        with frame_lock:
            if latest_dashboard_frame is None:
                time.sleep(0.05)
                continue
            ret, buffer = cv2.imencode('.jpg', latest_dashboard_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ret:
                continue
            frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/logs')
def get_logs():
    logs = []
    if os.path.exists(log_file):
        try:
            df = pd.read_csv(log_file).fillna("")
            logs = df.tail(30).iloc[::-1].to_dict(orient="records")
        except Exception:
            pass
    return jsonify({
        "logs": logs,
        "fps": fps,
        "mode": "VIDEO DEMO" if USE_VIDEO else "LIVE CAMERA"
    })

@app.route('/api/toggle_mode', methods=['POST'])
def toggle_mode():
    global cap, USE_VIDEO
    with camera_lock:
        USE_VIDEO = not USE_VIDEO
        cap.release()
        cap = get_capture()
    return jsonify({"mode": "VIDEO DEMO" if USE_VIDEO else "LIVE CAMERA"})

@app.route('/api/clear_logs', methods=['POST'])
def clear_logs():
    pd.DataFrame(columns=["Time", "Zone", "Event", "Confidence"]).to_csv(log_file, index=False)
    return jsonify({"status": "cleared"})

@app.route('/download_csv')
def download_csv():
    return send_file(log_file, as_attachment=True)

def start_flask():
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False, threaded=True)

if __name__ == '__main__':
    surveillance_thread = threading.Thread(target=run_surveillance, daemon=True)
    surveillance_thread.start()

    flask_thread = threading.Thread(target=start_flask, daemon=True)
    flask_thread.start()

    time.sleep(2.5)

    webview.create_window(
        title="AI Smart Surveillance System",
        url="http://127.0.0.1:5000",
        width=1366,
        height=768,
        resizable=True
    )
    webview.start()
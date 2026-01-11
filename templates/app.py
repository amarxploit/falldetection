import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import requests
from flask import Flask, render_template, Response, jsonify
from flask_socketio import SocketIO

# ==========================================
# CONFIGURATION
# ==========================================
WEBHOOK_A_URL = "https://trigger.macrodroid.com/c7e9aa5d-908a-44b8-85db-a9f011172f6b/popup" # Initial Fall Alert
WEBHOOK_B_URL = "https://trigger.macrodroid.com/c7e9aa5d-908a-44b8-85db-a9f011172f6b/fall" # Repeating Emergency Alert

GRACE_PERIOD = 30           # Seconds to wait after Fall (Webhook A)
B_LOOP_INTERVAL = 60        # Seconds between repeats of Webhook B

MOVEMENT_THRESHOLD = 0.035  
RATIO_THRESHOLD = 0.85      

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# --- ML Setup ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

class SystemState:
    NORMAL = "NORMAL"
    FALL_DETECTED = "FALL_DETECTED"
    EMERGENCY_LOOP = "EMERGENCY_LOOP"

class GlobalState:
    def __init__(self):
        self.current_state = SystemState.NORMAL
        self.fall_start_time = 0
        self.last_webhook_b_time = 0
        self.last_landmarks = None
        self.processed_frame = None
        self.lock = threading.Lock()
        self.logs = []

    def add_log(self, message):
        log_entry = {"time": time.strftime("%H:%M:%S"), "msg": message}
        self.logs.append(log_entry)
        if len(self.logs) > 15: self.logs.pop(0)
        socketio.emit('new_log', log_entry)

state = GlobalState()

# ==========================================
# WEBHOOK UTILITY
# ==========================================

def fire_webhook(url, name):
    payload = {"event": name, "timestamp": time.time(), "state": state.current_state}
    def send():
        try:
            requests.post(url, json=payload, timeout=5)
            state.add_log(f"🚀 SUCCESS: {name} fired.")
        except Exception as e:
            state.add_log(f"❌ ERROR firing {name}: {str(e)}")
    threading.Thread(target=send, daemon=True).start()

# ==========================================
# ML LOGIC
# ==========================================

def is_posture_fall(landmarks):
    all_y = [lm.y for lm in landmarks]
    all_x = [lm.x for lm in landmarks]
    ratio = (max(all_x) - min(all_x)) / (max(all_y) - min(all_y) + 1e-6)
    nose_y = landmarks[0].y
    hip_y = (landmarks[23].y + landmarks[24].y) / 2
    return (ratio > RATIO_THRESHOLD and abs(nose_y - hip_y) < 0.18)

def has_movement(new_landmarks):
    if state.last_landmarks is None:
        state.last_landmarks = new_landmarks
        return False
    indices = [11, 12, 23, 24]
    dist = sum([np.sqrt((new_landmarks[i].x - state.last_landmarks[i].x)**2 + (new_landmarks[i].y - state.last_landmarks[i].y)**2) for i in indices]) / 4
    state.last_landmarks = new_landmarks
    return dist > MOVEMENT_THRESHOLD

# ==========================================
# PROCESSING THREAD
# ==========================================

def camera_thread():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame, 1)
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        with state.lock:
            now = time.time()
            if results.pose_landmarks:
                mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                landmarks = results.pose_landmarks.landmark
                
                fall_detected = is_posture_fall(landmarks)
                moving = has_movement(landmarks)

                # 1. INITIAL FALL -> Fire Webhook A
                if state.current_state == SystemState.NORMAL and fall_detected:
                    state.current_state = SystemState.FALL_DETECTED
                    state.fall_start_time = now
                    state.add_log("⚠️ Fall Detected! Firing Webhook A...")
                    fire_webhook(WEBHOOK_A_URL, "WEBHOOK_A")

                # 2. GRACE PERIOD (30s)
                elif state.current_state == SystemState.FALL_DETECTED:
                    if moving:
                        state.current_state = SystemState.NORMAL
                        state.add_log("✅ Movement detected. Grace period cancelled.")
                    elif (now - state.fall_start_time) > GRACE_PERIOD:
                        state.current_state = SystemState.EMERGENCY_LOOP
                        state.last_webhook_b_time = 0 # Trigger Webhook B immediately
                        state.add_log("🚨 No movement for 30s! Entering Emergency Loop.")

                # 3. EMERGENCY LOOP -> Fire Webhook B every 1 min
                elif state.current_state == SystemState.EMERGENCY_LOOP:
                    if not fall_detected and moving:
                        state.current_state = SystemState.NORMAL
                        state.add_log("✅ Person recovered. Stopping Webhook B loop.")
                    
                    if (now - state.last_webhook_b_time) >= B_LOOP_INTERVAL:
                        state.add_log("📢 Firing Webhook B (Repeating)...")
                        fire_webhook(WEBHOOK_B_URL, "WEBHOOK_B")
                        state.last_webhook_b_time = now

            # Drawing status
            color = (0,255,0) if state.current_state == "NORMAL" else (0,165,255)
            if state.current_state == "EMERGENCY_LOOP": color = (0,0,255)
            cv2.putText(frame, f"STATE: {state.current_state}", (20, 50), 1, 2, color, 2)
            state.processed_frame = frame
        time.sleep(0.03)

# --- Routes ---
@app.route('/')
def index(): return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            with state.lock:
                if state.processed_frame is None: continue
                _, buffer = cv2.imencode('.jpg', state.processed_frame)
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.04)
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def get_status():
    with state.lock:
        countdown = max(0, GRACE_PERIOD - (time.time() - state.fall_start_time)) if state.current_state == "FALL_DETECTED" else 0
        return jsonify({"state": state.current_state, "countdown": int(countdown), "logs": state.logs})

@app.route('/cancel', methods=['POST'])
def cancel():
    with state.lock:
        state.current_state = SystemState.NORMAL
        state.add_log("User manually cleared all alerts.")
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    threading.Thread(target=camera_thread, daemon=True).start()
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
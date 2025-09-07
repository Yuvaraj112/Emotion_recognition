from flask import Flask, render_template, Response, jsonify
import cv2
import time
import numpy as np
import tensorflow as tf
from collections import Counter
import atexit
import pandas as pd
from datetime import date

app = Flask(__name__)

# -----------------------------
# Load Emotion Model
# -----------------------------
model = tf.keras.models.load_model("model/emotion_model.h5")
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# -----------------------------
# Global Variables
# -----------------------------
emotion_history = []
start_time = time.time()

# -----------------------------
# Initialize Camera
# -----------------------------
# Use CAP_DSHOW for Windows to avoid camera issues
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("❌ Cannot access the camera. Check if it's connected or in use.")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# -----------------------------
# Frame Generator
# -----------------------------
def gen_frames():
    global emotion_history, start_time
    while True:
        success, frame = cap.read()
        if not success:
            continue  # Skip if frame not read
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48, 48)) / 255.0
            roi_gray = np.expand_dims(roi_gray, axis=-1)
            roi_gray = np.expand_dims(roi_gray, axis=0)

            prediction = model.predict(roi_gray, verbose=0)
            emotion_label = class_names[np.argmax(prediction)]

            # Save every 2 seconds
            if time.time() - start_time >= 2:
                emotion_history.append(emotion_label)
                start_time = time.time()

            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, emotion_label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# -----------------------------
# Routes
# -----------------------------
@app.route('/')
def index():
    return render_template('index.html')  # Your HTML dashboard

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/mood_data')
def mood_data():
    counts = Counter(emotion_history)
    return jsonify(counts)

# -----------------------------
# Save Mood Logs on Exit
# -----------------------------
def save_mood_logs():
    if emotion_history:
        df = pd.DataFrame({"emotion": emotion_history})
        filename = f"mood_log_{date.today()}.csv"
        df.to_csv(filename, index=False)
        print(f"✅ Mood log saved as {filename}")

atexit.register(save_mood_logs)

# -----------------------------
# Start Flask App
# -----------------------------
if __name__ == "__main__":
    # Use threaded=True for multiple clients
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)

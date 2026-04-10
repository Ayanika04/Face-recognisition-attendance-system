import cv2
import numpy as np
from keras.models import load_model
import sqlite3
from datetime import datetime

# --- Load face classifier and model ---
classifier = cv2.CascadeClassifier("C:/Users/Ayanika/OneDrive/Desktop/Face Detection/Face Detection/haarcascade_frontalface_default.xml")
model = load_model("C:/Users/Ayanika/OneDrive/Desktop/Face Detection/Face Detection/final_model (2).h5")

# --- Connect to IP Webcam (use /video instead of /shot.jpg) ---
url = 'http://10.138.183.56:8080/video'  # 👈 change IP if different
cap = cv2.VideoCapture(url)

# --- Database setup ---
conn = sqlite3.connect('attendance.db')
cursor = conn.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    date TEXT,
    time TEXT
)
''')
conn.commit()

# --- Helper functions ---
def mark_attendance(name):
    date = datetime.now().strftime("%Y-%m-%d")
    time = datetime.now().strftime("%H:%M:%S")
    cursor.execute("SELECT * FROM attendance WHERE name=? AND date=?", (name, date))
    result = cursor.fetchone()
    if result is None:
        cursor.execute("INSERT INTO attendance (name, date, time) VALUES (?, ?, ?)", (name, date, time))
        conn.commit()
        print(f"Attendance marked for {name} at {time}")

def get_pred_label(pred):
    labels = ['Ayan', 'Swati']
    return labels[pred]

def preprocess(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (100, 100))
    img = cv2.equalizeHist(img)
    img = img.reshape(1, 100, 100, 1)
    img = img / 255.0
    return img

# --- Main loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    faces = classifier.detectMultiScale(frame, 1.5, 5)
    for x, y, w, h in faces:
        face = frame[y:y+h, x:x+w]
        face_pre = preprocess(face)
        pred = np.argmax(model.predict(face_pre))
        name = get_pred_label(pred)

        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)
        cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        mark_attendance(name)

    cv2.imshow("Face Recognition Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
conn.close()

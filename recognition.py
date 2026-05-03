import cv2
import face_recognition
import pickle
from datetime import datetime
from db import connect_db

from imutils import face_utils
import dlib
import numpy as np

# ---------------- LOAD MODELS ----------------
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# ---------------- BLINK VARIABLES ----------------
blink_count = 0
EYE_THRESHOLD = 0.2

def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

# ---------------- DATABASE FUNCTION ----------------
def mark_attendance(name):
    conn = connect_db()
    cursor = conn.cursor()

    now = datetime.now()
    date_today = now.strftime("%Y-%m-%d")
    time_now = now.strftime("%H:%M:%S")

    cursor.execute(
        "SELECT * FROM Attendance WHERE name=? AND date=?",
        (name, date_today)
    )
    result = cursor.fetchone()

    if result is None:
        cursor.execute(
            "INSERT INTO Attendance (name, date, time) VALUES (?, ?, ?)",
            (name, date_today, time_now)
        )
        conn.commit()
        print(f"Attendance marked for {name}")

    cursor.close()
    conn.close()

# ---------------- LOAD ENCODINGS ----------------
with open("encodings.pkl", "rb") as f:
    known_encodings, known_names = pickle.load(f)

print("Encodings loaded!")

cap = cv2.VideoCapture(0)

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # -------- LIVENESS DETECTION --------
    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[36:42]
        rightEye = shape[42:48]

        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0

        if ear < EYE_THRESHOLD:
            blink_count += 1

    # -------- FACE RECOGNITION --------
    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

        face_distances = face_recognition.face_distance(known_encodings, face_encoding)
        name = "Unknown"

        if len(face_distances) > 0:
            best_match_index = face_distances.argmin()

            if face_distances[best_match_index] < 0.45:
                name = known_names[best_match_index]

                # 🔥 APPLY LIVENESS CONDITION
                if blink_count > 2:
                    mark_attendance(name)

        # Draw box
        cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
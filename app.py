from flask import Flask, render_template, request, redirect, session
import pandas as pd
from db import connect_db
import matplotlib.pyplot as plt
import subprocess
from datetime import datetime

import face_recognition
import pickle

# Load encodings once
with open("encodings.pkl", "rb") as f:
    known_encodings, known_names = pickle.load(f)

from recognition import mark_attendance   # if function is there

app = Flask(__name__)
app.secret_key = "secret123"   # change later

# Dummy admin credentials
ADMIN_USER = "admin"
ADMIN_PASS = "1234"

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username == ADMIN_USER and password == ADMIN_PASS:
            session["logged_in"] = True
            return redirect("/dashboard")
        else:
            return "Invalid credentials"

    return render_template("login.html")


# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if not session.get("logged_in"):
        return redirect("/")

    conn = connect_db()
    df = pd.read_sql("SELECT * FROM Attendance", conn)
    conn.close()

    data = df.to_dict(orient="records")
    summary = df["name"].value_counts().to_dict()

    total_days = df["date"].nunique()

    percentage = {}
    for name, count in summary.items():
        percentage[name] = round((count / total_days) * 100, 2)

    # PIE CHART
    plt.figure(figsize=(5,5))
    df["name"].value_counts().plot(kind="pie", autopct='%1.1f%%')
    plt.title("Attendance Distribution")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig("static/pie.png")
    plt.close()

    # BAR CHART
    plt.figure(figsize=(6,4))
    df["name"].value_counts().plot(kind="bar")
    plt.title("Attendance Count")
    plt.xlabel("Students")
    plt.ylabel("Days Present")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("static/chart.png")
    plt.close()

    return render_template(
        "dashboard.html",
        data=data,
        summary=summary,
        percentage=percentage
    )

# ---------------- REGISTER USER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if not session.get("logged_in"):
        return redirect("/")

    if request.method == "POST":
        name = request.form["name"]

        # Run your existing register.py
        subprocess.run(["python", "register.py"], input=name, text=True)

        return "User registered successfully"

    return render_template("register.html")


# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# ---------------- CAMERA ----------------
@app.route("/camera")
def camera():
    return render_template("camera.html")

import base64
import numpy as np
import cv2

@app.route("/recognize", methods=["POST"])
def recognize():
    data = request.json["image"]

    # Decode image
    img_data = base64.b64decode(data.split(",")[1])
    np_arr = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    name = "Unknown"

    for face_encoding in face_encodings:
        face_distances = face_recognition.face_distance(known_encodings, face_encoding)

        if len(face_distances) > 0:
            best_match_index = face_distances.argmin()

            if face_distances[best_match_index] < 0.45:
                name = known_names[best_match_index]
                mark_attendance(name)

    return {"name": name}


if __name__ == "__main__":
    app.run(debug=True)



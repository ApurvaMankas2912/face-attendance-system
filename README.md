# 🎯 Face Recognition Attendance System

## 📌 Overview
An AI-based attendance system that uses face recognition and liveness detection to automatically mark attendance in real time.

## 🚀 Features
- Face detection using OpenCV
- Face recognition using deep learning embeddings
- Liveness detection (eye-blink detection)
- Automatic attendance marking
- Duplicate prevention (per day)
- SQL Server database integration
- Flask-based dashboard with analytics
- Admin login system
- Attendance percentage & visual charts

## 🛠 Tech Stack
- Python
- OpenCV
- face_recognition (dlib)
- Flask
- SQL Server
- Bootstrap
- Matplotlib
- Pandas

## ▶️ How to Run

1. Install dependencies:

pip install -r requirements.txt


2. Encode dataset:

python encode_faces.py


3. Run application:

python app.py


4. Open browser:

http://127.0.0.1:5000


## 📊 Output
- Real-time face recognition
- Attendance stored in database
- Dashboard with analytics (bar chart + pie chart)


## how to run project?
        In terminal : 
        python app.py

        👉And then Open:

        http://127.0.0.1:5000

🔁 EXACT FLOW TO MARK ATTENDANCE - if web cam is not working
🟢 Step 1: Start your web app (dashboard)
python app.py

👉 Open:

http://127.0.0.1:5000
🟢 Step 2: Start face recognition (THIS is important)

In another terminal:

python recognition.py

👉 This:

Opens webcam
Detects face
Marks attendance in database
🟢 Step 3: Check dashboard

👉 Refresh browser
👉 Attendance appears
import cv2
import os

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

name = input("Enter student name: ").strip()

dataset_path = "dataset"
person_path = os.path.join(dataset_path, name)
os.makedirs(person_path, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0
max_images = 30

print("\nPress 'S' to save image")
print("Press 'ESC' to exit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # print("Faces detected:", len(faces))   # 🔥 DEBUG

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Register Face", frame)

    key = cv2.waitKey(1) & 0xFF

    # print("Key pressed:", key)   # 🔥 DEBUG

    if key == ord('s'):
        print("S pressed")

        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            face = frame[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            file_path = os.path.join(person_path, f"{count}.jpg")
            cv2.imwrite(file_path, face)

            count += 1
            print(f"Saved {count}")
        else:
            print("No face detected → not saving")

    elif key == 27:
        print("ESC pressed")
        break

    if count >= max_images:
        break

cap.release()
cv2.destroyAllWindows()

print(f"\nDataset created for {name} with {count} images.")
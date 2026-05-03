import face_recognition
import os
import pickle

dataset_path = "dataset"

known_encodings = []
known_names = []

print("Encoding faces... Please wait.")

# Loop through each person folder
for person_name in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person_name)

    # Skip if not a directory
    if not os.path.isdir(person_path):
        continue

    print(f"Processing {person_name}...")

    # Loop through each image of that person
    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        try:
            # Load image
            image = face_recognition.load_image_file(image_path)

            # Get face encodings
            encodings = face_recognition.face_encodings(image)

            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(person_name)
            else:
                print(f"No face found in {image_name}")

        except Exception as e:
            print(f"Error processing {image_name}: {e}")

# Save encodings to file
with open("encodings.pkl", "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print("\n✅ Encoding complete!")
print(f"Total faces encoded: {len(known_encodings)}")
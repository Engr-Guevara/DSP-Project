"""
Train the face recognizer from your captured images.

Expected folder layout (folder name = person_id from the `persons` table):

    dataset/
        1/   img001.jpg ... img150.jpg
        2/   img001.jpg ... img150.jpg
        person_3/  ...        <- "person_3" also works

Run:  python train.py
"""
import os
import re
import sqlite3
import cv2
import numpy as np

from recognition import (MODEL_PATH, create_lbph, detect_faces, preprocess_face)

DATASET_PATH = "dataset"
DB_PATH = "database/attendance_system.db"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def registered_ids():
    if not os.path.isfile(DB_PATH):
        return set()
    conn = sqlite3.connect(DB_PATH)
    ids = {row[0] for row in conn.execute("SELECT person_id FROM persons")}
    conn.close()
    return ids


def load_dataset():
    faces, labels = [], []
    known_ids = registered_ids()

    if not os.path.isdir(DATASET_PATH):
        raise SystemExit(f"Dataset folder '{DATASET_PATH}' not found.")

    for folder in sorted(os.listdir(DATASET_PATH)):
        folder_path = os.path.join(DATASET_PATH, folder)
        match = re.search(r"\d+", folder)
        if not os.path.isdir(folder_path) or not match:
            continue

        person_id = int(match.group())
        if person_id not in known_ids:
            print(f"[!] Folder '{folder}': person_id {person_id} is not in the database - skipped.")
            continue

        used = skipped = 0
        for file in os.listdir(folder_path):
            if not file.lower().endswith(IMAGE_EXT):
                continue

            gray = cv2.imread(os.path.join(folder_path, file), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                skipped += 1
                continue

            boxes = detect_faces(gray, min_size=(40, 40))
            if boxes:
                face = preprocess_face(gray, boxes[0])
            else:
                # No face found: assume the image is already a tight face crop
                face = preprocess_face(gray)

            faces.append(face)
            labels.append(person_id)
            used += 1

        print(f"Person {person_id}: {used} images used, {skipped} unreadable")

    return faces, labels


def main():
    faces, labels = load_dataset()
    if not faces:
        raise SystemExit("No training images found.")

    print(f"\nTraining on {len(faces)} images of {len(set(labels))} people...")
    model = create_lbph()
    model.train(faces, np.array(labels))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.write(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
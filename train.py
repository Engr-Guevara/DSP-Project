"""
Builds the face database from your captured images.

Folder layout (folder name = person_id from the `persons` table):

    dataset/
        1/   img001.jpg ... img150.jpg
        2/   ...
        person_3/  ...      <- "person_3" also works

Run:  python train.py
"""
import os
import re
import sqlite3
import cv2
import numpy as np

from recognition import FaceEngine, EMBEDDINGS_PATH, TRAIN_MIN_SCORE, TRAIN_MAX_YAW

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


MIN_SCORE = TRAIN_MIN_SCORE   # set in recognition.py (depends on SIDE_VIEW_MODE)
MAX_YAW = TRAIN_MAX_YAW       # None = any head turn allowed
MIN_FACE_PX = 60   # ignore tiny faces


def is_good_face(face):
    """Reject back-of-head, extreme side profiles and tiny/unsure detections."""
    score = face[14]
    right_eye = (face[4], face[5])
    left_eye = (face[6], face[7])
    nose = (face[8], face[9])

    eye_x, eye_y = left_eye[0] - right_eye[0], left_eye[1] - right_eye[1]
    eye_dist = (eye_x ** 2 + eye_y ** 2) ** 0.5

    if score < MIN_SCORE or face[2] < MIN_FACE_PX or eye_dist < 1:
        return False

    mid_x = (right_eye[0] + left_eye[0]) / 2
    mid_y = (right_eye[1] + left_eye[1]) / 2

    # Nose offset measured ALONG the eye line, so a tilted head (roll)
    # is not mistaken for a turned head (yaw).
    yaw = abs((nose[0] - mid_x) * eye_x + (nose[1] - mid_y) * eye_y) / (eye_dist ** 2)
    return MAX_YAW is None or yaw <= MAX_YAW


def find_face(engine, image):
    """Return (face, image_used) for a clear face, or None to skip the photo."""
    h, w = image.shape[:2]
    scale = 640 / max(h, w)
    resized = cv2.resize(image, None, fx=scale, fy=scale)

    ph, pw = int(resized.shape[0] * 0.4), int(resized.shape[1] * 0.4)
    padded = cv2.copyMakeBorder(resized, ph, ph, pw, pw, cv2.BORDER_REPLICATE)

    for candidate in (resized, padded):
        faces = engine.detect(candidate)
        if faces and is_good_face(faces[0]):
            return faces[0], candidate
    return None


def main():
    if not os.path.isdir(DATASET_PATH):
        raise SystemExit(f"Dataset folder '{DATASET_PATH}' not found.")

    engine = FaceEngine()
    known_ids = registered_ids()
    embeddings, labels = [], []

    for folder in sorted(os.listdir(DATASET_PATH)):
        folder_path = os.path.join(DATASET_PATH, folder)
        match = re.search(r"\d+", folder)
        if not os.path.isdir(folder_path) or not match:
            continue

        person_id = int(match.group())
        if person_id not in known_ids:
            print(f"[!] Folder '{folder}': person_id {person_id} is not in the database - skipped.")
            continue

        used = no_face = 0
        for file in sorted(os.listdir(folder_path)):
            if not file.lower().endswith(IMAGE_EXT):
                continue

            image = cv2.imread(os.path.join(folder_path, file))
            if image is None:
                no_face += 1
                continue

            found = find_face(engine, image)
            if found is None:
                no_face += 1
                continue

            if isinstance(found, tuple):
                face, image = found      # padded image
            else:
                face = found

            embeddings.append(engine.embed(image, face))
            labels.append(person_id)
            used += 1

        print(f"Person {person_id}: {used} usable images, {no_face} skipped (no clear face / side or back view)")
        if used < 30:
            print(f"   [!] Few usable images for person {person_id} - recognition may be weak.")

    if not embeddings:
        raise SystemExit("No usable training images found.")

    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)
    np.savez(EMBEDDINGS_PATH,
             embeddings=np.array(embeddings, dtype=np.float32),
             labels=np.array(labels))
    print(f"\nSaved {len(embeddings)} face records of {len(set(labels))} people to {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
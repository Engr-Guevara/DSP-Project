"""
Guided face capture with automatic photo variations.

    python capture_faces.py

1. Type the folder name (use the person's ID number, e.g. 3 -> dataset/3/).
2. Follow the on-screen pose prompts. The box turns GREEN when the face is
   clear enough to use. Press SPACE to take each photo.
3. When done, each photo is automatically edited (rotated, brightened,
   darkened, saturated, desaturated). Variations where the face is no longer
   clear are discarded, and the rest are saved into the folder.
4. Then run:  python train.py

Keys: SPACE = capture    ESC = finish early (keeps what you already took)
"""
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

from recognition import FaceEngine, SIDE_VIEW_MODE
from train import is_good_face      # same quality rule train.py uses

DATASET_ROOT = "dataset"
DB_PATH = "database/attendance_system.db"
EDGE_MARGIN = 5

# (instruction shown on screen, how many photos to take)
# TIP: stand where people will really stand, at the real camera's height and distance.
# The box turns green only for angles the detector can actually see, which is also
# what the camera will be able to recognize later.
if SIDE_VIEW_MODE:
    POSES = [
        ("Look straight at the camera", 2),
        ("Turn your head about 30 degrees to YOUR LEFT", 3),
        ("Turn your head about 45 degrees to YOUR LEFT", 4),
        ("Turn as far LEFT as you can while the box stays GREEN", 3),
        ("Turn your head about 30 degrees to YOUR RIGHT", 3),
        ("Turn your head about 45 degrees to YOUR RIGHT", 4),
        ("Turn as far RIGHT as you can while the box stays GREEN", 3),
    ]   # 22 photos x 8 variations = up to 176 images
else:
    POSES = [
        ("Look straight at the camera", 5),
        ("Turn your head slightly to YOUR LEFT", 3),
        ("Turn your head slightly to YOUR RIGHT", 3),
        ("Tilt your chin slightly UP", 2),
        ("Tilt your chin slightly DOWN", 2),
        ("Smile, looking at the camera", 3),
        ("Step back one pace, look at the camera", 3),
    ]   # 21 photos x 8 variations = up to 168 images

# Mirror image of each photo (gives you the opposite side too).
# Set to False if the camera only ever sees ONE side of people's faces.
ADD_MIRRORED = True

# Variation settings
ROTATIONS = (50, -50)    # degrees
BRIGHTEN_BY = 50
DARKEN_BY = 50
SATURATE = 1.5           # multiply color intensity
DESATURATE = 0.4

WINDOW = "Face Capture - SPACE = capture, ESC = finish"


# ------------------------------------------------------------------
# Picture edits (same ideas as your picture editor)
# ------------------------------------------------------------------

def rotate(image, angle):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def shift_brightness(image, beta):
    return cv2.convertScaleAbs(image, alpha=1, beta=beta)


def scale_saturation(image, factor):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def make_variants(image):
    variants = {"original": image}
    for angle in ROTATIONS:
        side = "L" if angle > 0 else "R"
        variants[f"rot{side}{abs(angle)}"] = rotate(image, angle)
    variants["bright"] = shift_brightness(image, BRIGHTEN_BY)
    variants["dark"] = shift_brightness(image, -DARKEN_BY)
    variants["saturated"] = scale_saturation(image, SATURATE)
    variants["desaturated"] = scale_saturation(image, DESATURATE)
    if ADD_MIRRORED:
        variants["mirrored"] = cv2.flip(image, 1)
    return variants


# ------------------------------------------------------------------
# Quality check
# ------------------------------------------------------------------

def check_face(engine, image):
    """Return (box_or_None, usable). Usable = clear, fully visible, not turned too far."""
    faces = engine.detect(image)
    if not faces:
        return None, False

    face = faces[0]
    box = engine.box_of(face)
    x, y, w, h = box
    img_h, img_w = image.shape[:2]
    fully_visible = (
        x > EDGE_MARGIN and y > EDGE_MARGIN
        and x + w < img_w - EDGE_MARGIN and y + h < img_h - EDGE_MARGIN
    )
    return box, bool(fully_visible and is_good_face(face))


# ------------------------------------------------------------------
# Setup helpers
# ------------------------------------------------------------------

def show_registered_people():
    if not os.path.isfile(DB_PATH):
        return
    try:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute("SELECT person_id, name FROM persons ORDER BY person_id").fetchall()
        conn.close()
    except sqlite3.Error:
        return
    if rows:
        print("\nRegistered people:")
        for person_id, name in rows:
            print(f"   {person_id}: {name}")


def ask_folder():
    show_registered_people()
    name = input("\nFolder name to save into (use the person's ID number, e.g. 3): ").strip().strip('"')
    if not name:
        raise SystemExit("No folder name given.")

    folder = name if os.path.isabs(name) else os.path.join(DATASET_ROOT, name)

    if not re.search(r"\d+", os.path.basename(folder)):
        print("[!] Note: train.py reads the person_id from the number in the folder name.")
        print("    This folder has no number, so train.py will skip it until you rename it.")

    os.makedirs(folder, exist_ok=True)
    return folder


def open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    return cap


# ------------------------------------------------------------------
# Capture
# ------------------------------------------------------------------

def draw_banner(display, lines):
    cv2.rectangle(display, (0, 0), (display.shape[1], 12 + 32 * len(lines)), (0, 0, 0), -1)
    for i, (text, color) in enumerate(lines):
        cv2.putText(display, text, (15, 32 + 32 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def capture_photos(engine):
    sequence = [text for text, count in POSES for _ in range(count)]
    captured = []

    cap = open_camera()
    message, message_until = "", 0.0

    while len(captured) < len(sequence):
        ret, frame = cap.read()
        if not ret:
            print("Unable to access camera")
            break

        box, usable = check_face(engine, frame)

        display = cv2.flip(frame, 1)           # mirror preview (the saved photo is NOT mirrored)
        if box is not None:
            x, y, w, h = box
            x = display.shape[1] - x - w
            color = (0, 200, 0) if usable else (0, 0, 255)
            cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)

        now = cv2.getTickCount() / cv2.getTickFrequency()
        status = "Ready - press SPACE" if usable else "Face not clear / too turned / cut off"
        lines = [
            (f"Photo {len(captured) + 1} of {len(sequence)}:  {sequence[len(captured)]}", (255, 255, 255)),
            (status, (0, 220, 0) if usable else (0, 120, 255)),
        ]
        if now < message_until:
            lines.append((message, (0, 255, 255)))
        draw_banner(display, lines)

        cv2.imshow(WINDOW, display)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break
        if key == 32:
            if usable:
                captured.append(frame.copy())
                message = f"Captured {len(captured)}!"
            else:
                message = "Not saved - adjust and try again"
            message_until = now + 1.0

    cap.release()
    cv2.destroyAllWindows()
    return captured


# ------------------------------------------------------------------
# Edit, filter and save
# ------------------------------------------------------------------

def save_variants(engine, captured, folder):
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    kept, dropped = Counter(), Counter()

    for number, frame in enumerate(captured, start=1):
        for variant, image in make_variants(frame).items():
            _, usable = check_face(engine, image)
            if usable:
                path = os.path.join(folder, f"{session}_p{number:02d}_{variant}.jpg")
                cv2.imwrite(path, image)
                kept[variant] += 1
            else:
                dropped[variant] += 1

    print(f"\n{'Variation':<14}{'Saved':>7}{'Discarded':>11}")
    for variant in make_variants(captured[0]):
        print(f"{variant:<14}{kept[variant]:>7}{dropped[variant]:>11}")

    total = sum(kept.values())
    print(f"\n{total} images saved to {folder}")
    return total


def main():
    folder = ask_folder()
    engine = FaceEngine()

    print("\nGet ready. Follow the on-screen prompts. A GREEN box means the photo will be usable.")
    captured = capture_photos(engine)

    if not captured:
        print("No photos captured.")
        return

    print(f"\nCaptured {len(captured)} photos. Creating and filtering variations...")
    save_variants(engine, captured, folder)
    print("Next step:  python train.py")


if __name__ == "__main__":
    main()
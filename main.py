import os
import time
import threading
import traceback
from collections import deque, Counter
import cv2
import numpy as np
import tkinter as tk
from tkinter import font
from PIL import Image, ImageTk, ImageDraw
from datetime import datetime

import security_log
from recognition import FaceRecognizer


BG = "#050D1C"
PANEL = "#0A1426"
BLUE = "#168BFF"
LIGHT_BLUE = "#63A5FF"
WHITE = "#F1F5FF"
GRAY = "#A9B9D5"
GREEN = "#00D99A"

root = tk.Tk()
root.title("Camera Recognition System")
root.configure(bg=BG)

root.attributes("-fullscreen", True)

root.bind("<Escape>", lambda event: close_application())


header = tk.Frame(root, bg=BG, height=75)
header.pack(fill="x", padx=25, pady=(15, 5))
header.pack_propagate(False)

status_frame = tk.Frame(header, bg=PANEL, highlightbackground=BLUE, highlightthickness=1)

status_frame.pack(side="right", padx=(15, 10), pady=10)

status_label = tk.Label(status_frame, text="●  Live Detection", font=("Arial", 13, "bold"), fg=GREEN, bg=PANEL, padx=15, pady=8)
status_label.pack()

time_label = tk.Label(header, text="", font=("Arial", 14), fg=WHITE, bg=BG)
time_label.pack(side="right", padx=15)


def update_clock():
    current_time = datetime.now().strftime("%b %d, %Y   %H:%M:%S")
    time_label.config(text=current_time)
    root.after(1000, update_clock)


update_clock()



main_frame = tk.Frame(root, bg=BG)
main_frame.pack(fill="both", expand=True, padx=20, pady=10)

main_frame.grid_columnconfigure(0, weight=62)
main_frame.grid_columnconfigure(1, weight=38)
main_frame.grid_rowconfigure(0, weight=1)



camera_frame = tk.Frame(main_frame, bg=PANEL, highlightbackground=BLUE, highlightthickness=2)
camera_frame.place(relx=0, rely=0, relwidth=0.64, relheight=1)

camera_label = tk.Label(camera_frame, text="Initializing Camera...", font=("Arial", 18), fg=WHITE, bg=PANEL)
camera_label.pack(fill="both", expand=True)

right_frame = tk.Frame(main_frame, bg=BG)
right_frame.place(relx=0.66, rely=0, relwidth=0.34, relheight=1)

right_frame.grid_rowconfigure(0, weight=55)
right_frame.grid_rowconfigure(1, weight=35)
right_frame.grid_rowconfigure(2, weight=10)

profile_frame = tk.Frame(right_frame, bg=PANEL, highlightbackground=BLUE, highlightthickness=2)
profile_frame.place(relx=0, rely=0, relwidth=1, relheight=0.52)

profile_label = tk.Label(profile_frame, bg=PANEL)
profile_label.pack(fill="both", expand=True, padx=8, pady=8)


def create_silhouette(width=480, height=440):

    image = Image.new("RGB", (width, height), "#8794AD")

    draw = ImageDraw.Draw(image)
    draw.ellipse((width * 0.30, height * 0.10, width * 0.70, height * 0.62), fill="#101827")
    draw.rectangle((width * 0.42, height * 0.52, width * 0.58, height * 0.80), fill="#101827")
    draw.ellipse((width * 0.04, height * 0.65, width * 0.96, height * 1.35), fill="#101827")

    return image


silhouette_image = create_silhouette()

def display_silhouette(event=None):

    width = profile_label.winfo_width()
    height = profile_label.winfo_height()

    if width <= 1 or height <= 1:
        return

    image = silhouette_image.resize(
        (width, height),
        Image.Resampling.LANCZOS
    )

    photo = ImageTk.PhotoImage(image)

    profile_label.config(image=photo)
    profile_label.image = photo

profile_label.bind("<Configure>", display_silhouette)


def display_profile_image(image_path):

    width = profile_label.winfo_width()
    height = profile_label.winfo_height()

    if width <= 1 or height <= 1:
        return

    image = Image.open(image_path)

    image = image.resize(
        (width, height),
        Image.Resampling.LANCZOS
    )

    photo = ImageTk.PhotoImage(image)

    profile_label.config(image=photo)
    profile_label.image = photo


info_frame = tk.Frame(right_frame, bg=PANEL, highlightbackground=BLUE, highlightthickness=2)
info_frame.place(relx=0, rely=0.54, relwidth=1, relheight=0.30)
info_frame.grid_columnconfigure(0, weight=1)

record_frame = tk.Frame(right_frame, bg=PANEL, highlightbackground=BLUE, highlightthickness=2)
record_frame.place( relx=0, rely=0.86, relwidth=1, relheight=0.14)

record_label = tk.Label(record_frame, text="Disciplinary Record:", font=("Arial", 14, "bold"), fg=WHITE, bg=PANEL)
record_label.pack(pady=(8, 2))

record_value = tk.Label(record_frame, text="--", font=("Arial", 13), fg=WHITE, bg=PANEL)
record_value.pack(pady=(0, 8))


fields = [
    "Name",
    "Age",
    "Gender",
    "Time of Arrival",
    "Occupation",
]

values = {}
for index, field in enumerate(fields):

    row_frame = tk.Frame(info_frame, bg=PANEL)
    row_frame.pack(fill="both", expand=True, padx=18, pady=2)

    name_label = tk.Label(row_frame, text=field, font=("Arial", 13), fg=GRAY, bg=PANEL, anchor="w", width=16)

    name_label.pack(side="left")

    colon_label = tk.Label(
        row_frame,
        text=":",
        font=("Arial", 14),
        fg=WHITE,
        bg=PANEL
    )

    colon_label.pack(side="left", padx=8)

    value_label = tk.Label(
        row_frame,
        text="--",
        font=("Arial", 13),
        fg=WHITE,
        bg=PANEL,
        anchor="w"
    )

    value_label.pack(
        side="left",
        fill="x",
        expand=True
    )

    values[field] = value_label


# ==============================
# PROFILE UPDATE FUNCTIONS
# ==============================

def clear_profile():

    """Default state: nobody detected."""

    for field in fields:
        values[field].config(text="--")

    record_value.config(text="--")

    display_silhouette()


def unknown_person(label=None, arrival=None):

    """Person detected, but not recognized. Shows their unknown_N label."""

    values["Name"].config(text=label or "UNKNOWN")
    values["Age"].config(text="--")
    values["Gender"].config(text="--")

    values["Time of Arrival"].config(
        text=arrival or datetime.now().strftime("%b %d, %Y %H:%M:%S")
    )

    values["Occupation"].config(text="--")
    record_value.config(text="--")

    display_silhouette()


def update_profile(person):

    for field in fields:

        value = person.get(field, "--")

        values[field].config(text=str(value))

    record_value.config(text=person.get("Disciplinary Record", "--"))

    image_path = person.get("Image")
    if image_path and os.path.isfile(image_path):
        display_profile_image(image_path)
    else:
        display_silhouette()

clear_profile()


# ==============================
# FACE RECOGNITION STATE
# ==============================

recognizer = FaceRecognizer()

RECENT_FRAMES = 10       # each face is judged over its last N usable frames

# How much evidence confirms a person. A face is confirmed when ANY rule is met:
# (number of matching frames, minimum average of that many best scores).
# Very clear matches confirm fast (good for people walking past); weaker matches
# must hold up for longer (good for avoiding wrong identities).
CONFIRM_RULES = [
    (2, 0.60),
    (3, 0.52),
    (5, 0.47),
]

UNKNOWN_MIN_FRAMES = 8   # usable frames without a confirmed match before a face is logged as unknown_N

LOST_AFTER = 3.0         # seconds with no face at all before the panel resets
TRACK_TIMEOUT = 2.5      # forget a tracked face after this many seconds unseen
TRACK_MATCH_FACTOR = 2.0 # a face may move up to this many face-widths between checks and
                         # still count as the same person (walking people move fast)

state = {
    "seq": 0,             # last recognition result already handled
    "overlays": [],       # (box, label, color) per face, used for drawing
    "shown": "none",      # panel: "none" = empty, None = UNKNOWN, or a person_id
    "last_face_time": 0.0,
}
tracks = []               # one entry per face currently in view
name_cache = {}


def show_recognized(person_id, clean_frame, confidence):

    person = security_log.get_person(person_id)

    if person is None:
        unknown_person()
        return

    name_cache[person_id] = person["Name"]

    arrival = security_log.get_today_arrival(person_id)

    if security_log.should_log(person_id):
        # Capture the image and record the arrival
        logged_time = security_log.log_arrival(
            person_id, person["Name"], clean_frame, confidence
        )
        arrival = arrival or logged_time

    person["Time of Arrival"] = arrival
    update_profile(person)


def person_name(person_id):

    if person_id not in name_cache:
        person = security_log.get_person(person_id)
        name_cache[person_id] = person["Name"] if person else f"ID {person_id}"

    return name_cache[person_id]


def center(box):
    x, y, w, h = box
    return (x + w / 2, y + h / 2)


def assign_tracks(results, now):

    """Match each detected face to an existing track (or start a new one)."""

    pairs = []
    taken = set()

    for result in results:

        box = result[0]
        cx, cy = center(box)
        best, best_dist = None, None

        for track in tracks:
            if id(track) in taken:
                continue
            tx, ty = center(track["box"])
            dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
            if dist < max(box[2], box[3]) * TRACK_MATCH_FACTOR and (best is None or dist < best_dist):
                best, best_dist = track, dist

        if best is None:
            best = {
                "box": box,
                "votes": deque(maxlen=RECENT_FRAMES),
                "scores": {},
                "ignored": 0,         # frames where the face was unusable (tilted, tiny, ...)
                "features": deque(maxlen=RECENT_FRAMES),   # face fingerprints, for unknown people
                "max_score": 0.0,     # closest score to any registered person
                "label": None,        # "unknown_N" once logged as an unknown person
                "person": None,       # None = undecided, "unknown", or a person_id
                "last_seen": now,
            }
            tracks.append(best)

        taken.add(id(best))
        best["box"] = box
        best["last_seen"] = now
        pairs.append((best, result))

    return pairs


def evidence_ok(scores):

    """True if the match scores satisfy any rule in CONFIRM_RULES."""

    ranked = sorted(scores, reverse=True)

    for needed, minimum in CONFIRM_RULES:
        if len(ranked) >= needed and sum(ranked[:needed]) / needed >= minimum:
            return True

    return False


def report_track(track):

    """Console note explaining why a face that passed by was not confirmed."""

    if track["person"] not in (None, "unknown"):
        return

    hits = Counter(p for p in track["votes"] if p is not None)

    if hits:
        person_id, count = hits.most_common(1)[0]
        top = [round(s, 2) for s in sorted(track["scores"][person_id], reverse=True)[:3]]
        print(f"[pass not confirmed] best guess ID {person_id}: {count} matching frames, "
              f"top scores {top}. Rules need {CONFIRM_RULES}")
    elif track["votes"]:
        print(f"[pass not confirmed] face usable in {len(track['votes'])} frames but matched nobody")
    elif track["ignored"]:
        print(f"[pass not confirmed] face seen but ignored in {track['ignored']} frames "
              f"(cut off / tilted / too small / low detector confidence)")


def register_unknown(track, clean_frame):

    """Give an unrecognized face an unknown_N number and log the visit."""

    features = [f for f in track["features"] if f is not None]
    if not features:
        return

    mean = np.mean(features, axis=0)
    mean = mean / (np.linalg.norm(mean) + 1e-9)

    unknown_id = security_log.find_or_create_unknown(mean)
    label = f"unknown_{unknown_id}"
    track["label"] = label

    arrival = None
    if security_log.should_log_unknown(label):
        arrival = security_log.log_unknown(unknown_id, clean_frame, track["max_score"])

    if state["shown"] == "none":
        unknown_person(label, arrival)
        state["shown"] = None


def update_track(track, clean_frame):

    votes = track["votes"]
    hits = Counter(p for p in votes if p is not None)

    if hits:
        candidate, count = hits.most_common(1)[0]
        scores = track["scores"][candidate]

        # Strong evidence only (see CONFIRM_RULES)
        if evidence_ok(scores):
            average = sum(scores) / len(scores)
            if track["person"] != candidate:
                track["person"] = candidate
                show_recognized(candidate, clean_frame, average)
                state["shown"] = candidate
            return

    # Not confirmed after enough usable frames: this is someone we do not know
    if track["person"] is None and len(votes) >= UNKNOWN_MIN_FRAMES:
        track["person"] = "unknown"
        register_unknown(track, clean_frame)


def handle_results(clean_frame, results):

    now = time.time()

    pairs = assign_tracks(results, now)
    alive = [t for t in tracks if now - t["last_seen"] <= TRACK_TIMEOUT]
    for ended in tracks:
        if ended not in alive:
            report_track(ended)
    tracks[:] = alive

    if not results:
        state["overlays"] = []
        if state["shown"] != "none" and now - state["last_face_time"] > LOST_AFTER:
            clear_profile()
            state["shown"] = "none"
        return

    state["last_face_time"] = now

    for track, (box, person_id, score, feature) in pairs:

        if score is None:
            track["ignored"] += 1
            continue    # unusable face: no evidence either way

        track["votes"].append(person_id)
        track["features"].append(feature)
        track["max_score"] = max(track["max_score"], score)

        if person_id is not None:
            track["scores"].setdefault(person_id, deque(maxlen=RECENT_FRAMES)).append(score)

        update_track(track, clean_frame)

    overlays = []
    for track, (box, person_id, score, feature) in pairs:
        if track["person"] == "unknown":
            overlays.append((box, track["label"] or "UNKNOWN", (255, 80, 80)))
        elif track["person"] is not None:
            overlays.append((box, person_name(track["person"]), (0, 217, 154)))
        else:
            overlays.append((box, "", (255, 200, 0)))      # still analyzing

    state["overlays"] = overlays


def draw_results(rgb_frame):

    """Draw boxes on the already-mirrored RGB frame."""

    frame_width = rgb_frame.shape[1]

    for (x, y, w, h), label, color in state["overlays"]:

        x = frame_width - x - w       # mirror the box to match the flipped frame

        cv2.rectangle(rgb_frame, (x, y), (x + w, y + h), color, 2)

        if label:
            cv2.putText(
                rgb_frame, label, (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
            )


# ==============================
# OPENCV CAMERA
# ==============================

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # always work with the newest frame


class RecognitionWorker(threading.Thread):

    """
    Runs face recognition in the background on the newest camera frame, as fast as it can,
    so the video stays smooth AND people walking past get as many looks as possible.
    """

    def __init__(self, recognizer):
        super().__init__(daemon=True)
        self.recognizer = recognizer
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.running = True
        self.waiting_frame = None
        self.result = None
        self.sequence = 0
        self.last_error = None

    def submit(self, frame):
        with self.lock:
            self.waiting_frame = frame      # older unprocessed frames are skipped
        self.wake.set()

    def run(self):
        while self.running:
            self.wake.wait(0.5)
            self.wake.clear()

            with self.lock:
                frame, self.waiting_frame = self.waiting_frame, None
            if frame is None:
                continue

            try:
                results = self.recognizer.identify(frame)
            except Exception:
                error_text = traceback.format_exc()
                if error_text != self.last_error:       # print each new error once
                    self.last_error = error_text
                    print(error_text)
                continue

            with self.lock:
                self.result = (frame, results)
                self.sequence += 1

    def latest(self, last_sequence):
        """Return (result, sequence) if there is something new, else (None, last_sequence)."""
        with self.lock:
            if self.result is not None and self.sequence != last_sequence:
                return self.result, self.sequence
        return None, last_sequence


worker = RecognitionWorker(recognizer)
worker.start()


def update_camera():

    ret, frame = cap.read()

    if ret:

        # --- Recognition runs in the background on the RAW (un-mirrored) frame ---
        worker.submit(frame)

        item, state["seq"] = worker.latest(state["seq"])

        if item is not None:
            try:
                handle_results(*item)
            except Exception:
                error_text = traceback.format_exc()
                if state.get("last_error") != error_text:     # print each new error once
                    state["last_error"] = error_text
                    print(error_text)

        # --- Display ---

        # Mirror the camera feed
        display = cv2.flip(frame, 1)

        # Convert BGR to RGB
        display = cv2.cvtColor(
            display,
            cv2.COLOR_BGR2RGB
        )

        draw_results(display)

        # Get camera display dimensions
        width = camera_label.winfo_width()
        height = camera_label.winfo_height()

        if width > 10 and height > 10:

            display = cv2.resize(
                display,
                (width, height)
            )

            image = Image.fromarray(display)

            photo = ImageTk.PhotoImage(image)

            camera_label.config(image=photo)
            camera_label.image = photo

    else:

        camera_label.config(
            text="Camera Not Available",
            image=""
        )

    root.after(15, update_camera)


# ==============================
# START APPLICATION
# ==============================

root.after(100, display_silhouette)
root.after(100, update_camera)


def close_application():

    worker.running = False
    worker.wake.set()

    if cap.isOpened():
        cap.release()

    root.destroy()



root.protocol("WM_DELETE_WINDOW", close_application)
root.after(300, display_silhouette)
root.mainloop()
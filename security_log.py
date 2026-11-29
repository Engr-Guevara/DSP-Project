import os
import sqlite3
from datetime import datetime

import cv2
import numpy as np
from openpyxl import Workbook, load_workbook

DB_PATH = "database/attendance_system.db"
CAPTURE_FOLDER = "captured_images"
EXCEL_PATH = "exports/security_log.xlsx"

DB_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
DISPLAY_TIME_FORMAT = "%b %d, %Y %H:%M:%S"

# Two unknown faces with at least this similarity are treated as the SAME stranger.
# Too low -> different strangers get merged. Too high -> one stranger gets many numbers.
UNKNOWN_MATCH_THRESHOLD = 0.45
EXCEL_HEADERS = ["Date", "Person ID", "Name", "Time of Arrival", "Captured Image", "Confidence"]


def _connect():
    return sqlite3.connect(DB_PATH)


# Columns the system needs. If your existing database was created from an older
# schema, any missing ones are added automatically (existing data is untouched).
EXPECTED_COLUMNS = {
    "persons": {
        "name": "TEXT", "age": "INTEGER", "gender": "TEXT",
        "occupation": "TEXT", "description": "TEXT", "id_photo": "TEXT",
    },
    "attendance": {
        "person_id": "INTEGER", "recognition_status": "TEXT", "timestamp": "TEXT",
        "captured_image": "TEXT", "confidence": "REAL", "label": "TEXT",
    },
}


def ensure_schema():
    if not os.path.isfile(DB_PATH):
        print(f"[!] {DB_PATH} not found. Run database.py first.")
        return

    conn = _connect()
    for table, columns in EXPECTED_COLUMNS.items():
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if not existing:
            print(f"[!] Table '{table}' is missing. Run database.py first.")
            continue
        for column, col_type in columns.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
                print(f"[fixed] Added missing column {table}.{column}")
    # Faces of people who are not registered, so the same stranger keeps the same number
    conn.execute("""
        CREATE TABLE IF NOT EXISTS unknown_people (
            unknown_id INTEGER PRIMARY KEY AUTOINCREMENT,
            first_seen TEXT,
            embedding BLOB,
            samples INTEGER
        )
    """)
    conn.commit()
    conn.close()


ensure_schema()


def get_person(person_id):
    """Fetch a person from the database, shaped for main.py's profile panel."""
    conn = _connect()
    row = conn.execute(
        """SELECT name, age, gender, occupation, description, id_photo
           FROM persons WHERE person_id = ?""",
        (person_id,),
    ).fetchone()
    conn.close()

    if row is None:
        return None

    name, age, gender, occupation, description, id_photo = row
    return {
        "Name": name,
        "Age": age if age is not None else "--",
        "Gender": gender or "--",
        "Occupation": occupation or "--",
        # The DB has no disciplinary column, so the description field is shown here
        "Disciplinary Record": description or "--",
        "Image": id_photo,
    }


def get_today_arrival(person_id):
    """Return today's first arrival time (display format) or None if not yet logged."""
    today = datetime.now().strftime("%Y-%m-%d")
    conn = _connect()
    row = conn.execute(
        """SELECT MIN(timestamp) FROM attendance
           WHERE person_id = ? AND recognition_status = 'Recognized'
           AND timestamp LIKE ?""",
        (person_id, today + "%"),
    ).fetchone()
    conn.close()

    if row and row[0]:
        return datetime.strptime(row[0], DB_TIME_FORMAT).strftime(DISPLAY_TIME_FORMAT)
    return None


# None  = one arrival record per person per day.
# Number = minutes, e.g. 30 = the same person can be logged again 30 minutes
#          after their last record.
ARRIVAL_COOLDOWN_MINUTES = None


def should_log(person_id):
    """Decide whether a newly confirmed person should get a new security log record."""
    if ARRIVAL_COOLDOWN_MINUTES is None:
        return get_today_arrival(person_id) is None

    conn = _connect()
    row = conn.execute(
        """SELECT MAX(timestamp) FROM attendance
           WHERE person_id = ? AND recognition_status = 'Recognized'""",
        (person_id,),
    ).fetchone()
    conn.close()

    if not row or not row[0]:
        return True
    last = datetime.strptime(row[0], DB_TIME_FORMAT)
    return (datetime.now() - last).total_seconds() >= ARRIVAL_COOLDOWN_MINUTES * 60


def _append_to_excel(row):
    os.makedirs(os.path.dirname(EXCEL_PATH), exist_ok=True)

    if os.path.isfile(EXCEL_PATH):
        wb = load_workbook(EXCEL_PATH)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "Security Log"
        ws.append(EXCEL_HEADERS)
        for col, width in zip("ABCDEF", (14, 11, 28, 22, 48, 12)):
            ws.column_dimensions[col].width = width

    ws.append(row)
    wb.save(EXCEL_PATH)


def _image_path(label, now):
    """captured_images/<date>/<label>_<h-mm am/pm>.jpg   e.g. person_1_12-30am.jpg
    (Windows does not allow ':' in file names, so '-' is used in the time.)"""
    folder = os.path.join(CAPTURE_FOLDER, now.strftime("%Y-%m-%d"))
    os.makedirs(folder, exist_ok=True)

    hour = now.hour % 12 or 12
    suffix = "am" if now.hour < 12 else "pm"
    base = f"{label}_{hour}-{now.minute:02d}{suffix}"

    path = os.path.join(folder, base + ".jpg")
    counter = 2
    while os.path.exists(path):           # same label, same minute
        path = os.path.join(folder, f"{base}_{counter}.jpg")
        counter += 1
    return path


def _save_record(label, person_id, status, excel_id, excel_name, frame_bgr, confidence):
    """Save the image, the database row and the Excel row. Returns the display time."""
    now = datetime.now()

    image_path = _image_path(label, now)
    cv2.imwrite(image_path, frame_bgr)

    conn = _connect()
    conn.execute(
        """INSERT INTO attendance
           (person_id, recognition_status, timestamp, captured_image, confidence, label)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (person_id, status, now.strftime(DB_TIME_FORMAT), image_path, confidence, label),
    )
    conn.commit()
    conn.close()

    try:
        _append_to_excel([
            now.strftime("%Y-%m-%d"),
            excel_id,
            excel_name,
            now.strftime("%H:%M:%S"),
            image_path,
            round(confidence, 2) if confidence is not None else None,
        ])
    except PermissionError:
        print(f"[!] Could not write {EXCEL_PATH} - close it in Excel. The record is saved in the database.")

    return now.strftime(DISPLAY_TIME_FORMAT)


def log_arrival(person_id, name, frame_bgr, confidence):
    """Registered person: record the arrival. Returns the display time."""
    return _save_record(f"person_{person_id}", person_id, "Recognized",
                        person_id, name, frame_bgr, confidence)


# ---------------------------- unknown people ----------------------------

def find_or_create_unknown(feature):
    """Return the unknown_id of this face, creating a new unknown_N if it is a new stranger."""
    feature = np.asarray(feature, dtype=np.float32).flatten()
    feature = feature / (np.linalg.norm(feature) + 1e-9)

    conn = _connect()
    rows = conn.execute("SELECT unknown_id, embedding, samples FROM unknown_people").fetchall()

    best_id, best_score, best_vec, best_samples = None, -1.0, None, 0
    for unknown_id, blob, samples in rows:
        vec = np.frombuffer(blob, dtype=np.float32)
        score = float(vec @ feature)
        if score > best_score:
            best_id, best_score, best_vec, best_samples = unknown_id, score, vec, samples

    if best_id is not None and best_score >= UNKNOWN_MATCH_THRESHOLD:
        merged = best_vec * best_samples + feature            # running average
        merged = (merged / (np.linalg.norm(merged) + 1e-9)).astype(np.float32)
        conn.execute(
            "UPDATE unknown_people SET embedding = ?, samples = ? WHERE unknown_id = ?",
            (merged.tobytes(), best_samples + 1, best_id),
        )
        unknown_id = best_id
    else:
        cursor = conn.execute(
            "INSERT INTO unknown_people (first_seen, embedding, samples) VALUES (?, ?, 1)",
            (datetime.now().strftime(DB_TIME_FORMAT), feature.tobytes()),
        )
        unknown_id = cursor.lastrowid

    conn.commit()
    conn.close()
    return unknown_id


def should_log_unknown(label):
    """Same rule as should_log(), applied to an unknown_N label."""
    conn = _connect()

    if ARRIVAL_COOLDOWN_MINUTES is None:
        today = datetime.now().strftime("%Y-%m-%d")
        row = conn.execute(
            "SELECT 1 FROM attendance WHERE label = ? AND timestamp LIKE ? LIMIT 1",
            (label, today + "%"),
        ).fetchone()
        conn.close()
        return row is None

    row = conn.execute(
        "SELECT MAX(timestamp) FROM attendance WHERE label = ?", (label,)
    ).fetchone()
    conn.close()

    if not row or not row[0]:
        return True
    last = datetime.strptime(row[0], DB_TIME_FORMAT)
    return (datetime.now() - last).total_seconds() >= ARRIVAL_COOLDOWN_MINUTES * 60


def log_unknown(unknown_id, frame_bgr, confidence):
    """Unregistered person: record the visit under unknown_<id>. Returns the display time.
    `confidence` is the closest score this face had to any registered person (for review)."""
    label = f"unknown_{unknown_id}"
    return _save_record(label, None, "Unknown", label, "Unknown", frame_bgr, confidence)
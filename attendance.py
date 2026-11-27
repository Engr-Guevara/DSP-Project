import os
import sqlite3
from datetime import datetime

import cv2
from openpyxl import Workbook, load_workbook

DB_PATH = "database/attendance_system.db"
CAPTURE_FOLDER = "captured_images"
EXCEL_PATH = "exports/attendance_log.xlsx"

DB_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
DISPLAY_TIME_FORMAT = "%b %d, %Y %H:%M:%S"
EXCEL_HEADERS = ["Date", "Person ID", "Name", "Time of Arrival", "Captured Image", "Confidence"]


def _connect():
    return sqlite3.connect(DB_PATH)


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


def _append_to_excel(row):
    os.makedirs(os.path.dirname(EXCEL_PATH), exist_ok=True)

    if os.path.isfile(EXCEL_PATH):
        wb = load_workbook(EXCEL_PATH)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "Attendance"
        ws.append(EXCEL_HEADERS)
        for col, width in zip("ABCDEF", (14, 11, 28, 22, 48, 12)):
            ws.column_dimensions[col].width = width

    ws.append(row)
    wb.save(EXCEL_PATH)


def log_arrival(person_id, name, frame_bgr, confidence):
    """Save the captured image, write the DB row and the Excel row. Returns display time."""
    now = datetime.now()
    os.makedirs(CAPTURE_FOLDER, exist_ok=True)

    image_path = os.path.join(
        CAPTURE_FOLDER, f"person_{person_id}_{now.strftime('%Y%m%d_%H%M%S')}.jpg"
    )
    cv2.imwrite(image_path, frame_bgr)

    conn = _connect()
    conn.execute(
        """INSERT INTO attendance
           (person_id, recognition_status, timestamp, captured_image, confidence)
           VALUES (?, 'Recognized', ?, ?, ?)""",
        (person_id, now.strftime(DB_TIME_FORMAT), image_path, confidence),
    )
    conn.commit()
    conn.close()

    try:
        _append_to_excel([
            now.strftime("%Y-%m-%d"),
            person_id,
            name,
            now.strftime("%H:%M:%S"),
            image_path,
            round(confidence, 2) if confidence is not None else None,
        ])
    except PermissionError:
        print(f"[!] Could not write {EXCEL_PATH} - close it in Excel. The record is saved in the database.")

    return now.strftime(DISPLAY_TIME_FORMAT)
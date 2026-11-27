import sqlite3
import os

DB_PATH = "database/attendance_system.db"

def create_database():

    os.makedirs("database", exist_ok=True)
    os.makedirs("registered_faces", exist_ok=True)
    os.makedirs("captured_images", exist_ok=True)
    os.makedirs("exports", exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS persons (
            person_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            time_of_arrival TEXT,
            occupation TEXT,
            disciplinary_record TEXT,
            id_photo TEXT,
            registered_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER,
            recognition_status TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            captured_image TEXT,
            confidence REAL,

            FOREIGN KEY (person_id)
            REFERENCES persons(person_id)
        )
    """)

    conn.commit()
    conn.close()

    print("Database successfully created!")

if __name__ == "__main__":
    create_database()


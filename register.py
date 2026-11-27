import sqlite3
import os
import shutil

DB_PATH = "database/attendance_system.db"
PHOTO_FOLDER = "registered_faces"

def register_person():

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    print("\n===== PERSON REGISTRATION =====")

    name = input("Enter full name: ")
    age = input("Enter age: ")
    gender = input("Enter gender: ")
    occupation = input("Enter occupation: ")
    disciplinary_record = input("Enter description: ")

    cursor.execute("""
        INSERT INTO persons
        (name, age, gender, occupation, disciplinary_record)
        VALUES (?, ?, ?, ?, ?)
    """, (name, age or None, gender, occupation, disciplinary_record))

    person_id = cursor.lastrowid

    photo_path = input("Enter the path of the ID picture: ").strip().strip('"')

    if os.path.isfile(photo_path):
        os.makedirs(PHOTO_FOLDER, exist_ok=True)

        extension = os.path.splitext(photo_path)[1]
        new_photo_path = os.path.join(
            PHOTO_FOLDER,
            f"person_{person_id}{extension}"
        )

        shutil.copy2(photo_path, new_photo_path)

        cursor.execute("""
            UPDATE persons
            SET id_photo = ?
            WHERE person_id = ?
        """, (new_photo_path, person_id))

        print("ID picture successfully added!")

    else:
        print("Picture not found. You can add it later.")

    conn.commit()
    conn.close()

    print("\nPerson successfully registered!")
    print("Person ID:", person_id)


if __name__ == "__main__":
    register_person()
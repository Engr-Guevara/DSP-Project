import os
import time
import cv2
import tkinter as tk
from tkinter import font
from PIL import Image, ImageTk, ImageDraw
from datetime import datetime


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

root.bind("<Escape>", lambda event: root.destroy())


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


def unknown_person():

    """Person detected, but not recognized."""

    values["Name"].config(text="UNKNOWN")
    values["Age"].config(text="--")
    values["Gender"].config(text="--")

    values["Time of Arrival"].config(
        text=datetime.now().strftime("%b %d, %Y %H:%M:%S")
    )

    values["Occupation"].config(text="--")
    record_value.config(text="--")

    display_silhouette()


def update_profile(person):

    for field in fields:

        value = person.get(field, "--")

        values[field].config(text=str(value))

    record_value.config(text=person.get("Disciplinary Record", "--"))

    display_profile_image(person["Image"])

clear_profile()


# ==============================
# OPENCV CAMERA
# ==============================

cap = cv2.VideoCapture(0)


def update_camera():

    ret, frame = cap.read()

    if ret:

        # Mirror the camera feed
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Get camera display dimensions
        width = camera_label.winfo_width()
        height = camera_label.winfo_height()

        if width > 10 and height > 10:

            frame = cv2.resize(
                frame,
                (width, height)
            )

            image = Image.fromarray(frame)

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

    if cap.isOpened():
        cap.release()

    root.destroy()



root.protocol("WM_DELETE_WINDOW", close_application)
root.after(300, display_silhouette)
root.mainloop()
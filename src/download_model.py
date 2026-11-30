"""
Downloads the two face models used by the system into ./models  (run once).

    python download_models.py

If the download fails, open these links in your browser, save the files into a
folder named "models" next to main.py, and keep the exact file names:
"""
import os
import urllib.request

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
FILES = {
    "face_detection_yunet_2023mar.onnx":
        f"{BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

os.makedirs("models", exist_ok=True)

for name, url in FILES.items():
    path = os.path.join("models", name)

    if os.path.isfile(path) and os.path.getsize(path) > 100_000:
        print(f"Already have {name}")
        continue

    print(f"Downloading {name} ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as error:
        print(f"  FAILED: {error}\n  Download manually: {url}")
        continue

    # A tiny file means we got a text pointer instead of the real model
    if os.path.getsize(path) < 100_000:
        print(f"  Downloaded file looks wrong. Download manually: {url}")
    else:
        print("  done")
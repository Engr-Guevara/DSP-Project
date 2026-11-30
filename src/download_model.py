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

    if os.path.getsize(path) < 100_000:
        print(f"  Downloaded file looks wrong. Download manually: {url}")
    else:
        print("  done")
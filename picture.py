import cv2
import os

save_folder = "Sean&kawin"

os.makedirs(save_folder, exist_ok=True)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

count = 1

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to access camera")
        break

    cv2.imshow("Image Capture - Press SPACE to Capture", frame)

    key = cv2.waitKey(1)

    if key == 32:

        resized = cv2.resize(frame, (1080, 1080))

        filename = f"image_{count}.jpg"
        filepath = os.path.join(save_folder, filename)

        cv2.imwrite(filepath, resized)

        print(f"Image saved: {filepath}")

        count += 1

    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()
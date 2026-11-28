"""
Shows what the recognizer sees, with live similarity scores.
Run:  python debug_camera.py      (press Q to quit)
HIGHER score = better match. Note the scores you get when it is YOU
(and when it's someone else) to choose a good COSINE_THRESHOLD.
"""
import cv2
from recognition import FaceRecognizer, COSINE_THRESHOLD, MIN_MARGIN

recognizer = FaceRecognizer()
print("Trained data loaded:", recognizer.loaded)
print("Threshold:", COSINE_THRESHOLD)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not available")
        break

    results = recognizer.identify_detailed(frame)

    for (x, y, w, h), best_id, score, runner_up in results:
        if score is None:
            text, color = "face cut off by edge / no trained data", (0, 200, 255)
        else:
            margin = score - runner_up
            ok = score >= COSINE_THRESHOLD and margin >= MIN_MARGIN
            text = f"ID {best_id}  score {score:.2f}  margin {margin:.2f}  {'MATCH' if ok else 'no match'}"
            color = (0, 220, 0) if ok else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, text, (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if not results:
        cv2.putText(frame, "NO FACE DETECTED", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("debug", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
import cv2
from recognition import (
    FaceRecognizer, COSINE_THRESHOLD, MIN_MARGIN, SIDE_VIEW_MODE,
    face_pose, ignore_reason,
)

recognizer = FaceRecognizer()
engine = recognizer.engine
print("Trained data loaded:", recognizer.loaded)
print("Side-view mode:", SIDE_VIEW_MODE)
print("Threshold:", COSINE_THRESHOLD, " Margin:", MIN_MARGIN)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not available")
        break

    faces = engine.detect(frame)

    for face in faces:
        x, y, w, h = engine.box_of(face)
        reason = ignore_reason(face, frame.shape)
        roll, yaw = face_pose(face)

        if reason is not None:
            text, color = f"ignored: {reason}", (0, 200, 255)
        elif not recognizer.loaded:
            text, color = "usable face (no trained data - run train.py)", (0, 200, 255)
        else:
            best_id, score, runner_up = recognizer._match(engine.embed(frame, face))
            margin = score - runner_up
            ok = score >= COSINE_THRESHOLD and margin >= MIN_MARGIN
            text = f"ID {best_id}  score {score:.2f}  margin {margin:.2f}  {'MATCH' if ok else 'no match'}"
            color = (0, 220, 0) if ok else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, text, (x, max(y - 28, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"yaw {yaw:.2f}  roll {roll:.0f}  detector {face[14]:.2f}",
                    (x, max(y - 8, 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if not faces:
        cv2.putText(frame, "NO FACE DETECTED", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("debug", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
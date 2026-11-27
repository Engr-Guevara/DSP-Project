import os
import cv2

MODEL_PATH = "trained_model/trainer.yml"
FACE_SIZE = (200, 200)

# LBPH "confidence" is a distance: LOWER = better match.
# If people get recognized as the wrong person, lower this (e.g. 60).
# If registered people show as UNKNOWN, raise it (e.g. 80).
CONFIDENCE_THRESHOLD = 70

_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_detector = cv2.CascadeClassifier(_CASCADE_PATH)


def detect_faces(gray, min_size=(80, 80)):
    """Return face boxes (x, y, w, h), largest first."""
    faces = _detector.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=min_size
    )
    faces = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)
    return [tuple(int(v) for v in b) for b in faces]


def preprocess_face(gray, box=None):
    """Crop (if a box is given), resize and equalize. Used for BOTH training and recognition."""
    if box is not None:
        x, y, w, h = box
        gray = gray[y:y + h, x:x + w]
    gray = cv2.resize(gray, FACE_SIZE)
    return cv2.equalizeHist(gray)


def create_lbph():
    if not hasattr(cv2, "face"):
        raise ImportError(
            "cv2.face not found. Run:\n"
            "  pip uninstall opencv-python\n"
            "  pip install opencv-contrib-python"
        )
    return cv2.face.LBPHFaceRecognizer_create()


class FaceRecognizer:
    def __init__(self):
        self.model = None
        self.loaded = False
        if os.path.isfile(MODEL_PATH):
            self.model = create_lbph()
            self.model.read(MODEL_PATH)
            self.loaded = True
        else:
            print(f"[!] No trained model at {MODEL_PATH}. Run train.py first.")

    def identify(self, gray):
        """
        Returns a list of (box, person_id_or_None, confidence), largest face first.
        person_id is None when the face is not recognized.
        """
        results = []
        for box in detect_faces(gray):
            if not self.loaded:
                results.append((box, None, None))
                continue
            face = preprocess_face(gray, box)
            label, confidence = self.model.predict(face)
            person_id = label if confidence <= CONFIDENCE_THRESHOLD else None
            results.append((box, person_id, float(confidence)))
        return results
import os
import cv2
import numpy as np

MODEL_DIR = "models"
YUNET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")
EMBEDDINGS_PATH = "trained_model/embeddings.npz"

# Cosine similarity: HIGHER = better match (max 1.0).
# OpenCV's recommended value is 0.363. 0.40 is a bit stricter.
# Registered people show as UNKNOWN -> lower it (e.g. 0.33)
# Strangers get matched             -> raise it (e.g. 0.45)
COSINE_THRESHOLD = 0.40

TOP_K = 5              # a person's score = average of their best K matches
MIN_MARGIN = 0.05      # best person must beat the runner-up by this much (stops ID flipping)
DETECT_SCORE = 0.7     # minimum face-detector confidence
EDGE_MARGIN = 5        # faces closer than this (pixels) to the frame edge count as cut off


class FaceEngine:
    """Wraps the YuNet detector and the SFace feature extractor."""

    def __init__(self):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise ImportError(
                "Your OpenCV is too old. Run: python -m pip install --upgrade opencv-contrib-python"
            )
        for path in (YUNET_PATH, SFACE_PATH):
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"Missing model file: {path}\nRun:  python download_models.py"
                )

        self.detector = cv2.FaceDetectorYN.create(
            YUNET_PATH, "", (320, 320), DETECT_SCORE, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")

    def detect(self, frame_bgr, ):
        """Return detected faces (largest first). Each is a row from YuNet."""
        h, w = frame_bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame_bgr)
        if faces is None:
            return []
        return sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

    def embed(self, frame_bgr, face):
        """Align the face and return a normalized 128-d feature vector."""
        aligned = self.recognizer.alignCrop(frame_bgr, face)
        feature = self.recognizer.feature(aligned).flatten().astype(np.float32)
        return feature / (np.linalg.norm(feature) + 1e-9)

    @staticmethod
    def box_of(face):
        x, y, w, h = (int(v) for v in face[:4])
        return (max(x, 0), max(y, 0), w, h)


class FaceRecognizer:
    def __init__(self):
        self.engine = FaceEngine()
        self.loaded = False
        self.embeddings = None
        self.labels = None
        self.index = {}

        if os.path.isfile(EMBEDDINGS_PATH):
            data = np.load(EMBEDDINGS_PATH)
            self.embeddings = data["embeddings"]
            self.labels = data["labels"]
            self.index = {
                int(pid): np.where(self.labels == pid)[0]
                for pid in np.unique(self.labels)
            }
            self.loaded = True
        else:
            print(f"[!] No trained data at {EMBEDDINGS_PATH}. Run train.py first.")

    def _match(self, feature):
        """Return (best_id, best_score, runner_up_score) over all registered people."""
        sims = self.embeddings @ feature
        scores = []
        for pid, rows in self.index.items():
            top = np.sort(sims[rows])[::-1][:TOP_K]
            scores.append((float(top.mean()), pid))
        scores.sort(reverse=True)
        best_score, best_id = scores[0]
        runner_up = scores[1][0] if len(scores) > 1 else 0.0
        return best_id, best_score, runner_up

    def identify_detailed(self, frame_bgr):
        """(box, best_id, score, runner_up) for every face, ignoring thresholds. For debugging."""
        results = []
        frame_h, frame_w = frame_bgr.shape[:2]
        for face in self.engine.detect(frame_bgr):
            box = self.engine.box_of(face)
            x, y, w, h = box
            fully_visible = (
                x > EDGE_MARGIN and y > EDGE_MARGIN
                and x + w < frame_w - EDGE_MARGIN and y + h < frame_h - EDGE_MARGIN
            )
            # Cut-off faces (or no trained data) give score None = "no evidence"
            if not self.loaded or not fully_visible:
                results.append((box, None, None, None))
                continue
            best_id, score, runner_up = self._match(self.engine.embed(frame_bgr, face))
            results.append((box, best_id, score, runner_up))
        return results

    def identify(self, frame_bgr):
        """
        Returns [(box, person_id_or_None, score)], largest face first.
        person_id is None unless the match is strong AND clearly better than the runner-up.
        """
        results = []
        for box, best_id, score, runner_up in self.identify_detailed(frame_bgr):
            accepted = (
                best_id is not None
                and score >= COSINE_THRESHOLD
                and score - runner_up >= MIN_MARGIN
            )
            results.append((box, best_id if accepted else None, score))
        return results
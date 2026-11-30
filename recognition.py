import math
import os
import cv2
import numpy as np

MODEL_DIR = "models"
YUNET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")
EMBEDDINGS_PATH = "trained_model/embeddings.npz"

COSINE_THRESHOLD = 0.40

TOP_K = 5            
MIN_MARGIN = 0.05     
DETECT_SCORE = 0.7    
EDGE_MARGIN = 5        

SIDE_VIEW_MODE = True


MIN_LIVE_SCORE = 0.7 if SIDE_VIEW_MODE else 0.8     
MIN_LIVE_FACE_PX = 50                               
MAX_ROLL_DEG = 35 if SIDE_VIEW_MODE else 25         
LIVE_MAX_YAW = None if SIDE_VIEW_MODE else 0.45     

TRAIN_MIN_SCORE = 0.7 if SIDE_VIEW_MODE else 0.85
TRAIN_MAX_YAW = None if SIDE_VIEW_MODE else 0.35

def face_pose(face):
    
    re_x, re_y, le_x, le_y, n_x, n_y, rm_x, rm_y, lm_x, lm_y = (float(v) for v in face[4:14])

    eye_mid = ((re_x + le_x) / 2, (re_y + le_y) / 2)
    mouth_mid = ((rm_x + lm_x) / 2, (rm_y + lm_y) / 2)

    roll = math.degrees(math.atan2(mouth_mid[0] - eye_mid[0], mouth_mid[1] - eye_mid[1]))

    eye_x, eye_y = le_x - re_x, le_y - re_y
    eye_dist = math.hypot(eye_x, eye_y)
    if eye_dist < 1:
        return roll, 99.0

    yaw = abs((n_x - eye_mid[0]) * eye_x + (n_y - eye_mid[1]) * eye_y) / (eye_dist ** 2)
    return roll, yaw


def ignore_reason(face, frame_shape):
    
    frame_h, frame_w = frame_shape[:2]
    x, y, w, h = (float(v) for v in face[:4])

    if not (x > EDGE_MARGIN and y > EDGE_MARGIN
            and x + w < frame_w - EDGE_MARGIN and y + h < frame_h - EDGE_MARGIN):
        return "cut off by frame edge"
    if face[14] < MIN_LIVE_SCORE:
        return f"detector unsure ({face[14]:.2f})"
    if max(w, h) < MIN_LIVE_FACE_PX:
        return "too small / too far"

    roll, yaw = face_pose(face)
    if abs(roll) > MAX_ROLL_DEG:
        return f"tilted / upside down (roll {roll:.0f})"
    if LIVE_MAX_YAW is not None and yaw > LIVE_MAX_YAW:
        return f"turned too far (yaw {yaw:.2f})"
    return None


def usable_for_recognition(face, frame_shape):

    return ignore_reason(face, frame_shape) is None

class FaceEngine:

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

        h, w = frame_bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame_bgr)
        if faces is None:
            return []
        return sorted(faces, key=lambda f: f[2] * f[3], reverse=True)

    def embed(self, frame_bgr, face):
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
        results = []
        frame_h, frame_w = frame_bgr.shape[:2]
        for face in self.engine.detect(frame_bgr):
            box = self.engine.box_of(face)

            if not self.loaded or not usable_for_recognition(face, frame_bgr.shape):
                results.append((box, None, None, None, None))
                continue
            feature = self.engine.embed(frame_bgr, face)
            best_id, score, runner_up = self._match(feature)
            results.append((box, best_id, score, runner_up, feature))
        return results

    def identify(self, frame_bgr):
        
        results = []
        for box, best_id, score, runner_up, feature in self.identify_detailed(frame_bgr):
            accepted = (
                best_id is not None
                and score >= COSINE_THRESHOLD
                and score - runner_up >= MIN_MARGIN
            )
            results.append((box, best_id if accepted else None, score, feature))
        return results
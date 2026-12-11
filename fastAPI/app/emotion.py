import threading
import time
from pathlib import Path

import cv2
import numpy as np

FER_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models"
    / "facial_expression_recognition_mobilefacenet_2022july.onnx"
)

EXPRESSIONS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]

# Where the 5 YuNet landmarks (right eye, left eye, nose, mouth corners) should
# land in the 112x112 aligned face the model was trained on (from opencv_zoo).
_REFERENCE_POINTS = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float64,
)


def _similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares rotation + uniform scale + translation mapping src to dst,
    as a 2x3 matrix for cv2.warpAffine."""
    n = len(src)
    a = np.zeros((2 * n, 4))
    a[:n] = np.column_stack([src[:, 0], -src[:, 1], np.ones(n), np.zeros(n)])
    a[n:] = np.column_stack([src[:, 1], src[:, 0], np.zeros(n), np.ones(n)])
    b = np.concatenate([dst[:, 0], dst[:, 1]])
    sc, ss, tx, ty = np.linalg.lstsq(a, b, rcond=None)[0]
    return np.array([[sc, -ss, tx], [ss, sc, ty]])


class ExpressionRecognizer:
    """OpenCV Zoo facial expression model (MobileFaceNet, 7 classes)."""

    def __init__(self, model_path: Path = FER_MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"Expression model not found: {model_path}")
        self.net = cv2.dnn.readNet(str(model_path))

    def predict(self, frame, landmarks: np.ndarray) -> dict[str, float]:
        """Probabilities for each expression of the face with these landmarks."""
        m = _similarity_transform(landmarks.astype(np.float64), _REFERENCE_POINTS)
        face = cv2.warpAffine(frame, m, (112, 112))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        face = (face - 0.5) / 0.5
        self.net.setInput(cv2.dnn.blobFromImage(face))
        logits = self.net.forward().reshape(-1).astype(np.float64)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        return {name: float(p) for name, p in zip(EXPRESSIONS, probs)}


class ExpressionWatcher:
    """Flags when the smoothed probability of one expression (e.g. "angry" or
    "happy") stays at or above `threshold` for `hold_seconds`. The flag clears
    once the smoothed probability falls below `threshold * 0.7` (hysteresis stops
    flicker) or the face leaves the frame.

    Takes the expression probabilities from ExpressionRecognizer, so several
    watchers can share one model run per frame.
    """

    def __init__(self, target: str, hold_seconds: float = 1.0, threshold: float = 0.5,
                 smoothing: float = 0.3):
        if target not in EXPRESSIONS:
            raise ValueError(f"Unknown expression: {target}")
        self.target = target
        self.hold_seconds = hold_seconds
        self.threshold = threshold
        self.smoothing = smoothing  # weight of the newest frame in the moving average
        self.active = False
        self.score = 0.0  # smoothed probability of `target`
        self._above_since = None

    def update(self, probs: dict[str, float] | None, now: float | None = None) -> dict:
        """`probs` is None when no face is visible. `changed` is None, "start" or "end"."""
        now = time.time() if now is None else now
        changed = None

        if probs is None:
            self.score = 0.0
            self._above_since = None
            if self.active:
                self.active = False
                changed = "end"
        else:
            a = self.smoothing
            self.score = a * probs[self.target] + (1 - a) * self.score
            if self.score >= self.threshold:
                if self._above_since is None:
                    self._above_since = now
                if not self.active and now - self._above_since >= self.hold_seconds:
                    self.active = True
                    changed = "start"
            else:
                self._above_since = None
                if self.active and self.score < self.threshold * 0.7:
                    self.active = False
                    changed = "end"

        return {"changed": changed, "active": self.active, "score": round(self.score, 4)}


def top_expression(probs: dict[str, float] | None) -> dict | None:
    if probs is None:
        return None
    label = max(probs, key=probs.get)
    return {"label": label, "score": round(probs[label], 4)}


_image_models = None
_image_lock = threading.Lock()


def analyze_image(image) -> dict:
    """Find every face in a still image and return its expression probabilities.

    The face detector and model are loaded once and shared; the lock keeps
    concurrent requests from using them at the same time (they are not thread-safe).
    """
    global _image_models
    from app.classifier import FaceDetector  # avoids a circular import at load time

    with _image_lock:
        if _image_models is None:
            _image_models = (FaceDetector(), ExpressionRecognizer())
        face_detector, model = _image_models
        faces = face_detector.detect_faces(image)
        results = []
        for f in faces:
            probs = model.predict(image, f["landmarks"])
            x, y, w, h = f["box"]
            results.append({
                "box": {"x": x, "y": y, "w": w, "h": h},
                "face_score": round(f["score"], 4),
                "expression": top_expression(probs),
                "probabilities": {k: round(v, 4) for k, v in
                                  sorted(probs.items(), key=lambda kv: kv[1], reverse=True)},
            })

    h, w = image.shape[:2]
    return {"width": w, "height": h, "faces": results}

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


class AngerDetector:
    """Flags a person as angry when the smoothed "angry" probability stays at or
    above `threshold` for `angry_seconds`. The flag clears once the smoothed
    probability falls below `threshold * 0.7` (hysteresis stops flicker) or the
    face leaves the frame.

    Takes faces already found by YuNet, so face detection is not repeated.
    """

    def __init__(self, angry_seconds: float = 1.0, threshold: float = 0.5,
                 smoothing: float = 0.3):
        self.angry_seconds = angry_seconds
        self.threshold = threshold
        self.smoothing = smoothing  # weight of the newest frame in the moving average
        self.model = ExpressionRecognizer()
        self.angry = False
        self.expression = None  # {"label": ..., "score": ...} for the latest frame
        self.angry_score = 0.0  # smoothed probability
        self._above_since = None

    def _reset(self) -> None:
        self.expression = None
        self.angry_score = 0.0
        self._above_since = None

    def update(self, frame, faces: list[dict], now: float | None = None) -> dict:
        """Process one frame. `changed` is None, "angry" or "calm"."""
        now = time.time() if now is None else now
        changed = None

        if not faces:
            self._reset()
            if self.angry:
                self.angry = False
                changed = "calm"
        else:
            probs = self.model.predict(frame, faces[0]["landmarks"])
            label = max(probs, key=probs.get)
            self.expression = {"label": label, "score": round(probs[label], 4)}
            a = self.smoothing
            self.angry_score = a * probs["angry"] + (1 - a) * self.angry_score

            if self.angry_score >= self.threshold:
                if self._above_since is None:
                    self._above_since = now
                if not self.angry and now - self._above_since >= self.angry_seconds:
                    self.angry = True
                    changed = "angry"
            else:
                self._above_since = None
                if self.angry and self.angry_score < self.threshold * 0.7:
                    self.angry = False
                    changed = "calm"

        return {
            "changed": changed,
            "angry": self.angry,
            "angry_score": round(self.angry_score, 4),
            "expression": self.expression,
            "face": faces[0]["box"] if faces else None,
        }

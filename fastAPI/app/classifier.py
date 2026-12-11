import threading
from pathlib import Path

import cv2
import torch
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


FACE_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"


class FaceDetector:
    """OpenCV YuNet face detector. Returns one confidence score per detected face."""

    def __init__(self, model_path: Path = FACE_MODEL_PATH, score_threshold: float = 0.8):
        if not model_path.exists():
            raise FileNotFoundError(f"Face model not found: {model_path}")
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold=score_threshold
        )

    def detect_faces(self, frame) -> list[dict]:
        """Faces sorted by score, each with its box and eye centres (pixels)."""
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return []
        # Each row: x, y, w, h, 5 landmark (x, y) pairs (right eye, left eye,
        # nose, mouth corners), then the score at index 14.
        results = [
            {
                "score": float(f[14]),
                "box": tuple(int(v) for v in f[0:4]),
                "eyes": [(int(f[4]), int(f[5])), (int(f[6]), int(f[7]))],
                "landmarks": f[4:14].reshape(5, 2).astype("float32"),
            }
            for f in faces
        ]
        return sorted(results, key=lambda r: r["score"], reverse=True)

    def detect(self, frame) -> list[float]:
        return [f["score"] for f in self.detect_faces(frame)]


class FrameClassifier:
    """ImageNet classifier (MobileNetV3-Large, pretrained) for OpenCV BGR frames,
    plus face detection. If faces are found, a "face" entry (best face score)
    comes first in the results.

    Weights are downloaded by torchvision on first use and cached in ~/.cache/torch.
    """

    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = MobileNet_V3_Large_Weights.DEFAULT
        self.model = mobilenet_v3_large(weights=weights).eval().to(self.device)
        self.preprocess = weights.transforms()
        self.labels = weights.meta["categories"]
        self.faces = FaceDetector()

    @torch.inference_mode()
    def classify(self, frame, top_k: int = 3) -> list[dict]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)  # HWC uint8 -> CHW
        batch = self.preprocess(tensor).unsqueeze(0).to(self.device)
        probs = self.model(batch).softmax(dim=1)[0]
        scores, indices = probs.topk(top_k)
        results = [
            {"label": self.labels[i], "score": round(s, 4)}
            for s, i in zip(scores.tolist(), indices.tolist())
        ]
        face_scores = self.faces.detect(frame)
        if face_scores:
            label = "face" if len(face_scores) == 1 else f"face (x{len(face_scores)})"
            results.insert(0, {"label": label, "score": round(face_scores[0], 4)})
        return results


_classifier = None
_classifier_lock = threading.Lock()


def get_classifier() -> FrameClassifier:
    """Load the model once and share it."""
    global _classifier
    with _classifier_lock:
        if _classifier is None:
            _classifier = FrameClassifier()
        return _classifier

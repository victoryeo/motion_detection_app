import threading

import cv2
import torch
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


class FrameClassifier:
    """ImageNet classifier (MobileNetV3-Large, pretrained) for OpenCV BGR frames.

    Weights are downloaded by torchvision on first use and cached in ~/.cache/torch.
    """

    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = MobileNet_V3_Large_Weights.DEFAULT
        self.model = mobilenet_v3_large(weights=weights).eval().to(self.device)
        self.preprocess = weights.transforms()
        self.labels = weights.meta["categories"]

    @torch.inference_mode()
    def classify(self, frame, top_k: int = 3) -> list[dict]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)  # HWC uint8 -> CHW
        batch = self.preprocess(tensor).unsqueeze(0).to(self.device)
        probs = self.model(batch).softmax(dim=1)[0]
        scores, indices = probs.topk(top_k)
        return [
            {"label": self.labels[i], "score": round(s, 4)}
            for s, i in zip(scores.tolist(), indices.tolist())
        ]


_classifier = None
_classifier_lock = threading.Lock()


def get_classifier() -> FrameClassifier:
    """Load the model once and share it."""
    global _classifier
    with _classifier_lock:
        if _classifier is None:
            _classifier = FrameClassifier()
        return _classifier

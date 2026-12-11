import time
from pathlib import Path

import cv2

from app.classifier import FaceDetector

EYE_CASCADE_PATH = Path(__file__).resolve().parent.parent / "models" / "haarcascade_eye_tree_eyeglasses.xml"


class DrowsinessDetector:
    """Flags a person as dozing when a face is visible but no open eye has been
    seen for `doze_seconds`.

    YuNet finds the face and eye centres; an OpenCV Haar cascade then looks for an
    open eye in a small patch around each eye centre. Haar eye cascades are trained
    on open eyes, so closed eyes are usually not detected.
    """

    def __init__(self, doze_seconds: float = 2.0):
        self.doze_seconds = doze_seconds
        if not hasattr(cv2, "CascadeClassifier"):
            # OpenCV 5 moved Haar cascades out of the main package.
            raise ValueError(
                "Drowsiness detection needs cv2.CascadeClassifier; on OpenCV 5 "
                "install opencv-contrib-python-headless"
            )
        self.faces = FaceDetector()  # own instance: not shared across threads
        self.eye_cascade = cv2.CascadeClassifier(str(EYE_CASCADE_PATH))
        if self.eye_cascade.empty():
            raise FileNotFoundError(f"Eye cascade not found: {EYE_CASCADE_PATH}")
        self.drowsy = False
        self.face_visible = False
        self.eyes_open = None
        self._last_open_at = None

    def _eye_open(self, gray, center, face_w) -> tuple[bool, tuple[int, int, int, int]]:
        half = max(12, int(face_w * 0.18))
        cx, cy = center
        x0, y0 = max(0, cx - half), max(0, cy - half)
        patch = gray[y0:cy + half, x0:cx + half]
        region = (x0, y0, patch.shape[1], patch.shape[0])
        if patch.size == 0:
            return False, region
        patch = cv2.equalizeHist(cv2.resize(patch, (80, 80)))
        found = self.eye_cascade.detectMultiScale(patch, scaleFactor=1.1, minNeighbors=3,
                                                  minSize=(20, 20))
        return len(found) > 0, region

    def update(self, frame, now: float | None = None, faces: list[dict] | None = None) -> dict:
        """Process one frame. Returns the current state plus `changed` (None,
        "drowsy" or "awake") when the dozing state flips on this frame.
        Pass `faces` from FaceDetector.detect_faces to skip detecting them again."""
        now = time.time() if now is None else now
        if faces is None:
            faces = self.faces.detect_faces(frame)
        changed = None
        eye_regions = []

        if not faces:
            # Nobody to watch: reset rather than guess.
            self.face_visible = False
            self.eyes_open = None
            self._last_open_at = None
            if self.drowsy:
                self.drowsy = False
                changed = "awake"
        else:
            face = faces[0]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            opened = False
            for eye in face["eyes"]:
                is_open, region = self._eye_open(gray, eye, face["box"][2])
                eye_regions.append(region)
                opened = opened or is_open
            if not self.face_visible:
                self._last_open_at = now  # start the timer when the face appears
            self.face_visible = True
            self.eyes_open = opened
            if opened:
                self._last_open_at = now
                if self.drowsy:
                    self.drowsy = False
                    changed = "awake"
            elif not self.drowsy and now - self._last_open_at >= self.doze_seconds:
                self.drowsy = True
                changed = "drowsy"

        return {
            "changed": changed,
            "drowsy": self.drowsy,
            "face": faces[0]["box"] if faces else None,
            "eyes_open": self.eyes_open,
            "eyes_closed_s": round(now - self._last_open_at, 2) if self._last_open_at else 0.0,
            "eye_regions": eye_regions,
        }

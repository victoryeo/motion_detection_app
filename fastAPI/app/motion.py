import threading
import time
from collections import deque

import cv2

from app.classifier import FaceDetector, get_classifier
from app.drowsiness import DrowsinessDetector
from app.emotion import ExpressionRecognizer, ExpressionWatcher, top_expression


class MotionDetector:
    """Background-subtraction motion detector, fed one frame at a time.

    A frame has motion if any contour in the cleaned foreground mask
    is at least `min_area` pixels. The first frame only initializes the
    background model and never reports motion.
    """

    def __init__(self, min_area: int = 500):
        self.min_area = min_area
        self._subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._initialized = False

    def process(self, frame) -> list[tuple[int, int, int, int]]:
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        mask = self._subtractor.apply(gray)
        if not self._initialized:
            self._initialized = True
            return []
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.dilate(mask, self._kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= self.min_area]


def _box_dicts(boxes):
    return [{"x": x, "y": y, "w": w, "h": h} for x, y, w, h in boxes]


def detect_motion(path: str, min_area: int = 500, sample_every: int = 1) -> dict:
    """Run motion detection over a video file and report frames with motion."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    detector = MotionDetector(min_area)
    total = 0
    events = []
    index = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if index % sample_every:
                continue
            total += 1
            boxes = detector.process(frame)
            if boxes:
                events.append({
                    "frame": index,
                    "time_s": round(index / fps, 3) if fps else None,
                    "boxes": _box_dicts(boxes),
                })
    finally:
        cap.release()

    return {
        "frames_analyzed": total,
        "motion_frames": len(events),
        "motion_detected": bool(events),
        "events": events,
    }


class LiveMotionMonitor:
    """Reads frames from an attached camera in a background thread and runs
    motion detection on each one. Optionally classifies frames with a PyTorch
    model in a second thread so inference never stalls the camera loop.
    Optionally watches for a dozing person (eyes closed) on every frame and
    publishes "drowsy" / "awake" events for server-sent events, and for an
    angry facial expression, publishing "angry" / "calm" events, and for a smile,
    publishing "smiling" / "not_smiling" events.
    Keeps the latest annotated JPEG and status."""

    def __init__(self):
        self._lock = threading.Lock()
        # Events survive restarts so ids keep increasing for SSE clients.
        self._events = deque(maxlen=100)
        self._event_seq = 0
        self._thread = None
        self._cls_thread = None
        self._stop = threading.Event()
        self._cls_wake = threading.Event()
        self._reset_state()

    def _reset_state(self):
        self.camera = None
        self.min_area = None
        self.classify = None
        self.classify_interval = None
        self.drowsiness = None
        self.doze_seconds = None
        self.drowsy = False
        self.eyes_open = None
        self.eyes_closed_s = 0.0
        self.anger = None
        self.angry_seconds = None
        self.angry = False
        self.angry_score = 0.0
        self.smile = None
        self.smile_seconds = None
        self.smiling = False
        self.smile_score = 0.0
        self.expression = None
        self.error = None
        self.frame_count = 0
        self.motion = False
        self.boxes = []
        self.last_motion_at = None
        self.predictions = []
        self.predicted_at = None
        self._pending_frame = None
        self._jpeg = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, camera: int = 0, min_area: int = 500, classify: str = "motion",
              classify_interval: float = 1.0, drowsiness: bool = True,
              doze_seconds: float = 2.0, anger: bool = True,
              angry_seconds: float = 1.0, smile: bool = True,
              smile_seconds: float = 1.0) -> None:
        """classify: "off", "motion" (only frames with motion) or "always".
        drowsiness: watch for closed eyes lasting `doze_seconds`.
        anger: watch for an angry expression lasting `angry_seconds`.
        smile: watch for a smile (the "happy" expression) lasting `smile_seconds`."""
        if classify not in ("off", "motion", "always"):
            raise ValueError("classify must be 'off', 'motion' or 'always'")
        with self._lock:
            if self.running:
                raise RuntimeError("Live detection is already running")
            classifier = None
            if classify != "off":
                classifier = get_classifier()
            drowsy_detector = DrowsinessDetector(doze_seconds) if drowsiness else None
            anger_watcher = ExpressionWatcher("angry", angry_seconds) if anger else None
            smile_watcher = ExpressionWatcher("happy", smile_seconds) if smile else None
            # Load the model here so a missing file fails the request, not the thread.
            expression_model = ExpressionRecognizer() if anger or smile else None
            cap = cv2.VideoCapture(camera)
            if not cap.isOpened():
                raise ValueError(f"Could not open camera {camera}")
            self._reset_state()
            self.camera = camera
            self.min_area = min_area
            self.classify = classify
            self.classify_interval = classify_interval
            self.drowsiness = drowsiness
            self.doze_seconds = doze_seconds
            self.anger = anger
            self.angry_seconds = angry_seconds
            self.smile = smile
            self.smile_seconds = smile_seconds
            self._stop.clear()
            self._cls_wake.clear()
            self._thread = threading.Thread(
                target=self._run,
                args=(cap, MotionDetector(min_area), drowsy_detector, expression_model,
                      anger_watcher, smile_watcher),
                daemon=True,
            )
            self._thread.start()
            if classifier is not None:
                self._cls_thread = threading.Thread(
                    target=self._run_classifier, args=(classifier, classify_interval),
                    daemon=True,
                )
                self._cls_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._cls_wake.set()
        for t in (self._thread, self._cls_thread):
            if t is not None:
                t.join(timeout=5)
        self._thread = None
        self._cls_thread = None
        if self.drowsy:
            self.drowsy = False
            self._emit("awake", reason="stopped")
        if self.angry:
            self.angry = False
            self._emit("calm", reason="stopped")
        if self.smiling:
            self.smiling = False
            self._emit("not_smiling", reason="stopped")

    def _emit(self, kind: str, **data) -> None:
        with self._lock:
            self._event_seq += 1
            self._events.append({"id": self._event_seq, "type": kind, "time": time.time(), **data})

    def events_after(self, event_id: int) -> list[dict]:
        with self._lock:
            return [e for e in self._events if e["id"] > event_id]

    @property
    def last_event_id(self) -> int:
        with self._lock:
            return self._event_seq

    def _run(self, cap, detector: MotionDetector, drowsy_detector=None,
             expression_model=None, anger_watcher=None, smile_watcher=None) -> None:
        face_detector = FaceDetector() if drowsy_detector or expression_model else None
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = "Failed to read frame from camera"
                    break
                boxes = detector.process(frame)
                if self.classify == "always" or (self.classify == "motion" and boxes):
                    with self._lock:
                        self._pending_frame = frame.copy()
                    self._cls_wake.set()

                # Detect faces once per frame and share them between checks.
                faces = []
                if face_detector is not None and (drowsy_detector or expression_model):
                    try:
                        faces = face_detector.detect_faces(frame)
                    except Exception as e:
                        self.error = f"Face detection failed: {e}"
                        drowsy_detector = expression_model = None

                if expression_model is not None:
                    try:
                        # One model run per frame, shared by the anger and smile checks.
                        probs = (expression_model.predict(frame, faces[0]["landmarks"])
                                 if faces else None)
                        a = anger_watcher.update(probs) if anger_watcher else None
                        s = smile_watcher.update(probs) if smile_watcher else None
                    except Exception as e:  # keep the camera loop alive
                        self.error = f"Expression check failed: {e}"
                        expression_model = None
                    else:
                        self._apply_expressions(frame, faces[0]["box"] if faces else None,
                                                top_expression(probs), a, s)

                if drowsy_detector is not None:
                    try:
                        d = drowsy_detector.update(frame, faces=faces)
                    except Exception as e:  # keep the camera loop alive
                        self.error = f"Drowsiness check failed: {e}"
                        drowsy_detector = None
                    else:
                        self._apply_drowsiness(frame, d)

                for x, y, w, h in boxes:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                if boxes:
                    cv2.putText(frame, "MOTION", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 0, 255), 2)
                    self.last_motion_at = time.time()
                with self._lock:
                    preds = self.predictions
                if preds:
                    top = preds[0]
                    cv2.putText(frame, f"{top['label']} {top['score']:.0%}",
                                (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (0, 255, 0), 2)
                ok, buf = cv2.imencode(".jpg", frame)
                with self._lock:
                    self.frame_count += 1
                    self.motion = bool(boxes)
                    self.boxes = boxes
                    if ok:
                        self._jpeg = buf.tobytes()
        finally:
            cap.release()
            self._cls_wake.set()

    def _apply_drowsiness(self, frame, d: dict) -> None:
        """Record drowsiness state, emit events on change, annotate the frame."""
        with self._lock:
            self.drowsy = d["drowsy"]
            self.eyes_open = d["eyes_open"]
            self.eyes_closed_s = d["eyes_closed_s"]
        if d["changed"] == "drowsy":
            self._emit("drowsy", eyes_closed_s=d["eyes_closed_s"])
        elif d["changed"] == "awake":
            self._emit("awake", reason="eyes_open" if d["face"] else "no_face")

        colour = (0, 0, 255) if d["drowsy"] else (0, 255, 0) if d["eyes_open"] else (0, 200, 255)
        for x, y, w, h in d["eye_regions"]:
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 1)
        if d["drowsy"]:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
            cv2.putText(frame, "DROWSY!", (w // 2 - 90, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.4, (0, 0, 255), 3)

    def _apply_expressions(self, frame, face, expression, a: dict | None,
                           s: dict | None) -> None:
        """Record anger and smile state, emit events on change, annotate the frame."""
        reason = "expression" if face else "no_face"
        with self._lock:
            self.expression = expression
            if a:
                self.angry, self.angry_score = a["active"], a["score"]
            if s:
                self.smiling, self.smile_score = s["active"], s["score"]
        if a and a["changed"] == "start":
            self._emit("angry", angry_score=a["score"])
        elif a and a["changed"] == "end":
            self._emit("calm", reason=reason)
        if s and s["changed"] == "start":
            self._emit("smiling", smile_score=s["score"])
        elif s and s["changed"] == "end":
            self._emit("not_smiling", reason=reason)

        angry = bool(a and a["active"])
        smiling = bool(s and s["active"])
        if face and expression:
            x, y, w, h = face
            colour = (0, 0, 255) if angry else (0, 220, 0) if smiling else (255, 200, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(frame, f"{expression['label']} {expression['score']:.0%}",
                        (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        if angry:
            cv2.putText(frame, "ANGRY!", (frame.shape[1] // 2 - 75, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        elif smiling:
            cv2.putText(frame, "SMILING", (frame.shape[1] // 2 - 85, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 220, 0), 3)

    def _run_classifier(self, classifier, interval: float) -> None:
        while not self._stop.is_set():
            self._cls_wake.wait()
            self._cls_wake.clear()
            with self._lock:
                frame, self._pending_frame = self._pending_frame, None
            if frame is None:
                if not self.running:
                    break
                continue
            started = time.time()
            try:
                preds = classifier.classify(frame)
            except Exception as e:  # keep the camera loop alive on model errors
                self.error = f"Classification failed: {e}"
                continue
            with self._lock:
                self.predictions = preds
                self.predicted_at = time.time()
            # Rate-limit: wait out the rest of the interval (or until stopped).
            self._stop.wait(max(0.0, interval - (time.time() - started)))

    def status(self) -> dict:
        with self._lock:
            return {
                "running": self.running,
                "camera": self.camera,
                "min_area": self.min_area,
                "classify": self.classify,
                "classify_interval": self.classify_interval,
                "drowsiness": self.drowsiness,
                "doze_seconds": self.doze_seconds,
                "drowsy": self.drowsy,
                "eyes_open": self.eyes_open,
                "eyes_closed_s": self.eyes_closed_s,
                "anger": self.anger,
                "angry_seconds": self.angry_seconds,
                "angry": self.angry,
                "angry_score": self.angry_score,
                "smile": self.smile,
                "smile_seconds": self.smile_seconds,
                "smiling": self.smiling,
                "smile_score": self.smile_score,
                "expression": self.expression,
                "frames_processed": self.frame_count,
                "motion": self.motion,
                "boxes": _box_dicts(self.boxes),
                "last_motion_at": self.last_motion_at,
                "predictions": self.predictions,
                "predicted_at": self.predicted_at,
                "error": self.error,
            }

    def latest_jpeg(self):
        with self._lock:
            return self._jpeg

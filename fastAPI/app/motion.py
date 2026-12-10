import threading
import time

import cv2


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
    Keeps the latest annotated JPEG and status."""

    def __init__(self):
        self._lock = threading.Lock()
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
              classify_interval: float = 1.0) -> None:
        """classify: "off", "motion" (only frames with motion) or "always"."""
        if classify not in ("off", "motion", "always"):
            raise ValueError("classify must be 'off', 'motion' or 'always'")
        with self._lock:
            if self.running:
                raise RuntimeError("Live detection is already running")
            classifier = None
            if classify != "off":
                from app.classifier import get_classifier
                classifier = get_classifier()
            cap = cv2.VideoCapture(camera)
            if not cap.isOpened():
                raise ValueError(f"Could not open camera {camera}")
            self._reset_state()
            self.camera = camera
            self.min_area = min_area
            self.classify = classify
            self.classify_interval = classify_interval
            self._stop.clear()
            self._cls_wake.clear()
            self._thread = threading.Thread(
                target=self._run, args=(cap, MotionDetector(min_area)), daemon=True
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

    def _run(self, cap, detector: MotionDetector) -> None:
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

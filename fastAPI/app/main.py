import asyncio
import json
import os
import tempfile
from contextlib import asynccontextmanager
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.emotion import analyze_image
from app.motion import LiveMotionMonitor, detect_motion

monitor = LiveMotionMonitor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    monitor.stop()


app = FastAPI(lifespan=lifespan)


@app.get("/")
def read_root():
    return {"message": "Hello, World"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect-motion")
async def detect_motion_endpoint(
    file: UploadFile = File(...),
    min_area: int = Query(500, ge=1, description="Minimum contour area in pixels"),
    sample_every: int = Query(1, ge=1, description="Analyze every Nth frame"),
):
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        while chunk := await file.read(1024 * 1024):
            tmp.write(chunk)
        path = tmp.name
    try:
        return detect_motion(path, min_area=min_area, sample_every=sample_every)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        os.unlink(path)


MAX_IMAGE_BYTES = 10 * 1024 * 1024


@app.post("/analyze-image")
async def analyze_image_endpoint(file: UploadFile = File(...)):
    """Detect faces in an uploaded image and classify each face's expression."""
    data = await file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not read image")
    # Model work is CPU-bound; run it off the event loop.
    return await asyncio.to_thread(analyze_image, image)


@app.post("/live/start")
def live_start(
    camera: int = Query(0, ge=0, description="Camera index, e.g. 0 for /dev/video0"),
    min_area: int = Query(500, ge=1, description="Minimum contour area in pixels"),
    classify: Literal["off", "motion", "always"] = Query(
        "motion", description="Classify frames with PyTorch: off, only on motion, or always"
    ),
    classify_interval: float = Query(
        1.0, ge=0.0, description="Minimum seconds between classifications"
    ),
    drowsiness: bool = Query(True, description="Warn when the person's eyes stay closed"),
    doze_seconds: float = Query(
        2.0, gt=0.0, description="Seconds of closed eyes before a drowsy event"
    ),
    anger: bool = Query(True, description="Warn when the person looks angry"),
    angry_seconds: float = Query(
        1.0, gt=0.0, description="Seconds of an angry expression before an angry event"
    ),
    smile: bool = Query(True, description="Notify when the person smiles"),
    smile_seconds: float = Query(
        1.0, gt=0.0, description="Seconds of smiling before a smiling event"
    ),
):
    try:
        monitor.start(camera=camera, min_area=min_area, classify=classify,
                      classify_interval=classify_interval, drowsiness=drowsiness,
                      doze_seconds=doze_seconds, anger=anger,
                      angry_seconds=angry_seconds, smile=smile,
                      smile_seconds=smile_seconds)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return monitor.status()


@app.post("/live/stop")
def live_stop():
    monitor.stop()
    return monitor.status()


@app.get("/live/status")
def live_status():
    return monitor.status()


@app.get("/live/stream")
async def live_stream():
    """MJPEG stream of the camera with motion boxes drawn. Open in a browser."""
    if not monitor.running:
        raise HTTPException(status_code=409, detail="Live detection is not running")

    async def frames():
        last = None
        while monitor.running:
            jpeg = monitor.latest_jpeg()
            if jpeg is not None and jpeg is not last:
                last = jpeg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            await asyncio.sleep(0.03)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/live/events")
async def live_events(request: Request, last_event_id: int | None = Header(None)):
    """Server-sent events: "drowsy" when the person dozes off, "awake" when it ends,
    "angry" when the person looks angry, "calm" when that ends,
    "smiling" when the person smiles, "not_smiling" when that ends.

    A "state" event with the current drowsy, angry and smiling flags is sent first. Browsers resend
    Last-Event-ID on reconnect, so missed events are replayed.
    """

    async def stream():
        cursor = last_event_id if last_event_id is not None else monitor.last_event_id
        status = monitor.status()
        yield _sse("state", {
            "running": status["running"],
            "drowsy": status["drowsy"],
            "angry": status["angry"],
            "smiling": status["smiling"],
        })
        idle = 0.0
        while not await request.is_disconnected():
            events = monitor.events_after(cursor)
            for event in events:
                cursor = event["id"]
                yield _sse(event["type"], event, event_id=event["id"])
            if events:
                idle = 0.0
            elif idle >= 15:
                yield ": keep-alive\n\n"  # stops proxies from closing an idle stream
                idle = 0.0
            await asyncio.sleep(0.2)
            idle += 0.2

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(event: str, data: dict, event_id: int | None = None) -> str:
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data)}\n\n"

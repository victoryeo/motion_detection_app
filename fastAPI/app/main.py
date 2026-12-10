import asyncio
import os
import tempfile
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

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
):
    try:
        monitor.start(camera=camera, min_area=min_area, classify=classify,
                      classify_interval=classify_interval)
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

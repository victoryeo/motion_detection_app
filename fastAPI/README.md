# Motion Detection

FastAPI app.

## Run

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app.main:app --reload

## Motion detection

    curl -F file=@video.mp4 "http://127.0.0.1:8000/detect-motion?min_area=500&sample_every=1"

Uploads a video and returns the frames where motion was found, with bounding boxes.
Uses OpenCV MOG2 background subtraction. The first frame is used to initialize the model.

## Live camera motion detection

    curl -X POST "http://127.0.0.1:8000/live/start?camera=0&min_area=500"
    curl http://127.0.0.1:8000/live/status
    # open http://127.0.0.1:8000/live/stream in a browser for the annotated video
    curl -X POST http://127.0.0.1:8000/live/stop

`camera` is the OpenCV device index (0 = /dev/video0).

## Live classification (PyTorch)

Frames from the live camera are classified with a pretrained MobileNetV3-Large
(ImageNet, 1000 classes) from torchvision. The top 3 predictions appear in
`/live/status` and the top label is drawn on `/live/stream`.

    curl -X POST "http://127.0.0.1:8000/live/start?classify=motion&classify_interval=1.0"

- `classify`: `motion` (default, only frames with motion), `always`, or `off`
- `classify_interval`: minimum seconds between classifications

Install PyTorch CPU wheels with:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

Weights (~22 MB) download on first use to `~/.cache/torch/hub/checkpoints/`.

## Face detection

Classification also runs OpenCV's YuNet face detector
(`models/face_detection_yunet_2023mar.onnx`, from opencv_zoo). When a face is found,
a `face` entry (or `face (xN)` for N faces) with the best face score is placed first
in `predictions`. Faces scoring below 0.8 are ignored.

## Anger detection

Live detection also runs OpenCV Zoo's facial expression model
(`models/facial_expression_recognition_mobilefacenet_2022july.onnx`, 7 classes:
angry, disgust, fearful, happy, neutral, sad, surprised) on the main face in every frame.
When the smoothed "angry" probability stays at 0.5 or higher for `angry_seconds`
(default 1), `/live/events` sends an `angry` event; `calm` follows when it drops
below 0.35 or the face leaves the frame. Turn it off with `anger=false` on `/live/start`.

## Smile detection

The same expression model also watches for a smile (its "happy" class). When the
smoothed probability stays at 0.5 or higher for `smile_seconds` (default 1),
`/live/events` sends a `smiling` event; `not_smiling` follows when it drops below
0.35 or the face leaves the frame. Turn it off with `smile=false` on `/live/start`.
The model runs once per frame and feeds both the anger and smile checks.

## Image expression analysis

    curl -F file=@photo.jpg http://127.0.0.1:8000/analyze-image

Returns every face found with its box, the top expression and all 7 probabilities.
Images up to 10 MB. Sample photos are in `../frontend/public/samples/` (see CREDITS.md).

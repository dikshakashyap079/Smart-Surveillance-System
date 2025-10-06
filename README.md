## Smart Surveillance API

FastAPI service using YOLOv8 (Ultralytics) for object detection.

### Setup
```bash
python -m pip install -r requirements.txt
```

### Run
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Endpoints
- `GET /` – service status
- `GET /health` – health check
- `GET /version` – API and model info
- `POST /detect/` – object detection
- `POST /track/` – YOLOv8 tracking (ByteTrack)
- `POST /analyze/` – detect hand-to-pocket events and save clips to `events/`

Query params for `/detect/`:
- `conf` (float, default 0.25): confidence threshold
- `classes` (repeatable): list of class IDs, e.g. `?classes=0&classes=1`

### Example
```bash
curl -X POST "http://127.0.0.1:8000/detect/?conf=0.4&classes=0&classes=1" \
  -F "file=@path/to/image.jpg"
```

Analyze video and save event clips:
```bash
curl -X POST "http://127.0.0.1:8000/analyze/?conf=0.35&pre_clip_seconds=2&post_clip_seconds=2" \
  -F "file=@path/to/video.mp4"
```

### Notes
- Weights: `yolov8n.pt` is loaded by default.
- Returns `class_name` in addition to `class_id`.
 - Pose weights: `yolov8n-pose.pt` downloaded automatically by Ultralytics on first run.


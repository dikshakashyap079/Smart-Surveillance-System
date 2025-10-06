# main.py - Enhanced Smart Surveillance API
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from ultralytics import YOLO
import cv2
import numpy as np
from typing import List, Optional, Deque, Tuple, Dict, Any
import tempfile
import os
import time
from collections import deque, defaultdict
from db import init_db, log_event as db_log_event
import uvicorn
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, JSONResponse
import json
import torch
import math
from config import config
from logger import logger, log_detection, log_performance
from monitor import start_monitoring, get_health_summary

# ---- Initialize System ----
logger.info("🚀 Starting Smart Surveillance API")
config.create_directories()

if not config.validate_config():
    logger.error("❌ Configuration validation failed")
    exit(1)

init_db()
app = FastAPI(
    title="Smart Surveillance API",
    description="AI-powered surveillance system with YOLOv8",
    version=config.API_VERSION
)

# Create directories
os.makedirs(config.EVENTS_DIR, exist_ok=True)
os.makedirs(config.SAVED_SESSIONS_DIR, exist_ok=True)
app.mount(f"/{config.EVENTS_DIR}", StaticFiles(directory=config.EVENTS_DIR), name="events")

# ---- Device / Models ----
device = config.DEVICE if config.DEVICE != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"🔧 Using device: {device}")

# Load models with performance tracking
start_time = time.time()
try:
    model = YOLO(config.MODEL_PATH)
    pose_model = YOLO(config.POSE_MODEL_PATH)
    
    if device == "cuda":
        model.to("cuda")
        pose_model.to("cuda")
    
    load_time = time.time() - start_time
    logger.log_model_loading("YOLOv8", device, load_time)
    logger.info(f"✅ Models loaded successfully in {load_time:.2f}s")
    
except Exception as e:
    logger.error(f"❌ Failed to load models: {e}")
    raise HTTPException(status_code=500, detail="Model loading failed")

# Start system monitoring
start_monitoring()
logger.info("🔍 System monitoring started")

# ---- Configuration from config.py ----
event_config = config.get_event_config()
EVENT_COOLDOWN_SECONDS = event_config["cooldown_seconds"]
MAX_SAVED_CLIPS = event_config["max_clips"]
_last_event_time: Dict[str, float] = defaultdict(lambda: 0.0)

def _can_save_event(key: str) -> bool:
    now = time.time()
    if now - _last_event_time[key] >= EVENT_COOLDOWN_SECONDS:
        _last_event_time[key] = now
        return True
    return False

def _auto_cleanup_events(max_keep: int = MAX_SAVED_CLIPS):
    try:
        files = [os.path.join("events", f) for f in os.listdir("events") if f.lower().endswith(".mp4")]
        files = sorted(files, key=os.path.getmtime, reverse=True)
        if len(files) > max_keep:
            for old in files[max_keep:]:
                os.remove(old)
    except Exception:
        pass

def _point_distance(p1, p2):
    return float(((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) ** 0.5)

def _bbox_center(box):
    x1, y1, x2, y2 = box
    return ((x1+x2)/2, (y1+y2)/2)

@app.get("/")
def home():
    return {
        "message": "Smart Surveillance API running 🚀", 
        "device": device,
        "version": config.API_VERSION,
        "status": "operational"
    }

@app.get("/health")
def health():
    """Enhanced health check with system metrics."""
    health_data = get_health_summary()
    return {
        "status": "ok" if health_data.get("status") == "healthy" else "warning",
        "system_health": health_data,
        "timestamp": time.time()
    }

@app.get("/version")
def version():
    return {
        "api_version": config.API_VERSION, 
        "model": config.MODEL_PATH, 
        "device": device,
        "pose_model": config.POSE_MODEL_PATH
    }

@app.get("/status")
def status():
    """Detailed system status endpoint."""
    return {
        "api": "running",
        "models": "loaded",
        "device": device,
        "health": get_health_summary(),
        "config": {
            "confidence_threshold": config.CONFIDENCE_THRESHOLD,
            "event_cooldown": EVENT_COOLDOWN_SECONDS,
            "max_clips": MAX_SAVED_CLIPS
        }
    }

# ---- /detect ----
@app.post("/detect/")
async def detect_object(file: UploadFile = File(...), conf: float = None):
    """Enhanced object detection with performance tracking."""
    start_time = time.time()
    
    try:
        # Use config default if not provided
        if conf is None:
            conf = config.CONFIDENCE_THRESHOLD
        
        # Validate confidence threshold
        if not 0 <= conf <= 1:
            raise HTTPException(status_code=400, detail="Confidence must be between 0 and 1")

        # Read file
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Empty file")

        # Decode image with error handling
        img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image format")

        # Run detection
        results = model.predict(img, conf=conf, verbose=False)

        # Process results
        detections = []
        for box in results[0].boxes:
            cls_id = int(box.cls)
            conf_val = float(box.conf)
            xyxy = box.xyxy.tolist()[0]
            class_name = getattr(model, "names", None)
            if isinstance(class_name, (list, dict)):
                class_name = class_name[cls_id] if isinstance(class_name, list) else class_name.get(cls_id, str(cls_id))
            else:
                # fallback for older attr
                class_name = getattr(getattr(model, "model", object()), "names", {}).get(cls_id, str(cls_id))
            detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": conf_val,
                "bbox": xyxy,
            })

        # Log performance
        processing_time = time.time() - start_time
        log_detection(detections, processing_time)
        log_performance(
            "detect",
            processing_time,
            detection_count=len(detections),
            confidence_threshold=conf,
        )

        return {
            "detections": detections,
            "processing_time": processing_time,
            "image_size": img.shape[:2],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

# ---- /analyze (Main Smart Event Logic) ----
@app.post("/analyze/")
async def analyze_video(
    file: UploadFile = File(...),
    conf: float = 0.25,
    pre_clip_seconds: float = 2.0,
    post_clip_seconds: float = 2.0,
    imgsz: int = 480
):
    contents = await file.read()
    os.makedirs("events", exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(contents)
        temp_path = tmp.name

    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        return JSONResponse({"error": "Could not open video"}, 400)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(3)), int(cap.get(4))
    pre_count, post_count = int(pre_clip_seconds*fps), int(post_clip_seconds*fps)
    buffer: Deque[np.ndarray] = deque(maxlen=max(1, pre_count))

    frame_index, events = 0, []
    writer, clip_frames_left = None, 0
    motion_history = deque(maxlen=6)

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            buffer.append(frame.copy())
            results = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)

            # --- Detection Aggregation ---
            person_boxes, item_boxes = [], []
            for box in results[0].boxes:
                cls_id = int(box.cls)
                xyxy = box.xyxy.tolist()[0]
                if cls_id == 0:
                    person_boxes.append(xyxy)
                else:
                    item_boxes.append(xyxy)

            # --- Motion magnitude (for fall/fight detection) ---
            if len(buffer) > 2:
                prev = cv2.cvtColor(buffer[-2], cv2.COLOR_BGR2GRAY)
                cur = cv2.cvtColor(buffer[-1], cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(prev, cur)
                mag = np.mean(diff)
                motion_history.append(mag)
            else:
                motion_history.append(0)

            avg_motion = np.mean(motion_history)
            event_flags = []

            # ====== NEW EVENT LOGIC ======
            # 1. Fall Detection
            for p in person_boxes:
                x1, y1, x2, y2 = p
                w, h = x2-x1, y2-y1
                if h < w * 0.7:  # person lying down shape
                    if _can_save_event("fall_down"):
                        event_flags.append("fall_down")

            # 2. Fight Detection
            if avg_motion > 22.0 and len(person_boxes) >= 2:
                if _can_save_event("fighting_action"):
                    event_flags.append("fighting_action")

            # 3. Loitering or crowd density
            if len(person_boxes) >= 4:
                if _can_save_event("crowd_density"):
                    event_flags.append("crowd_density")

            # 4. Object left behind (stationary item without person)
            if len(item_boxes) > 0 and len(person_boxes) == 0:
                if _can_save_event("object_left_behind"):
                    event_flags.append("object_left_behind")

            # 5. Aggressive or suspicious motion
            if avg_motion > 35.0 and len(person_boxes) >= 1:
                if _can_save_event("aggressive_action"):
                    event_flags.append("aggressive_action")

            # ====== Save Clip Once per Trigger ======
            for ev_type in event_flags:
                timestamp = int(time.time())
                clip_path = os.path.join("events", f"{ev_type}_{timestamp}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(clip_path, fourcc, fps, (width, height))
                for f in list(buffer):
                    writer.write(f)
                clip_frames_left = post_count
                events.append({"type": ev_type, "frame": frame_index, "clip": clip_path})
                db_log_event(ev_type, frame_index, clip_path)
                _auto_cleanup_events()

            if clip_frames_left > 0 and writer:
                writer.write(frame)
                clip_frames_left -= 1
                if clip_frames_left == 0:
                    writer.release()
                    writer = None

            frame_index += 1

        if writer:
            writer.release()
        cap.release()
        os.remove(temp_path)
        return {"events": events, "fps": fps, "width": width, "height": height}
    except Exception as e:
        return {"error": str(e)}

# ---- Run ----
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)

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
from fastapi import Response
from threading import Thread
from math import hypot
from pydantic import BaseModel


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
app.mount(f"/{config.EVENTS_DIR}/files", StaticFiles(directory=config.EVENTS_DIR), name="events")

# ---- Device / Models ----
device = config.DEVICE if config.DEVICE != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"🔧 Using device: {device}")

# ---- CCTV Configuration ----
CCTV_CONFIG = {
    "ip": "192.168.1.140",
    "username": "admin",  # Default username
    "password": "admin",  # Default password
    "rtsp_port": 554,
    "http_port": 80,
    "stream_paths": [
        "/stream1",  # Main stream
        "/stream2",  # Sub stream
        "/cam/realmonitor?channel=1&subtype=0",  # Common path
        "/videoMain",  # Alternative path
        "/live",  # Alternative path
    ]
}

def get_cctv_stream_url(ip: str = None, username: str = None, password: str = None, stream_path: str = None):
    """Generate CCTV RTSP stream URL"""
    ip = ip or CCTV_CONFIG["ip"]
    username = username or CCTV_CONFIG["username"]
    password = password or CCTV_CONFIG["password"]
    stream_path = stream_path or CCTV_CONFIG["stream_paths"][0]
    
    return f"rtsp://{username}:{password}@{ip}:{CCTV_CONFIG['rtsp_port']}{stream_path}"

def test_cctv_connection(ip: str = None):
    """Test if CCTV camera is accessible"""
    import requests
    ip = ip or CCTV_CONFIG["ip"]
    
    # Test common HTTP ports
    for port in [80, 8080, 8000]:
        try:
            response = requests.get(f"http://{ip}:{port}/", timeout=5)
            if response.status_code == 200:
                logger.info(f"✅ CCTV camera accessible at http://{ip}:{port}/")
                return True
        except:
            continue
    
    logger.warning(f"⚠️ CCTV camera at {ip} not accessible")
    return False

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
tracker_config = getattr(config, "get_tracker_config", lambda: {"enabled": True, "type": "bytetrack", "config_path": "bytetrack.yaml"})()

def _resolve_tracker_arg(requested: Optional[str]) -> Optional[str]:
    """Return a valid tracker argument for Ultralytics track API.

    Ultralytics expects a YAML path like 'bytetrack.yaml' or 'botsort.yaml'.
    Older code sometimes passed just 'bytetrack', which raises an error:
    "bytetrack acceptable suffix is ('.yaml', '.yml'), not .bytetrack".
    """
    if not requested:
        requested = tracker_config.get("config_path") or "bytetrack.yaml"
    # If the user provides a type name like 'bytetrack', map to default yaml
    if requested.lower() in ("bytetrack", "bot-sort", "botsort"):
        return "botsort.yaml" if "bot" in requested.lower() else "bytetrack.yaml"
    # If already a yaml path, return as-is
    if requested.lower().endswith((".yaml", ".yml")):
        return requested
    # Fallback to config path
    return tracker_config.get("config_path") or "bytetrack.yaml"
ALLOWED_SAVE_EVENTS = set(getattr(config, "SAVE_EVENT_TYPES", [
    "fighting_action","aggressive_action","object_left_behind","fall_down","crowd_density"
]))
_last_event_time: Dict[str, float] = defaultdict(lambda: 0.0)

# In-memory runtime zones (override config.ZONES via API)
runtime_zones: Dict[str, Dict[str, Any]] = dict(getattr(config, "ZONES", {}))
runtime_zones_normalized: bool = bool(getattr(config, "ZONES_NORMALIZED", False))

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

# ---- Simple heuristics for gestures/theft (no heavy pose model use) ----
def _diag_len(box: Tuple[float,float,float,float]) -> float:
    x1,y1,x2,y2 = box
    return float(hypot(x2-x1, y2-y1))

def detect_loitering(avg_motion: float, steady_frames: int) -> bool:
    return avg_motion <= getattr(config, "LOITER_MOTION_MAX", 8.0) and steady_frames >= getattr(config, "LOITER_MIN_FRAMES", 75)

def detect_put_item_in_bag(person_boxes: List[List[float]], item_boxes: List[List[float]]) -> bool:
    # crude proximity: if any item bbox center is very close to any person's lower area center
    if not person_boxes or not item_boxes:
        return False
    for p in person_boxes:
        px, py = _bbox_center(p)
        # approximate bag near lower third
        lower_center = (px, (2*py + p[3]) / 3)
        pdiag = max(1.0, _diag_len(p))
        for it in item_boxes:
            ix, iy = _bbox_center(it)
            if hypot(ix-lower_center[0], iy-lower_center[1]) <= getattr(config, "HAND_TO_BAG_DIST_RATIO", 0.2) * pdiag:
                return True
    return False

def _rect_contains(rect: List[float], point: Tuple[float, float]) -> bool:
    x1, y1, x2, y2 = rect
    x, y = point
    return (x1 <= x <= x2) and (y1 <= y <= y2)

def _maybe_denorm_rect(rect: List[float], width: int, height: int, normalized: bool) -> List[int]:
    if not normalized:
        return [int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])]
    # normalized [0..1]
    return [int(rect[0]*width), int(rect[1]*height), int(rect[2]*width), int(rect[3]*height)]

class ZonesPayload(BaseModel):
    zones_normalized: bool
    zones: Dict[str, Dict[str, Any]]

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
async def detect_object(file: UploadFile = File(...), conf: float = None, infer_pose: bool = True):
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

        # Run detection (objects)
        results = model.predict(img, conf=conf, verbose=False)

        pose_results = None
        if infer_pose:
            try:
                pose_results = pose_model.predict(img, conf=0.25, verbose=False)
            except Exception:
                pose_results = None

        # Process results
        detections = []
        persons_xyxy: List[List[float]] = []
        # Try to include track IDs if available (in case callers pass a frame from a tracked stream)
        ids_tensor = getattr(results[0].boxes, "id", None)
        ids_list: List[Optional[int]] = []
        if ids_tensor is not None:
            try:
                ids_list = [int(x) if x is not None else None for x in ids_tensor]
            except Exception:
                ids_list = []
        for bi, box in enumerate(results[0].boxes):
            cls_id = int(box.cls)
            conf_val = float(box.conf)
            xyxy = box.xyxy.tolist()[0]
            class_name = getattr(model, "names", None)
            if isinstance(class_name, (list, dict)):
                class_name = class_name[cls_id] if isinstance(class_name, list) else class_name.get(cls_id, str(cls_id))
            else:
                class_name = getattr(getattr(model, "model", object()), "names", {}).get(cls_id, str(cls_id))
            det: Dict[str, Any] = {
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": conf_val,
                "bbox": xyxy,
            }
            if ids_list and bi < len(ids_list) and ids_list[bi] is not None:
                det["track_id"] = int(ids_list[bi])
            detections.append(det)
            if cls_id == 0:
                persons_xyxy.append(xyxy)

        # --- Pose-based hand-to-pocket (simple heuristic) ---
        events: List[str] = []
        try:
            if pose_results is not None and len(persons_xyxy) > 0:
                # Ultralytics pose: keypoints per person (x,y,conf). We use wrists (kp 9,10) and hips (kp 11,12)
                kps = getattr(pose_results[0], "keypoints", None)
                if kps is not None and hasattr(kps, "xy"):
                    kparr = kps.xy.cpu().numpy() if hasattr(kps.xy, "cpu") else kps.xy
                    for i in range(min(len(kparr), len(persons_xyxy))):
                        kp = kparr[i]
                        # indices may differ across models; common order COCO: 9=RWrist, 10=LWrist, 11=RHip, 12=LHip
                        try:
                            rx, ry = kp[9]
                            lx, ly = kp[10]
                            rhx, rhy = kp[11]
                            lhx, lhy = kp[12]
                            # pocket proximity: any wrist close to either hip relative to person bbox diagonal
                            px1, py1, px2, py2 = persons_xyxy[i]
                            diag = max(1.0, ((px2-px1)**2 + (py2-py1)**2) ** 0.5)
                            ratio = getattr(config, "HAND_TO_POCKET_DIST_RATIO", 0.2)
                            def near(a,b):
                                from math import hypot
                                return hypot(a[0]-b[0], a[1]-b[1]) <= ratio * diag
                            if any([
                                near((rx,ry),(rhx,rhy)),
                                near((rx,ry),(lhx,lhy)),
                                near((lx,ly),(rhx,rhy)),
                                near((lx,ly),(lhx,lhy)),
                            ]):
                                events.append("hand_to_pocket_with_item")
                                break
                        except Exception:
                            continue
        except Exception:
            pass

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
            "events": events,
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
    imgsz: int = 480,
    track: bool = True,
    tracker_type: Optional[str] = None,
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
    steady_counter = 0
    # Per-ID dwell tracking (seconds approximated by frames / fps)
    per_id_frames: Dict[int, int] = defaultdict(int)

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break
            buffer.append(frame.copy())
            # Prefer tracking to get stable IDs across frames
            tracker_to_use = _resolve_tracker_arg(tracker_type) if track else None
            try:
                if tracker_to_use:
                    results = model.track(frame, conf=conf, imgsz=imgsz, persist=True, verbose=False, tracker=tracker_to_use)
                else:
                    results = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)
            except Exception:
                results = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)

            # --- Detection Aggregation ---
            person_boxes, item_boxes = [], []
            ids_tensor = getattr(results[0].boxes, "id", None)
            ids_list: List[Optional[int]] = []
            if ids_tensor is not None:
                try:
                    ids_list = [int(x) if x is not None else None for x in ids_tensor]
                except Exception:
                    ids_list = []
            for bi, box in enumerate(results[0].boxes):
                cls_id = int(box.cls)
                xyxy = box.xyxy.tolist()[0]
                if cls_id == 0:
                    person_boxes.append(xyxy)
                    # accumulate dwell time by ID if present
                    if ids_list and bi < len(ids_list) and ids_list[bi] is not None:
                        per_id_frames[ids_list[bi]] += 1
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
            steady_counter = steady_counter + 1 if avg_motion <= getattr(config, "LOITER_MOTION_MAX", 8.0) else 0
            event_flags = []

            # ====== STRICT EVENT LOGIC: CLIP SAVING ONLY ON REAL EVENTS ======
            # (NO clip creation for 'normal' activity, only these cases)
            if any((
                avg_motion > 22.0 and len(person_boxes) >= 2,  # likely fight
                len(person_boxes) >= 4,                        # large crowd
                (len(item_boxes) > 0 and len(person_boxes) == 0), # object left alone
                avg_motion > 35.0 and len(person_boxes) >= 1    # aggressive single
            )):
                if avg_motion > 22.0 and len(person_boxes) >= 2 and _can_save_event("fighting_action"):
                    event_flags.append("fighting_action")
                if len(person_boxes) >= 4 and _can_save_event("crowd_density"):
                    event_flags.append("crowd_density")
                if len(item_boxes) > 0 and len(person_boxes) == 0 and _can_save_event("object_left_behind"):
                    event_flags.append("object_left_behind")
                if avg_motion > 35.0 and len(person_boxes) >= 1 and _can_save_event("aggressive_action"):
                    event_flags.append("aggressive_action")

            # Fall detection: only if they're horizontal
            for p in person_boxes:
                x1, y1, x2, y2 = p
                w, h = x2-x1, y2-y1
                if h < w * 0.7:
                    if _can_save_event("fall_down"):
                        event_flags.append("fall_down")

            # ---- Gesture/Theft heuristics ----
            if detect_put_item_in_bag(person_boxes, item_boxes) and _can_save_event("put_item_in_bag"):
                event_flags.append("put_item_in_bag")
            # Loitering rule with per-ID dwell if tracking available
            loiter_min_sec = tracker_config.get("loiter_min_seconds", 5)
            if detect_loitering(avg_motion, steady_counter):
                if per_id_frames:
                    for tid, fcount in per_id_frames.items():
                        dwell_sec = fcount / float(fps or 1.0)
                        if dwell_sec >= loiter_min_sec and _can_save_event(f"loitering_person_{tid}"):
                            event_flags.append("loitering_person")
                            break
                else:
                    if _can_save_event("loitering_person"):
                        event_flags.append("loitering_person")

            # ---- Shelf theft heuristic using zones ----
            try:
                if runtime_zones:
                    # compute current item counts per-shelf by center-in-rect
                    shelf_counts: Dict[str, int] = defaultdict(int)
                    shelf_rects_px: Dict[str, List[int]] = {}
                    for zname, zdef in runtime_zones.items():
                        if zdef.get("type") == "shelf":
                            rect_px = _maybe_denorm_rect(zdef.get("rect", [0,0,0,0]), width, height, runtime_zones_normalized)
                            shelf_rects_px[zname] = rect_px
                    for ibox in item_boxes:
                        cx, cy = _bbox_center(ibox)
                        for sname, rect_px in shelf_rects_px.items():
                            if _rect_contains(rect_px, (cx, cy)):
                                shelf_counts[sname] += 1
                                break
                    # store last counts across frames in function attribute
                    if not hasattr(analyze_video, "_last_shelf_counts"):
                        analyze_video._last_shelf_counts = {}
                    last_counts: Dict[str, int] = analyze_video._last_shelf_counts
                    # detect drop
                    theft_flag = False
                    for sname, curc in shelf_counts.items():
                        prevc = last_counts.get(sname, curc)
                        if prevc - curc >= 1:
                            # correlate with nearby person to shelf center (simple proxy)
                            for pbox in person_boxes:
                                pcx, pcy = _bbox_center(pbox)
                                x1,y1,x2,y2 = shelf_rects_px.get(sname, [0,0,0,0])
                                scx, scy = (x1+x2)/2.0, (y1+y2)/2.0
                                if hypot(pcx - scx, pcy - scy) <= 0.5 * _diag_len([x1,y1,x2,y2]):
                                    if _can_save_event("theft_suspected"):
                                        event_flags.append("theft_suspected")
                                        theft_flag = True
                                        break
                            if theft_flag:
                                break
                    analyze_video._last_shelf_counts = dict(shelf_counts)
            except Exception:
                pass

            # ----- Only for flagged events does the system save clips -----
            for ev_type in event_flags:
                # Strict gate: only save if event is explicitly allowed
                if ev_type not in ALLOWED_SAVE_EVENTS:
                    continue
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

# ---- Zones Management ----
@app.get("/zones")
def get_zones():
    return {
        "zones_normalized": runtime_zones_normalized,
        "zones": runtime_zones,
    }

@app.post("/zones")
def set_zones(payload: ZonesPayload):
    global runtime_zones, runtime_zones_normalized
    try:
        # basic validation: ensure rects exist and are 4-length lists
        for name, z in payload.zones.items():
            if "rect" not in z or not isinstance(z["rect"], (list, tuple)) or len(z["rect"]) != 4:
                raise HTTPException(status_code=400, detail=f"Zone {name} missing valid 'rect' [x1,y1,x2,y2]")
            if "type" not in z:
                z["type"] = "generic"
        runtime_zones = dict(payload.zones)
        runtime_zones_normalized = bool(payload.zones_normalized)
        return {"status": "ok", "count": len(runtime_zones)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==========================================================
# 🆕 Additional API Endpoints for Dashboard Integration
# ==========================================================
from fastapi.middleware.cors import CORSMiddleware
import psutil

# --- Enable CORS so Streamlit dashboard can access API ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can restrict this later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/system_metrics")
def system_metrics():
    """Real-time system metrics for dashboard."""
    try:
        metrics = {
            "cpu_percent": psutil.cpu_percent(interval=0.5),
            "memory_percent": psutil.virtual_memory().percent,
            "disk_percent": psutil.disk_usage("/").percent,
            "timestamp": time.time(),
        }
        return {"status": "ok", "metrics": metrics}
    except Exception as e:
        logger.error(f"Metrics error: {e}")
        return {"status": "error", "detail": str(e)}

@app.get("/events/list")
def list_events():
    """List saved event clips."""
    try:
        clips = []
        for fname in sorted(os.listdir("events"), key=lambda x: os.path.getmtime(os.path.join("events", x)), reverse=True):
            if fname.lower().endswith((".mp4", ".avi", ".mov")):
                fpath = os.path.join("events", fname)
                clips.append({
                    "filename": fname,
                    "size_mb": round(os.path.getsize(fpath)/(1024*1024), 2),
                    "modified": time.ctime(os.path.getmtime(fpath)),
                    "url": f"/events/files/{fname}"
                })
        return {"count": len(clips), "events": clips}
    except Exception as e:
        logger.error(f"List events failed: {e}")
        return {"count": 0, "error": str(e)}

@app.delete("/events/delete/{filename}")
def delete_event(filename: str):
    """Delete a clip."""
    try:
        fpath = os.path.join("events", filename)
        if os.path.exists(fpath):
            os.remove(fpath)
            logger.info(f"Deleted event file: {filename}")
            return {"status": "deleted", "filename": filename}
        else:
            return {"status": "not_found", "filename": filename}
    except Exception as e:
        logger.error(f"Delete event failed: {e}")
        raise HTTPException(status_code=500, detail=f"Delete failed: {str(e)}")

@app.get("/cctv/test")
async def test_cctv():
    """Test CCTV camera connectivity"""
    try:
        is_accessible = test_cctv_connection()
        return {
            "accessible": is_accessible,
            "ip": CCTV_CONFIG["ip"],
            "message": "CCTV camera is accessible" if is_accessible else "CCTV camera not accessible"
        }
    except Exception as e:
        logger.error(f"Error testing CCTV: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/cctv/stream-url")
async def get_cctv_stream_url_endpoint(
    ip: str = Query(None, description="Camera IP address"),
    username: str = Query(None, description="Camera username"),
    password: str = Query(None, description="Camera password"),
    stream_path: str = Query(None, description="Stream path")
):
    """Get CCTV RTSP stream URL"""
    try:
        stream_url = get_cctv_stream_url(ip, username, password, stream_path)
        return {
            "stream_url": stream_url,
            "ip": ip or CCTV_CONFIG["ip"],
            "username": username or CCTV_CONFIG["username"],
            "stream_path": stream_path or CCTV_CONFIG["stream_paths"][0]
        }
    except Exception as e:
        logger.error(f"Error generating stream URL: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/logs/recent")
def get_recent_logs(limit: int = 20):
    """Return recent log lines."""
    try:
        log_file = "logs/system.log"
        if not os.path.exists(log_file):
            return {"logs": []}
        with open(log_file, "r", encoding="utf-8") as f:
            lines = f.readlines()[-limit:]
        return {"logs": [line.strip() for line in lines]}
    except Exception as e:
        return {"error": str(e)}

@app.get("/analytics/summary")
def analytics_summary():
    """Aggregate system performance summary."""
    try:
        cpu = psutil.cpu_percent(interval=0.3)
        mem = psutil.virtual_memory().percent
        events = len([f for f in os.listdir("events") if f.lower().endswith(".mp4")])
        return {
            "summary": {
                "cpu_usage": cpu,
                "memory_usage": mem,
                "total_events": events,
                "timestamp": time.time()
            }
        }
    except Exception as e:
        logger.error(f"Analytics summary error: {e}")
        return {"error": str(e)}
    

# ==========================================================
# 📡 CCTV (RTSP) Live Stream Endpoint
# ==========================================================



@app.get("/cctv/stream")
def stream_cctv(rtsp_url: str, conf: float = 0.25, detect: bool = True, track: bool = True, tracker_type: Optional[str] = None):
    """
    Stream frames from an RTSP CCTV camera as multipart JPEGs.
    Example:
        /cctv/stream?rtsp_url=rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101
    """

    if not rtsp_url.lower().startswith("rtsp://"):
        raise HTTPException(status_code=400, detail="Invalid RTSP URL")

    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Cannot open RTSP stream")

    def gen_frames():
        last_frame = None
        while True:
            success, frame = cap.read()
            if not success:
                break

            if detect:
                try:
                    # When tracking is enabled, try to use Ultralytics tracking to get stable IDs
                    results = None
                    used_tracking = False
                    tracker_to_use = _resolve_tracker_arg(tracker_type) if track else None
                    if track and tracker_to_use:
                        try:
                            results = model.track(
                                frame,
                                conf=conf,
                                persist=True,
                                verbose=False,
                                tracker=tracker_to_use,
                            )
                            used_tracking = True
                        except Exception:
                            # Fallback to standard predict
                            results = model.predict(frame, conf=conf, verbose=False)
                            used_tracking = False
                    else:
                        results = model.predict(frame, conf=conf, verbose=False)
                    pose_res = None
                    try:
                        pose_res = pose_model.predict(frame, conf=0.25, verbose=False)
                    except Exception:
                        pose_res = None
                    event_texts = []
                    persons_xyxy_local: List[List[int]] = []
                    # Draw boxes, labels, and optional track IDs
                    ids = getattr(results[0].boxes, "id", None) if results and len(results) else None
                    for idx, box in enumerate(results[0].boxes):
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf_val = float(box.conf)
                        label = model.names[int(box.cls)]
                        track_id_txt = ""
                        if ids is not None and hasattr(ids, "__len__") and idx < len(ids) and ids[idx] is not None:
                            try:
                                track_id = int(ids[idx])
                                track_id_txt = f" ID:{track_id}"
                            except Exception:
                                track_id_txt = ""
                        color = (0, 255, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"{label}{track_id_txt} {conf_val:.2f}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        if int(box.cls) == 0:
                            persons_xyxy_local.append([x1,y1,x2,y2])
                    # Pose-based overlays for pocket/bag
                    if pose_res is not None and persons_xyxy_local:
                        kps = getattr(pose_res[0], "keypoints", None)
                        if kps is not None and hasattr(kps, "xy"):
                            try:
                                kparr = kps.xy.cpu().numpy() if hasattr(kps.xy, "cpu") else kps.xy
                                lim = min(len(kparr), len(persons_xyxy_local))
                                for i in range(lim):
                                    kp = kparr[i]
                                    px1,py1,px2,py2 = persons_xyxy_local[i]
                                    diag = max(1.0, ((px2-px1)**2 + (py2-py1)**2) ** 0.5)
                                    ratio_pocket = getattr(config, "HAND_TO_POCKET_DIST_RATIO", 0.2)
                                    ratio_bag = getattr(config, "HAND_TO_BAG_DIST_RATIO", 0.2)
                                    # keypoint indices (COCO-like): 9,10 wrists; 11,12 hips
                                    rx, ry = kp[9]
                                    lx, ly = kp[10]
                                    rhx, rhy = kp[11]
                                    lhx, lhy = kp[12]
                                    from math import hypot
                                    def near(a,b,ratio):
                                        return hypot(a[0]-b[0], a[1]-b[1]) <= ratio * diag
                                    pocket = any([
                                        near((rx,ry),(rhx,rhy), ratio_pocket),
                                        near((rx,ry),(lhx,lhy), ratio_pocket),
                                        near((lx,ly),(rhx,rhy), ratio_pocket),
                                        near((lx,ly),(lhx,lhy), ratio_pocket),
                                    ])
                                    if pocket:
                                        event_texts.append((px1, max(py1-30, 0), "POCKET"))
                                    # bag heuristic: wrist near lower-torso center
                                    lower_center = ((px1+px2)//2, (2*((py1+py2)//2) + py2)//3)
                                    bag_like = any([
                                        near((rx,ry), lower_center, ratio_bag),
                                        near((lx,ly), lower_center, ratio_bag),
                                    ])
                                    if bag_like:
                                        event_texts.append((px1, max(py1-15, 0), "BAG"))
                            except Exception:
                                pass
                    for (tx, ty, t) in event_texts[-3:]:
                        cv2.putText(frame, t, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                except Exception:
                    pass

            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        cap.release()

    return StreamingResponse(gen_frames(),
                             media_type='multipart/x-mixed-replace; boundary=frame')
    








# ==============================================================
# 🚀 Run Server
# ==============================================================
if __name__ == "__main__":
    logger.info("🚀 Launching Smart Surveillance FastAPI Server on port 8001")
    uvicorn.run(app, host="127.0.0.1", port=8001, reload=False)

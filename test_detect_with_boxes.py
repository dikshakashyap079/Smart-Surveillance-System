# test_detect_with_boxes.py -- improved, robust version
import cv2
from ultralytics import YOLO
import time
import os
from collections import deque
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
import sys

# ---------- CONFIG ----------
MODEL_PATH = "yolov8n.pt"       # path to YOLO weights
CAMERA_SOURCE = 0               # 0 for webcam, or "rtsp://user:pass@IP:PORT/stream" for CCTV
OUTPUT_DIR = "clips"
FPS_TARGET = 20                 # nominal FPS for recording & buffer
PRE_BUFFER_SECONDS = 3
CLIP_DURATION_SECONDS = 5
PROCESS_EVERY_N_FRAMES = 1      # set >1 to skip frames for speed (e.g., 2 processes every 2nd frame)
TRACKER_MAX_AGE = 30
DETECT_CLASSES = {"person", "bag", "backpack", "handbag", "bottle"}  # classes to track/consider
CONF_THRESHOLD = 0.35          # detection confidence threshold
# ----------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Safe model load
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"[ERROR] Could not load model at {MODEL_PATH}: {e}")
    sys.exit(1)

# Open video capture (webcam or CCTV RTSP)
cap = cv2.VideoCapture(CAMERA_SOURCE)
if not cap.isOpened():
    print(f"[ERROR] Cannot open camera/source: {CAMERA_SOURCE}")
    print("If you want to use CCTV, set CAMERA_SOURCE to your RTSP/HTTP stream URL.")
    sys.exit(1)

# Tracker
tracker = DeepSort(max_age=TRACKER_MAX_AGE)

# Frame buffer for pre-recording
frame_buffer = deque(maxlen=PRE_BUFFER_SECONDS * FPS_TARGET)

# Recording state
out = None
recording = False
start_time = None

prev_time = None
frame_count = 0

def bbox_iou_overlap(b1, b2):
    """
    Compute simple overlap (intersection area / area of smaller box).
    b format: [x1, y1, x2, y2]
    Returns overlap ratio between 0 and 1.
    """
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])

    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter_area = (x2 - x1) * (y2 - y1)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    smaller = min(area1, area2) if min(area1, area2) > 0 else 1
    return inter_area / smaller

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Empty frame received, stopping.")
            break

        frame_count += 1

        # Use a fixed display size to keep things stable
        frame_resized = cv2.resize(frame, (640, 480))
        frame_buffer.append(frame_resized.copy())

        # Optionally skip frames to improve throughput
        if (frame_count - 1) % PROCESS_EVERY_N_FRAMES != 0:
            # still show the frame with overlays from previous detection (optional)
            cv2.imshow("YOLO Theft Detection", frame_resized)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Run YOLO inference (non-verbose)
        # Note: ultralytics YOLO returns iterable Results; using default call is fine.
        results = model(frame_resized, verbose=False)

        detections_for_tracker = []  # we'll try to build a list the tracker accepts
        drawn_boxes = []

        # Parse results
        for res in results:
            # res.boxes is a Boxes object; iterate through boxes if present
            try:
                boxes = res.boxes
            except Exception:
                boxes = []
            for box in boxes:
                # xyxy: tensor with shape (1,4) typically
                coords = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], "cpu") else np.array(box.xyxy[0])
                x1, y1, x2, y2 = map(int, coords)
                conf = float(box.conf[0]) if hasattr(box.conf, "__len__") else float(box.conf)
                cls_idx = int(box.cls[0]) if hasattr(box.cls, "__len__") else int(box.cls)
                label = model.names.get(cls_idx, str(cls_idx))

                if conf < CONF_THRESHOLD:
                    continue

                # Draw box and label
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_resized, f"{label} {conf:.2f}", (x1, max(15, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                drawn_boxes.append((label, (x1, y1, x2, y2), conf))

                # Prepare detection item for tracker
                # Two common formats trackers accept:
                # 1) ([x, y, w, h], confidence, class)
                # 2) [x1, y1, x2, y2, confidence, class]
                w = x2 - x1
                h = y2 - y1
                detections_for_tracker.append(([x1, y1, w, h], conf, label))

        # Update tracker (try common input shapes)
        try:
            tracks = tracker.update_tracks(detections_for_tracker, frame=frame_resized)
        except Exception:
            # Fallback: convert to alternative format and retry
            alt = []
            for d in detections_for_tracker:
                bbox_wh = d[0]
                x1, y1, w, h = bbox_wh
                x2 = int(x1 + w)
                y2 = int(y1 + h)
                alt.append([int(x1), int(y1), int(x2), int(y2), float(d[1]), d[2]])
            try:
                tracks = tracker.update_tracks(alt, frame=frame_resized)
            except Exception as e:
                print(f"[WARNING] Tracker update failed: {e}")
                tracks = []

        # Detection logic: check person-object overlap
        detection_found = False
        person_boxes = []
        obj_boxes = []

        for t in tracks:
            try:
                if not t.is_confirmed():
                    continue
            except Exception:
                # Some tracker implementations don't have is_confirmed
                pass

            # get tracked bbox in [l,t,r,b] format if available
            try:
                ltrb = t.to_ltrb()
                # convert to ints
                bx = [int(float(x)) for x in ltrb]
            except Exception:
                # fallback: try bounding box attr
                try:
                    bx = t.rect  # not guaranteed
                except Exception:
                    continue

            # get class of the detection associated with this track
            try:
                det_cls = t.get_det_class()  # if provided
            except Exception:
                # fallback to .det_class or .class_name
                det_cls = getattr(t, "det_class", None) or getattr(t, "class_name", None) or None

            # normalize class name
            if isinstance(det_cls, (list, tuple)):
                det_cls = det_cls[0] if det_cls else None
            if det_cls is None:
                det_cls = "unknown"

            if str(det_cls).lower() == "person" or "person" in str(det_cls).lower():
                person_boxes.append(bx)
                # draw track id
                try:
                    tid = t.track_id
                    cv2.putText(frame_resized, f"P:{tid}", (bx[0], max(12, bx[1]-4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                except Exception:
                    pass
            else:
                obj_boxes.append((det_cls, bx))
                try:
                    tid = t.track_id
                    cv2.putText(frame_resized, f"O:{tid}", (bx[0], max(12, bx[1]-4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                except Exception:
                    pass

        # Overlap check (person vs object)
        for p in person_boxes:
            for obj_cls, o in obj_boxes:
                overlap = bbox_iou_overlap(p, o)
                # tune threshold to define "interaction"
                if overlap > 0.15 and (str(obj_cls).lower() in DETECT_CLASSES or obj_cls == "unknown"):
                    detection_found = True
                    cv2.putText(frame_resized, f"Interaction: {obj_cls}", (p[0], p[1]-20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    break
            if detection_found:
                break

        # Start recording if detected
        if detection_found and not recording:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            out_path = os.path.join(OUTPUT_DIR, f"clip_{timestamp}.mp4")
            out = cv2.VideoWriter(out_path,
                                  cv2.VideoWriter_fourcc(*'mp4v'),
                                  FPS_TARGET, (640, 480))
            recording = True
            start_time = time.time()
            print(f"[INFO] Started recording: {out_path}")
            # write pre-buffered frames
            for buf_frame in frame_buffer:
                out.write(buf_frame)

        # Continue recording if active
        if recording and out is not None:
            out.write(frame_resized)
            if time.time() - start_time > CLIP_DURATION_SECONDS:
                recording = False
                out.release()
                out = None
                print("[INFO] Clip saved!")

        # FPS calculation (robust)
        curr_time = time.time()
        if prev_time is None:
            fps_disp = 0.0
        else:
            delta = curr_time - prev_time
            fps_disp = 1.0 / delta if delta > 0 else 0.0
        prev_time = curr_time

        cv2.putText(frame_resized, f"FPS: {fps_disp:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Show frame
        cv2.imshow("YOLO Theft Detection", frame_resized)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[INFO] Quitting by user request.")
            break

except KeyboardInterrupt:
    print("[INFO] Interrupted by user")

finally:
    if out is not None:
        out.release()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Cleaned up resources.")

import cv2
from ultralytics import YOLO
import time
import os
from collections import deque
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load YOLO model
model = YOLO("yolov8n.pt")  # replace with your model path

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

# Folder to save clips
os.makedirs("clips", exist_ok=True)

# Tracker
tracker = DeepSort(max_age=30)

# Pre-buffer for last few seconds
pre_buffer_seconds = 3
fps = 20
frame_buffer = deque(maxlen=pre_buffer_seconds * fps)

# Recording variables
out = None
recording = False
clip_duration = 5

prev_time = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_resized = cv2.resize(frame, (640, 480))
        frame_buffer.append(frame_resized.copy())

        # YOLO detection
        results = model(frame_resized)
        detections = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                # Draw bounding boxes
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_resized, f"{label} {conf:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Track only relevant objects
                if label in ["person", "bag", "bottle"]:  # customize
                    detections.append(([x1, y1, x2 - x1, y2 - y1], conf, label))

        # Update tracker
        tracks = tracker.update_tracks(detections, frame=frame_resized)

        # Check for potential “pocket/bag pick up”
        detection_found = False
        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            bbox = track.to_ltrb()  # left, top, right, bottom
            cls = track.get_det_class()
            # Example logic: if person bbox overlaps object bbox
            if cls == "person":
                for obj_track in tracks:
                    if obj_track.get_det_class() != "person":
                        x1o, y1o, x2o, y2o = obj_track.to_ltrb()
                        # Simple overlap check
                        if (x1o < bbox[2] and x2o > bbox[0] and
                            y1o < bbox[3] and y2o > bbox[1]):
                            detection_found = True

        # Start recording if detected
        if detection_found and not recording:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            out = cv2.VideoWriter(f"clips/clip_{timestamp}.mp4",
                                  cv2.VideoWriter_fourcc(*'mp4v'),
                                  fps, (640, 480))
            recording = True
            start_time = time.time()
            print(f"Started recording: clip_{timestamp}.mp4")
            # Write pre-buffer frames
            for buf_frame in frame_buffer:
                out.write(buf_frame)

        # Continue recording
        if recording:
            out.write(frame_resized)
            if time.time() - start_time > clip_duration:
                recording = False
                out.release()
                out = None
                print("Clip saved!")

        # FPS
        curr_time = time.time()
        fps_disp = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(frame_resized, f"FPS: {fps_disp:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Show frame
        cv2.imshow('YOLO Theft Detection', frame_resized)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Stopped by user")

finally:
    if out is not None:
        out.release()
    cap.release()
    cv2.destroyAllWindows()

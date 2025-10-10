# dashboard_inhanced.py
# Merged Streamlit dashboard (enhanced) — includes Live CCTV with detection overlay and Logs page.
# Keep your existing backend (main.py) running at API_URL (default http://127.0.0.1:8000)

import streamlit as st
import requests
import pandas as pd
import cv2
import numpy as np
import os
import json
import time
from io import BytesIO
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from collections import deque
from datetime import datetime, timedelta

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Smart Surveillance (Enhanced)",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🚨"
)

# ---------------- Config ----------------
API_URL = "http://127.0.0.1:8001"   # change if your backend runs elsewhere
SAVE_DIR = "saved_sessions"
LOCAL_CLIP_DIR = "events"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOCAL_CLIP_DIR, exist_ok=True)

# ---------------- Small Helper CSS (keeps both themes workable) ----------------
st.markdown("""
    <style>
    /* general */
    body { background: linear-gradient(135deg,#0E1117 0%, #12121a 100%); color: #fff; font-family: Inter, Poppins, sans-serif; }
    .header { text-align:center; padding: 18px; }
    .header h1 { color: #FF6B6B; margin: 0; font-size: 32px; }
    .card { padding: 12px; border-radius:10px; background: rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.04); }
    .small-muted { color: #cbd5e1; font-size: 13px; }
    .status-indicator {display:inline-block;width:10px;height:10px;border-radius:50%; margin-right:8px;}
    .status-online{background:#28a745}.status-warn{background:#ffc107}.status-off{background:#dc3545}
    .clip-grid{display:grid; grid-template-columns: repeat(auto-fill,minmax(240px,1fr)); gap:12px;}
    .clip-card{background:rgba(255,255,255,0.03); padding:8px; border-radius:8px; border:1px solid rgba(255,255,255,0.06);}
    /* log box */
    .log-box {background-color:#000000;color:#00FF66;font-family:"Courier New",monospace;border-radius:10px;
              padding:10px;max-height:600px;overflow-y:auto;box-shadow:0 0 15px rgba(0,255,100,0.3);}
    </style>
""", unsafe_allow_html=True)

# ---------------- Sidebar / Mode selection ----------------
st.sidebar.markdown("## 🔧 App Mode")
app_mode = st.sidebar.selectbox("Choose UI Mode", ["Pro Mode (Enhanced)", "Basic Mode (Lightweight)"])

st.sidebar.markdown("---")
st.sidebar.markdown("## 🔍 Navigation")
if app_mode == "Pro Mode (Enhanced)":
    nav_options = [
        "🏠 Dashboard",
        "📷 Live Detection",
        "📡 Live CCTV",
        "🖼 Image Analysis",
        "🎥 Video Analysis",
        "📊 Analytics",
        "📄 Logs",
        "⚙️ Settings"
    ]
else:
    nav_options = [
        "🏠 Home",
        "📷 Webcam Detection",
        "🖼 Upload Image",
        "🎥 Upload Video",
        "📡 Live CCTV"
    ]

default_mode = st.session_state.get("last_mode", nav_options[0])
try:
    default_index = nav_options.index(default_mode)
except ValueError:
    default_index = 0

st.sidebar.radio("Navigation", nav_options, index=default_index, key="nav_mode")
mode = st.session_state.nav_mode
st.session_state.last_mode = mode

st.sidebar.markdown("---")
# Bind sliders to session_state so changes persist and propagate reliably
conf_default = st.session_state.get("conf_threshold", 0.25)
maxdet_default = st.session_state.get("max_detections", 10)
st.sidebar.slider("Confidence Threshold", 0.1, 1.0, conf_default, key="conf_threshold")
st.sidebar.slider("Max Detections", 1, 100, maxdet_default, key="max_detections")
conf_threshold = st.session_state.conf_threshold
max_detections = st.session_state.max_detections
st.sidebar.markdown(f"**Backend:** {API_URL}")
st.sidebar.markdown(f"**Last Update:** {time.strftime('%Y-%m-%d %H:%M:%S')}")

# ---------------- Utility functions ----------------
def safe_get_json(url, timeout=4):
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None

def get_system_metrics():
    return safe_get_json(f"{API_URL}/status", timeout=4)

def get_health():
    return safe_get_json(f"{API_URL}/health", timeout=3)

# NEW helper: get recent logs from backend (backend must provide this endpoint)
def get_recent_logs(limit: int = 30):
    try:
        r = requests.get(f"{API_URL}/logs/recent?limit={limit}", timeout=5)
        if r.status_code == 200:
            return r.json().get("logs", [])
    except Exception as e:
        st.warning(f"Failed to fetch logs: {e}")
    return []

def get_local_clips():
    files = [f for f in os.listdir(LOCAL_CLIP_DIR) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
    files = sorted(files, key=lambda x: os.path.getmtime(os.path.join(LOCAL_CLIP_DIR, x)), reverse=True)
    return files

def remote_clip_url(filename: str) -> str:
    return f"{API_URL}/events/files/{filename}"

def download_and_save_remote_clip(clip_path: str) -> str:
    filename = os.path.basename(clip_path)
    remote = remote_clip_url(filename)
    local = os.path.join(LOCAL_CLIP_DIR, filename)
    if os.path.exists(local):
        return local
    r = requests.get(remote, stream=True, timeout=30)
    r.raise_for_status()
    with open(local, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    return local

def delete_local_clip(filename: str):
    path = os.path.join(LOCAL_CLIP_DIR, filename)
    if os.path.exists(path):
        os.remove(path)
        return True
    return False

def cleanup_old_clips(keep_last: int = 10):
    clips = get_local_clips()
    if len(clips) <= keep_last:
        return 0
    to_remove = clips[keep_last:]
    removed = 0
    for c in to_remove:
        try:
            os.remove(os.path.join(LOCAL_CLIP_DIR, c))
            removed += 1
        except:
            pass
    return removed

def encode_jpeg_bytes(frame: np.ndarray) -> bytes:
    _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes()

def get_display_img(frame: np.ndarray, display_width: int):
    h, w = frame.shape[:2]
    if w <= display_width:
        return frame
    scale = display_width / w
    return cv2.resize(frame, (int(w*scale), int(h*scale)))

# ---------------- Session state defaults used by both modes ----------------
if "live_running" not in st.session_state:
    st.session_state.live_running = False
if "cap" not in st.session_state:
    st.session_state.cap = None
if "prebuffer" not in st.session_state:
    st.session_state.prebuffer = deque(maxlen=30)
if "writer" not in st.session_state:
    st.session_state.writer = None
if "_frame_idx" not in st.session_state:
    st.session_state._frame_idx = 0
if "_save_frames_left" not in st.session_state:
    st.session_state._save_frames_left = 0
if "_last_save_filename" not in st.session_state:
    st.session_state._last_save_filename = None
# NEW: cctv_running flag & storage
if "cctv_running" not in st.session_state:
    st.session_state.cctv_running = False

# ---------------- Small EVENT_STYLE for friendly names ----------------
EVENT_STYLE = {
    "hand_to_pocket_with_item": ("theft", "Theft / Pocketing"),
    "put_item_in_bag": ("normal", "Put Item in Bag"),
    "aggressive_action": ("aggressive", "Aggressive Action"),
    "loitering_person": ("gesture", "Loitering"),
    "fall_down": ("fall", "Fall Detected"),
    "fighting_action": ("fight", "Fighting / Scuffle"),
    "object_left_behind": ("left", "Object Left Behind"),
    "crowd_density": ("crowd", "High Crowd Density"),
}

# ---------------- Header ----------------
st.markdown('<div class="header"><h1>🚨 Smart Surveillance Dashboard (Merged)</h1></div>', unsafe_allow_html=True)

# -- Enhanced persistence for session state & event data --
if "dashboard_initialized" not in st.session_state:
    st.session_state.dashboard_initialized = True
    # Remember user sidebar/nav settings
    st.session_state.last_mode = mode
    # Automatic reload/refresh of events list from disk/API
    st.session_state.recent_clips = get_local_clips()
    st.session_state.logs_cache = get_recent_logs(limit=30)

# On each run, auto-restore clips and nav state
if "recent_clips" not in st.session_state or st.session_state.recent_clips is None:
    st.session_state.recent_clips = get_local_clips()
# Optionally restore last nav mode
if "last_mode" in st.session_state:
    mode = st.session_state.last_mode
# No auto-clear of event data unless user requests

# Replace any st.experimental_rerun() calls for reload buttons with function
# st.button("🔃 Refresh") in event clips/logs sections should update st.session_state.recent_clips/logs_cache instead of resetting all states

# ---------------- PRO MODE ----------------
if app_mode == "Pro Mode (Enhanced)":

    # ---------------- Dashboard Home ----------------
    if mode == "🏠 Dashboard":
        st.subheader("📊 System Overview")
        health = get_health()
        metrics = get_system_metrics()
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if health and health.get("system_health", {}).get("status") == "healthy":
                st.markdown('<span class="status-indicator status-online"></span> <b>System Online</b>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="status-indicator status-off"></span> <b>Offline/Unreachable</b>', unsafe_allow_html=True)
            st.markdown("**API**: " + (API_URL))

        with col2:
            device = metrics.get("device", "Unknown") if metrics else "Unknown"
            conf_cfg = metrics.get("config", {}).get("confidence_threshold", conf_threshold) if metrics else conf_threshold
            st.markdown(f"**Device**: `{device}`")
            st.markdown(f"**Conf (backend)**: `{conf_cfg:.2f}`")

        with col3:
            if metrics and "config" in metrics:
                st.markdown(f"**Event cooldown**: {metrics['config'].get('event_cooldown', 15)}s")
                st.markdown(f"**Max clips**: {metrics['config'].get('max_clips', 12)}")
            else:
                st.markdown("**Event cooldown**: -")
                st.markdown("**Max clips**: -")

        with col4:
            if metrics and "health" in metrics:
                health_local = metrics["health"]
                st.markdown(f"**Status**: {health_local.get('status','Unknown')}")
                st.markdown(f"CPU: {health_local.get('cpu_percent',0):.1f}%")
                st.markdown(f"Mem: {health_local.get('memory_percent',0):.1f}%")
            else:
                st.markdown("**Health**: N/A")

        st.markdown("---")
        st.subheader("📈 Event Statistics (example)")
        stats = {"Falls":3, "Fights":2, "Crowd":1, "Aggressive":2, "Objects":0}
        df_events = pd.DataFrame({"Event Type": list(stats.keys()), "Count": list(stats.values())})
        fig_events = px.bar(df_events, x="Event Type", y="Count", color="Count")
        fig_events.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_events, use_container_width=True)

        st.markdown("### 🚨 Recent Event Clips")
        clips = get_local_clips()
        if clips:
            st.markdown('<div class="clip-grid">', unsafe_allow_html=True)
            for c in clips[:8]:
                st.markdown('<div class="clip-card">', unsafe_allow_html=True)
                st.markdown(f"**{c}**")
                # try remote first
                try:
                    st.video(remote_clip_url(c))
                except:
                    try:
                        st.video(os.path.join(LOCAL_CLIP_DIR, c))
                    except:
                        st.write("Preview not available")
                cols = st.columns([1,1,1])
                if cols[0].button(f"Open##{c}"):
                    try:
                        st.video(os.path.join(LOCAL_CLIP_DIR, c))
                    except:
                        st.markdown(f"[Open remote clip]({remote_clip_url(c)})")
                if cols[1].button(f"Download##{c}"):
                    st.markdown(f"[Download remote clip]({remote_clip_url(c)})")
                if cols[2].button(f"Delete##{c}"):
                    if delete_local_clip(c):
                        st.success(f"Deleted {c}")
                        st.experimental_rerun()
                st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("No recent events found")

    # ---------------- Live Detection (Pro) ----------------
    elif mode == "📷 Live Detection":
        st.subheader("📷 Live Detection (Pro)")
        
        # Alert popup display (5 second timer)
        if hasattr(st.session_state, 'alert_message') and hasattr(st.session_state, 'alert_time'):
            if time.time() - st.session_state.alert_time < 5:  # Show for 5 seconds
                st.error(st.session_state.alert_message, icon="⚠️")
            else:
                # Clear alert after 5 seconds
                if 'alert_message' in st.session_state:
                    del st.session_state.alert_message
                if 'alert_time' in st.session_state:
                    del st.session_state.alert_time
        
        col_left, col_right = st.columns([3,1])
        with col_left:
            st.markdown("### Live Feed & Controls")
            source_type = st.selectbox("Source", ["Webcam (default)", "RTSP / IP Camera (paste URL)", "CCTV Camera (192.168.1.140)"])
            rtsp_url = ""
            if source_type.startswith("RTSP") or "RTSP" in source_type:
                rtsp_url = st.text_input("RTSP URL (rtsp://user:pass@ip:554/stream)", "")
            elif source_type.startswith("CCTV"):
                # CCTV Configuration
                col1, col2 = st.columns(2)
                with col1:
                    cctv_ip = st.text_input("Camera IP", value="192.168.1.140")
                    cctv_username = st.text_input("Username", value="admin")
                with col2:
                    cctv_password = st.text_input("Password", value="admin", type="password")
                    cctv_stream = st.selectbox("Stream", ["/stream1", "/stream2", "/cam/realmonitor?channel=1&subtype=0"])
                
                if st.button("🔍 Test & Generate URL"):
                    try:
                        # Test connection
                        test_response = requests.get(f"{API_URL}/cctv/test")
                        if test_response.status_code == 200:
                            test_result = test_response.json()
                            if test_result["accessible"]:
                                st.success("✅ Camera accessible!")
                            else:
                                st.warning("⚠️ Camera not accessible - check IP/network")
                        
                        # Generate stream URL
                        url_response = requests.get(f"{API_URL}/cctv/stream-url", params={
                            "ip": cctv_ip,
                            "username": cctv_username,
                            "password": cctv_password,
                            "stream_path": cctv_stream
                        })
                        if url_response.status_code == 200:
                            url_result = url_response.json()
                            rtsp_url = url_result["stream_url"]
                            st.code(f"Generated URL: {rtsp_url}")
                        else:
                            st.error("Failed to generate stream URL")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                
                rtsp_url = st.text_input("RTSP URL", value=rtsp_url, help="Generated or manually entered RTSP URL")
            start_btn = st.button("▶️ Start Detection")
            stop_btn = st.button("⏹️ Stop Detection")

            # performance controls
            frame_skip = st.number_input("Frame Skip (display every Nth frame)", min_value=1, max_value=10, value=2)
            detect_every_n_frames = st.number_input("Run detection every N frames", min_value=1, max_value=60, value=6)
            display_width = st.number_input("Display width (px)", min_value=200, max_value=1600, value=920)
            # Default off to avoid saving on normal detections
            save_clips = st.checkbox("Save Clips (only on suspicious events)", value=False)
            pre_seconds = st.number_input("Pre-buffer seconds", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
            post_seconds = st.number_input("Post-save seconds", min_value=0.5, max_value=10.0, value=2.0, step=0.5)

            # init prebuffer desired length
            try:
                cam_fps_guess = 15.0
                st.session_state.prebuffer = deque(maxlen=max(1, int(pre_seconds * cam_fps_guess)))
            except:
                st.session_state.prebuffer = deque(maxlen=30)

            image_placeholder = st.empty()
            status_placeholder = st.empty()
            info_placeholder = st.empty()

            # Start handling
            if start_btn and not st.session_state.live_running:
                # choose source
                src = 0 if source_type == "Webcam (default)" else rtsp_url.strip()
                # try to open with FFMPEG backend for RTSP (better stability)
                if isinstance(src, str) and src.startswith("rtsp"):
                    try:
                        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
                    except:
                        cap = cv2.VideoCapture(src)
                else:
                    cap = cv2.VideoCapture(src)
                time.sleep(0.2)
                if not cap.isOpened():
                    st.error("Failed to open source. Check RTSP URL or webcam.")
                    if st.session_state.cap is not None:
                        try:
                            st.session_state.cap.release()
                        except:
                            pass
                        st.session_state.cap = None
                else:
                    # adjust prebuffer to fps
                    try:
                        cam_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
                        st.session_state.prebuffer = deque(maxlen=max(1, int(pre_seconds * cam_fps)))
                    except:
                        st.session_state.prebuffer = deque(maxlen=max(1, int(pre_seconds * 15)))

                    st.session_state.cap = cap
                    st.session_state.live_running = True
                    st.session_state._frame_idx = 0
                    st.session_state._save_frames_left = 0
                    st.session_state._last_save_filename = None
                    st.session_state.writer = None
                    status_placeholder.success("Live detection started")

            # Stop handling
            if stop_btn and st.session_state.live_running:
                st.session_state.live_running = False
                status_placeholder.info("Stopping live detection...")
                if st.session_state.writer is not None:
                    try:
                        st.session_state.writer.release()
                    except:
                        pass
                    st.session_state.writer = None
                if st.session_state.cap is not None:
                    try:
                        st.session_state.cap.release()
                    except:
                        pass
                    st.session_state.cap = None

            # Main capture loop (blocking — Streamlit single-thread friendly approach)
            if st.session_state.live_running and st.session_state.cap is not None:
                cap = st.session_state.cap
                frame_idx = st.session_state._frame_idx
                cam_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
                writer_fps = max(5, int(cam_fps))
                post_len = max(1, int(post_seconds * writer_fps))

                try:
                    while st.session_state.live_running:
                        ret, frame = cap.read()
                        if not ret:
                            status_placeholder.error("Frame read failed — stream closed or disconnected.")
                            st.session_state.live_running = False
                            break

                        # add to prebuffer
                        st.session_state.prebuffer.append(frame.copy())

                        # show display
                        disp = get_display_img(frame, display_width)
                        image_placeholder.image(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), use_container_width=False, width=display_width)

                        # detection scheduling (calls backend /detect/)
                        # Use current sidebar values from session state
                        conf_threshold = st.session_state.conf_threshold
                        max_detections = st.session_state.max_detections
                        if (frame_idx % frame_skip) == 0 and (frame_idx % detect_every_n_frames) == 0:
                            try:
                                jpg = encode_jpeg_bytes(frame)
                                resp = requests.post(
                                    f"{API_URL}/detect/",
                                    files={"file": ("frame.jpg", jpg, "image/jpeg")},
                                    params={"conf": conf_threshold, "max_det": max_detections},
                                    timeout=6
                                )
                                if resp.status_code == 200:
                                    data = resp.json()
                                    dets = data.get("detections", [])
                                    events = data.get("events", [])
                                    persons = sum(1 for d in dets if d.get("class_id") == 0)
                                    others = len(dets) - persons
                                    status_placeholder.info(f"Detections: persons={persons}, other_objects={others}")
                                    # Debug: Show what events were detected
                                    if events:
                                        status_placeholder.warning(f"Suspicious events: {events}")
                                        # Set alert in session state for popup display
                                        st.session_state.alert_message = f"🚨 ALERT: Suspicious Activity Detected! {', '.join(events)}"
                                        st.session_state.alert_time = time.time()
                                    else:
                                        status_placeholder.info(f"No suspicious events detected. Events: {events}")
                                    
                                    # only save clips for suspicious events confirmed by backend
                                    ALLOWED_SAVE_EVENTS = {"theft_suspected", "hand_to_pocket_with_item", "put_item_in_bag", "loitering_person", "fighting_action", "fall_down"}
                                    backend_events = [e for e in events if e in ALLOWED_SAVE_EVENTS]
                                    has_suspicious_event = len(backend_events) > 0
                                    
                                    # Debug: Show save decision
                                    if save_clips:
                                        if has_suspicious_event:
                                            status_placeholder.success(f"✅ Will save clip - suspicious event detected: {backend_events}")
                                        else:
                                            status_placeholder.info(f"ℹ️ No clip saved - no suspicious events (events: {events})")
                                    
                                    if save_clips and has_suspicious_event and st.session_state._save_frames_left == 0:
                                        timestamp = int(time.time())
                                        # name clip according to first backend event for traceability
                                        etype = backend_events[0] if backend_events else "event"
                                        fname = f"{etype}_{timestamp}.mp4"
                                        out_path = os.path.join(LOCAL_CLIP_DIR, fname)
                                        h, w = frame.shape[:2]
                                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                                        writer = cv2.VideoWriter(out_path, fourcc, writer_fps, (w, h))
                                        # write prebuffer
                                        for bf in list(st.session_state.prebuffer):
                                            writer.write(bf)
                                        st.session_state.writer = writer
                                        st.session_state._save_frames_left = post_len
                                        st.session_state._last_save_filename = fname
                                        status_placeholder.success(f"Event clip started: {fname}")
                                else:
                                    status_placeholder.warning("Detect endpoint returned error.")
                            except Exception as e:
                                status_placeholder.error(f"Detect request failed: {e}")

                        # writing post frames
                        if st.session_state._save_frames_left > 0 and st.session_state.writer is not None:
                            try:
                                st.session_state.writer.write(frame)
                                st.session_state._save_frames_left -= 1
                                if st.session_state._save_frames_left <= 0:
                                    try:
                                        st.session_state.writer.release()
                                    except:
                                        pass
                                    saved_name = st.session_state._last_save_filename
                                    st.session_state.writer = None
                                    st.session_state._last_save_filename = None
                                    status_placeholder.success(f"Saved clip: {saved_name}")
                            except Exception as e:
                                status_placeholder.error(f"Failed writing clip frame: {e}")
                                st.session_state.writer = None
                                st.session_state._save_frames_left = 0

                        frame_idx += 1
                        st.session_state._frame_idx = frame_idx
                        time.sleep(0.03)
                finally:
                    # cleanup
                    if st.session_state.writer is not None:
                        try:
                            st.session_state.writer.release()
                        except:
                            pass
                        st.session_state.writer = None
                    if st.session_state.cap is not None:
                        try:
                            st.session_state.cap.release()
                        except:
                            pass
                        st.session_state.cap = None
                    st.session_state.live_running = False
                    status_placeholder.info("Live stopped")

        with col_right:
            st.markdown("### ⚙️ Detection Settings")
            st.write(f"Confidence (UI): **{conf_threshold:.2f}**")
            st.write(f"Max Detections: **{max_detections}**")
            st.write("Save Clips: " + ("✅" if save_clips else "❌"))

        # saved clips below
        st.markdown("### 🎬 Latest Event Clips (local)")
        clips = get_local_clips()
        if clips:
            for c in clips[:12]:
                clip_path = os.path.join(LOCAL_CLIP_DIR, c)
                cols = st.columns([4,1,1])
                cols[0].write(f"**{c}**  —  {os.path.getsize(clip_path)/(1024*1024):.2f} MB")
                if cols[1].button("Play", key=f"play_{c}"):
                    try:
                        video_uri = "file://" + os.path.abspath(clip_path).replace("\\", "/")
                        st.video(video_uri)
                    except Exception as e:
                        st.error(f"Video playback failed: {e}")
                        st.markdown(f"[Open remote clip]({remote_clip_url(c)})")
                if cols[2].button("Delete", key=f"del_{c}"):
                    if delete_local_clip(c):
                        st.success(f"Deleted {c}")
                        time.sleep(0.2)
                        st.experimental_rerun()
                    else:
                        st.error("Delete failed")
        else:
            st.info("No local event clips found")

    # ---------------- CCTV (Pro) - RTSP with detection overlay ----------------
    elif mode == "📡 Live CCTV":

        # This section implements Option 2: Stream + detection overlay (you selected Option 2)
        st.subheader("📡 Live CCTV (Pro) — Stream + Detection Overlay")
        
        # Alert popup display (5 second timer)
        if hasattr(st.session_state, 'alert_message') and hasattr(st.session_state, 'alert_time'):
            if time.time() - st.session_state.alert_time < 5:  # Show for 5 seconds
                st.error(st.session_state.alert_message, icon="⚠️")
            else:
                # Clear alert after 5 seconds
                if 'alert_message' in st.session_state:
                    del st.session_state.alert_message
                if 'alert_time' in st.session_state:
                    del st.session_state.alert_time
        
        c1, c2 = st.columns([2,1])
        with c1:
            rtsp_url = st.text_input("RTSP URL (rtsp://user:pass@ip:554/stream)", value="")
            start = st.button("▶️ Start CCTV Stream")
            stop = st.button("⏹️ Stop CCTV Stream")
            display_width = st.number_input("Display width (px)", min_value=200, max_value=1600, value=960)
            run_detection = st.checkbox("Enable detection overlay (calls /detect/)", value=True)
            detection_interval = st.number_input("Detect every N frames", min_value=1, max_value=60, value=6, key="cctv_detect_interval")
            save_clips_cctv = st.checkbox("Save clips on suspicious events only", value=False)

            video_placeholder = st.empty()
            cctv_status = st.empty()

            # Start stream
            if start and not st.session_state.cctv_running:
                src = rtsp_url.strip() if rtsp_url.strip() != "" else 0
                # prefer FFMPEG for RTSP
                if isinstance(src, str) and src.startswith("rtsp"):
                    try:
                        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
                    except Exception:
                        cap = cv2.VideoCapture(src)
                else:
                    cap = cv2.VideoCapture(src)
                time.sleep(0.2)
                if not cap.isOpened():
                    st.error("Failed to open camera/RTSP. Test URL in VLC first.")
                else:
                    st.session_state.cctv_cap = cap
                    st.session_state.cctv_running = True
                    st.session_state.cctv_frame_idx = 0
                    st.session_state.cctv_writer = None
                    st.session_state.cctv_save_left = 0
                    cctv_status.success("CCTV stream started")

            # Stop stream
            if stop and st.session_state.cctv_running:
                st.session_state.cctv_running = False
                cctv_status.info("Stopping CCTV stream...")
                try:
                    if st.session_state.cctv_writer is not None:
                        st.session_state.cctv_writer.release()
                except:
                    pass
                try:
                    if hasattr(st.session_state, 'cctv_cap') and st.session_state.cctv_cap is not None:
                        st.session_state.cctv_cap.release()
                except:
                    pass
                st.session_state.cctv_cap = None

            # Main loop
            if st.session_state.cctv_running and hasattr(st.session_state, 'cctv_cap') and st.session_state.cctv_cap is not None:
                cap = st.session_state.cctv_cap
                idx = st.session_state.cctv_frame_idx
                fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
                writer_fps = max(5, int(fps))
                try:
                    while st.session_state.cctv_running:
                        ret, frame = cap.read()
                        if not ret:
                            cctv_status.error("Frame read failed — stream disconnected.")
                            st.session_state.cctv_running = False
                            break

                        # run detection periodically
                        boxes = []
                        labels = []
                        suspicious_events = []
                        if run_detection and (idx % st.session_state.cctv_detect_interval == 0):
                            try:
                                jpg = encode_jpeg_bytes(frame)
                                r = requests.post(f"{API_URL}/detect/", files={"file": ("frame.jpg", jpg, "image/jpeg")}, params={"conf": conf_threshold, "max_det": max_detections}, timeout=6)
                                if r.status_code == 200:
                                    resp = r.json()
                                    dets = resp.get("detections", [])
                                    suspicious_events = resp.get("events", [])
                                    # detections expected format: class_id, class_name, confidence, bbox [x1,y1,x2,y2]
                                    for d in dets:
                                        bbox = d.get("bbox", None)
                                        cname = d.get("class_name", str(d.get("class_id","")))
                                        confv = d.get("confidence", 0.0)
                                        if bbox is not None:
                                            # ensure ints
                                            try:
                                                x1, y1, x2, y2 = [int(v) for v in bbox]
                                                boxes.append((x1,y1,x2,y2))
                                                labels.append(f"{cname} {confv:.2f}")
                                            except Exception:
                                                pass
                                    if len(dets):
                                        cctv_status.info(f"Detections: {len(dets)}")
                                    else:
                                        cctv_status.info("No detections")
                                    # Debug: Show what events were detected
                                    if suspicious_events:
                                        cctv_status.warning(f"Suspicious events: {suspicious_events}")
                                        # Set alert in session state for popup display
                                        st.session_state.alert_message = f"🚨 ALERT: Suspicious Activity Detected! {', '.join(suspicious_events)}"
                                        st.session_state.alert_time = time.time()
                                    else:
                                        cctv_status.info(f"No suspicious events detected. Events: {suspicious_events}")
                                else:
                                    cctv_status.warning("Detect endpoint error")
                            except Exception as e:
                                cctv_status.error(f"Detect failed: {e}")

                        # draw overlays
                        for i,bb in enumerate(boxes):
                            x1,y1,x2,y2 = bb
                            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                            cv2.putText(frame, labels[i], (x1, max(y1-6,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)

                        # show
                        disp = get_display_img(frame, display_width)
                        video_placeholder.image(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), use_container_width=False, width=display_width)

                        # optional save on suspicious events only (not normal detections)
                        ALLOWED_SAVE_EVENTS = {"theft_suspected", "hand_to_pocket_with_item", "put_item_in_bag", "loitering_person", "fighting_action", "fall_down"}
                        backend_events = [e for e in suspicious_events if e in ALLOWED_SAVE_EVENTS]
                        has_suspicious_event = len(backend_events) > 0
                        
                        # Debug: Show save decision
                        if save_clips_cctv:
                            if has_suspicious_event:
                                cctv_status.success(f"✅ Will save clip - suspicious event detected: {backend_events}")
                            else:
                                cctv_status.info(f"ℹ️ No clip saved - no suspicious events (events: {suspicious_events})")
                        
                        if save_clips_cctv and has_suspicious_event and st.session_state.cctv_save_left == 0:
                            ts = int(time.time())
                            etype = backend_events[0] if backend_events else "event"
                            fname = f"{etype}_{ts}.mp4"
                            out_path = os.path.join(LOCAL_CLIP_DIR, fname)
                            h,w = frame.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(out_path, fourcc, writer_fps, (w,h))
                            # write first frame + a few subsequent frames
                            try:
                                writer.write(frame)
                            except Exception:
                                pass
                            st.session_state.cctv_writer = writer
                            st.session_state.cctv_save_left = int(2*writer_fps)  # save ~2 seconds after detection
                            st.session_state.cctv_last_saved = fname
                            cctv_status.success(f"Started saving clip: {fname}")

                        # continue writing if active
                        if hasattr(st.session_state,'cctv_save_left') and st.session_state.cctv_save_left > 0 and st.session_state.cctv_writer is not None:
                            try:
                                st.session_state.cctv_writer.write(frame)
                                st.session_state.cctv_save_left -= 1
                                if st.session_state.cctv_save_left == 0:
                                    st.session_state.cctv_writer.release()
                                    saved = getattr(st.session_state, 'cctv_last_saved', None)
                                    cctv_status.success(f"Saved CCTV clip: {saved}")
                                    st.session_state.cctv_writer = None
                            except Exception as e:
                                cctv_status.error(f"Write failed: {e}")
                                st.session_state.cctv_writer = None
                                st.session_state.cctv_save_left = 0

                        idx += 1
                        st.session_state.cctv_frame_idx = idx
                        time.sleep(0.02)
                finally:
                    try:
                        if st.session_state.cctv_writer is not None:
                            st.session_state.cctv_writer.release()
                    except:
                        pass
                    try:
                        if hasattr(st.session_state,'cctv_cap') and st.session_state.cctv_cap is not None:
                            st.session_state.cctv_cap.release()
                    except:
                        pass
                    st.session_state.cctv_running = False
                    cctv_status.info("CCTV stopped")

    # ---------------- Image Analysis ----------------
    elif mode == "🖼 Image Analysis":
        st.subheader("🖼 Image Analysis")
        uploaded_file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
        if uploaded_file:
            col1, col2 = st.columns(2)
            with col1:
                st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
            with col2:
                if st.button("🔍 Analyze Image"):
                    with st.spinner("Analyzing..."):
                        try:
                            response = requests.post(
                                f"{API_URL}/detect/",
                                files={"file": (uploaded_file.name if hasattr(uploaded_file,"name") else "uploaded.jpg",
                                                uploaded_file.getvalue(),
                                                uploaded_file.type if hasattr(uploaded_file,"type") else "image/jpeg")},
                                params={"conf": conf_threshold},
                                timeout=20
                            )
                            if response.status_code == 200:
                                result = response.json()
                                detections = result.get("detections", [])
                                st.success(f"✅ Found {len(detections)} objects")
                                for d in detections:
                                    st.markdown(f"<div class='card'>**{d['class_name']}** — {d['confidence']:.2f} — {d.get('bbox','')}</div>", unsafe_allow_html=True)
                            else:
                                st.error("❌ Analysis failed")
                        except Exception as e:
                            st.error(f"❌ Error: {e}")

    # ---------------- Video Analysis ----------------
    elif mode == "🎥 Video Analysis":
        st.subheader("🎥 Video Analysis")
        uploaded_video = st.file_uploader("Upload a video", type=["mp4","avi","mov","mkv"])
        debug_show_raw = st.checkbox("Show raw backend response (debug)", value=False)
        use_stream = st.checkbox("Use streaming analysis (incremental)", value=False)
        if uploaded_video:
            st.video(uploaded_video)
            if st.button("🎬 Analyze Video"):
                if use_stream:
                    # Fall back to batch analysis because backend does not expose /analyze_stream
                    st.warning("Streaming analysis not supported by backend. Falling back to batch analysis…")
                    with st.spinner("Sending video for batch analysis..."):
                        try:
                            r = requests.post(
                                f"{API_URL}/analyze/",
                                files={"file": uploaded_video.getvalue()},
                                params={"conf": conf_threshold, "max_det": max_detections},
                                timeout=600,
                            )
                        except Exception as e:
                            st.error(f"Send failed: {e}")
                            r = None
                        if r is not None and r.status_code == 200:
                            result = r.json()
                            if debug_show_raw:
                                st.markdown("#### Raw response")
                                st.json(result)
                            events = result.get("events", [])
                            if events:
                                df = pd.DataFrame(events)
                                st.success(f"✅ {len(events)} events detected")
                                for _, e in df.iterrows():
                                    etype = e.get("type","")
                                    frame_no = e.get("frame","")
                                    clip = e.get("clip","")
                                    style_key, friendly = EVENT_STYLE.get(etype, ("gesture", etype))
                                    st.markdown(f"<div class='card'>{friendly} — frame {frame_no}</div>", unsafe_allow_html=True)
                                    if clip:
                                        filename = os.path.basename(clip)
                                        c1, c2 = st.columns([1,1])
                                        if c1.button(f"Download & Save {filename}"):
                                            try:
                                                saved = download_and_save_remote_clip(clip)
                                                st.success(f"Saved clip to {saved}")
                                            except Exception as ex:
                                                st.error(f"Download failed: {ex}")
                                        if c2.button(f"Open remote {filename}"):
                                            st.markdown(f"[Open remote clip]({remote_clip_url(filename)})")
                                st.subheader("📊 Event Summary")
                                st.write(df["type"].value_counts())
                                fig = px.scatter(df, x="frame", y="type", color="type", size=[10]*len(df))
                                st.plotly_chart(fig, use_container_width=True)
                                if st.button("💾 Save Analysis"):
                                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                                    save_path = os.path.join(SAVE_DIR, f"analysis_{timestamp}.json")
                                    with open(save_path, "w", encoding="utf-8") as f:
                                        json.dump(result, f, indent=2)
                                    st.success(f"Saved analysis JSON to {save_path}")
                            else:
                                st.info("No suspicious activity detected.")
                        else:
                            if r is not None:
                                st.error(f"Backend returned status {r.status_code}")
                else:
                    with st.spinner("Sending video for batch analysis..."):
                        try:
                            r = requests.post(
                                f"{API_URL}/analyze/",
                                files={"file": uploaded_video.getvalue()},
                                params={"conf": conf_threshold, "max_det": max_detections},
                                timeout=600,
                            )
                        except Exception as e:
                            st.error(f"Send failed: {e}")
                            r = None
                        if r is not None and r.status_code == 200:
                            result = r.json()
                            if debug_show_raw:
                                st.markdown("#### Raw response")
                                st.json(result)
                            events = result.get("events", [])
                            if events:
                                df = pd.DataFrame(events)
                                st.success(f"✅ {len(events)} events detected")
                                for _, e in df.iterrows():
                                    etype = e.get("type","")
                                    frame_no = e.get("frame","")
                                    clip = e.get("clip","")
                                    style_key, friendly = EVENT_STYLE.get(etype, ("gesture", etype))
                                    st.markdown(f"<div class='card'>{friendly} — frame {frame_no}</div>", unsafe_allow_html=True)
                                    if clip:
                                        filename = os.path.basename(clip)
                                        c1, c2 = st.columns([1,1])
                                        if c1.button(f"Download & Save {filename}"):
                                            try:
                                                saved = download_and_save_remote_clip(clip)
                                                st.success(f"Saved clip to {saved}")
                                            except Exception as ex:
                                                st.error(f"Download failed: {ex}")
                                        if c2.button(f"Open remote {filename}"):
                                            st.markdown(f"[Open remote clip]({remote_clip_url(filename)})")
                                st.subheader("📊 Event Summary")
                                st.write(df["type"].value_counts())
                                fig = px.scatter(df, x="frame", y="type", color="type", size=[10]*len(df))
                                st.plotly_chart(fig, use_container_width=True)
                                if st.button("💾 Save Analysis"):
                                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                                    save_path = os.path.join(SAVE_DIR, f"analysis_{timestamp}.json")
                                    with open(save_path, "w", encoding="utf-8") as f:
                                        json.dump(result, f, indent=2)
                                    st.success(f"Saved analysis JSON to {save_path}")
                            else:
                                st.info("No suspicious activity detected.")
                        else:
                            if r is not None:
                                st.error(f"Backend returned status {r.status_code}")

        # load saved analyses
        st.markdown("### 📁 Load Saved Analysis")
        saved_files = sorted([f for f in os.listdir(SAVE_DIR) if f.endswith(".json")])
        if saved_files:
            selected_file = st.selectbox("Select previous analysis", saved_files)
            if st.button("Load Analysis"):
                with open(os.path.join(SAVE_DIR, selected_file), "r", encoding="utf-8") as f:
                    saved_data = json.load(f)
                st.json(saved_data)
        else:
            st.info("No saved analyses found.")

        if st.button("🗑 Clear saved analysis JSONs"):
            for fname in os.listdir(SAVE_DIR):
                if fname.endswith(".json"):
                    os.remove(os.path.join(SAVE_DIR, fname))
            st.success("Cleared saved analysis JSONs")
            st.experimental_rerun()

        # clips gallery
        st.markdown("### 🎬 Latest Event Clips")
        col_refresh, col_cleanup = st.columns([1,1])
        if col_refresh.button("🔄 Refresh Clips"):
            st.experimental_rerun()
        keep = st.number_input("Keep latest (manual cleanup)", min_value=1, max_value=100, value=10)
        if col_cleanup.button("🧹 Cleanup old clips (manual)"):
            removed = cleanup_old_clips(keep_last=keep)
            st.success(f"Removed {removed} old clips")
            st.experimental_rerun()

        clips = get_local_clips()
        if clips:
            show = clips[:keep]
            st.markdown("<div class='clip-grid'>", unsafe_allow_html=True)
            for c in show:
                clip_path = os.path.join(LOCAL_CLIP_DIR, c)
                st.markdown("<div class='clip-card'>", unsafe_allow_html=True)
                st.markdown(f"**{c}**")
                # remote preferred
                try:
                    st.video(remote_clip_url(c))
                except:
                    try:
                        st.video(clip_path)
                    except:
                        st.write("Preview not available")
                cols = st.columns([1,1,1])
                if cols[0].button(f"Open##{c}"):
                    try:
                        st.video(clip_path)
                    except:
                        st.markdown(f"[Open remote clip]({remote_clip_url(c)})")
                if cols[1].button(f"Download##{c}"):
                    st.markdown(f"[Download remote clip]({remote_clip_url(c)})")
                if cols[2].button(f"Delete##{c}"):
                    if delete_local_clip(c):
                        st.success(f"Deleted {c}")
                        st.experimental_rerun()
                    else:
                        st.error("Delete failed")
                st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("No event clips found")

    # ---------------- Analytics ----------------
    elif mode == "📊 Analytics":
        st.subheader("📊 Analytics & Reports")
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", value=datetime.now() - timedelta(days=7))
        with col2:
            end_date = st.date_input("End Date", value=datetime.now())
        st.markdown("### 📈 Performance Metrics (Mock)")
        times = pd.date_range(start=start_date, end=end_date, freq="H")
        performance_data = {
            "Time": times,
            "CPU": np.clip(np.random.normal(45,10,len(times)), 0, 100),
            "Memory": np.clip(np.random.normal(60,15,len(times)), 0, 100),
            "Detections": np.random.poisson(2, len(times))
        }
        df_perf = pd.DataFrame(performance_data)
        fig_perf = go.Figure()
        fig_perf.add_trace(go.Scatter(x=df_perf["Time"], y=df_perf["CPU"], name="CPU %"))
        fig_perf.add_trace(go.Scatter(x=df_perf["Time"], y=df_perf["Memory"], name="Memory %"))
        fig_perf.add_trace(go.Bar(x=df_perf["Time"], y=df_perf["Detections"], name="Detections", yaxis="y2", opacity=0.6))
        fig_perf.update_layout(yaxis2=dict(overlaying="y", side="right"))
        st.plotly_chart(fig_perf, use_container_width=True)

    # ---------------- Logs ----------------
    elif mode == "📄 Logs":
        st.subheader("📄 System Logs")
        limit = st.number_input("Lines to show", min_value=5, max_value=500, value=100)
        auto_refresh = st.checkbox("Auto-refresh every 3s", value=True)
        logs_box = st.empty()

        def render_logs():
            logs = get_recent_logs(limit=limit)
            if not logs:
                logs_box.markdown("<div class='log-box'>No logs available or failed to fetch.</div>", unsafe_allow_html=True)
                return
            # show newest last
            txt = "\n".join(logs[-limit:])
            logs_box.markdown(f"<div class='log-box'><pre>{txt}</pre></div>", unsafe_allow_html=True)

        render_logs()
        # autos refresh loop (Streamlit pattern) — limited iterations to avoid browser lock
        if auto_refresh:
            # Use a small loop; Streamlit will re-run this script on interaction, so this is OK for basic auto-refresh.
            for _ in range(1000):
                time.sleep(3)
                render_logs()
                # If user navigates away the page will rerun; leaving this tight guard is OK.

    # ---------------- Settings ----------------
    elif mode == "⚙️ Settings":
        st.subheader("⚙️ System Settings")
        st.markdown("These settings are UI-only. To persist to backend, adapt endpoints or provide `main.py`.")
        c1, c2 = st.columns(2)
        with c1:
            ui_conf = st.slider("Confidence Threshold (UI)", 0.1, 1.0, conf_threshold, 0.05)
            ui_cooldown = st.slider("Event Cooldown (s)", 5, 60, 15)
            ui_max_clips = st.slider("Max Saved Clips", 5, 50, 12)
        with c2:
            device = st.selectbox("Device (suggested)", ["auto","cpu","cuda"])
            enable_gpu = st.checkbox("Enable GPU", value=True)
            save_debug = st.checkbox("Save Debug Clips", value=False)
        if st.button("💾 Save Settings (local UI)"):
            st.success("✅ Settings saved locally (UI). If you want these pushed to backend, provide backend endpoints or `main.py`.")

# ---------------- BASIC MODE ----------------
else:
    # ---------------- Home ----------------
    if mode == "🏠 Home":
        st.subheader("Welcome to the Basic Dashboard")
        st.write("Use sidebar to choose actions: Quick Webcam checks, Uploads, or simple RTSP test.")
        c1, c2, c3 = st.columns(3)
        c1.markdown("<div class='card'>📷 Webcam Detection<br><small class='small-muted'>Live webcam checks</small></div>", unsafe_allow_html=True)
        c2.markdown("<div class='card'>🖼 Upload Image<br><small class='small-muted'>Quick detection</small></div>", unsafe_allow_html=True)
        c3.markdown("<div class='card'>🎥 Upload Video<br><small class='small-muted'>Batch analysis</small></div>", unsafe_allow_html=True)

    # ---------------- Webcam Detection ----------------
    elif mode == "📷 Webcam Detection":
        st.header("📷 Webcam Detection (Basic)")
        st.write("Live webcam preview that sends frames to backend periodically.")
        start = st.button("Start Webcam")
        stop = st.button("Stop Webcam")
        frame_placeholder = st.empty()
        info_placeholder = st.empty()

        if start:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Failed to open webcam.")
            else:
                fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
                info_placeholder.info("Webcam started.")
                try:
                    while True:
                        if stop:
                            info_placeholder.warning("Stopping webcam...")
                            break
                        ret, frame = cap.read()
                        if not ret:
                            st.warning("Frame capture failed.")
                            break
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(frame_rgb, use_container_width=True)
                        _, buf = cv2.imencode(".jpg", frame)
                        try:
                            resp = requests.post(f"{API_URL}/detect/?conf={conf_threshold}", files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")}, timeout=6)
                            if resp.status_code == 200:
                                data = resp.json()
                                dets = data.get("detections", [])
                                persons = sum(1 for d in dets if d.get("class_id")==0)
                                others = len(dets)-persons
                                info_placeholder.info(f"Detections: persons={persons}, other_objects={others}")
                        except Exception as e:
                            info_placeholder.error(f"Detect call failed: {e}")
                            break
                        time.sleep(0.2)
                except Exception as e:
                    st.exception(e)
                finally:
                    cap.release()
                    info_placeholder.info("Webcam stopped.")

    # ---------------- Upload Image ----------------
    elif mode == "🖼 Upload Image":
        st.header("🖼 Upload Image (Basic)")
        file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
        if file:
            st.image(file, caption="Uploaded Image")
            try:
                response = requests.post(f"{API_URL}/detect/?conf={conf_threshold}", files={"file": file.getvalue()}, timeout=20)
                if response.status_code == 200:
                    detections = response.json().get("detections", [])
                    st.subheader("Detections")
                    if detections:
                        for d in detections:
                            st.markdown(f"<div class='card'>✅ {d['class_name']} ({d['confidence']:.2f})</div>", unsafe_allow_html=True)
                    else:
                        st.info("No detections above threshold.")
                else:
                    st.error(f"Backend error {response.status_code}")
            except Exception as e:
                st.error(f"Detect call failed: {e}")

    # ---------------- Upload Video ----------------
    elif mode == "🎥 Upload Video":
        st.header("🎥 Upload Video (Basic)")
        file = st.file_uploader("Upload a video (MP4/AVI/MOV)", type=["mp4","avi","mov","mkv"])
        use_stream = st.checkbox("Use streaming analysis (show progress)", value=False)
        if file:
            st.write(f"Uploaded: {file.name} ({round(len(file.getvalue())/1e6,2)} MB)")
            analyze_btn = st.button("Analyze video")
            if analyze_btn:
                if use_stream:
                    # Fall back to batch when /analyze_stream is unavailable
                    st.warning("Streaming analysis not supported by backend. Falling back to batch analysis…")
                    with st.spinner("Sending for batch analysis..."):
                        try:
                            r = requests.post(
                                f"{API_URL}/analyze/",
                                files={"file": file.getvalue()},
                                params={"conf": conf_threshold, "max_det": max_detections},
                                timeout=600,
                            )
                        except Exception as e:
                            st.error(f"Send failed: {e}")
                            r = None
                        if r is not None and r.status_code == 200:
                            result = r.json()
                            events = result.get("events", [])
                            st.success(f"Detected {len(events)} events (batch)")
                        else:
                            if r is not None:
                                st.error(f"Backend returned status {r.status_code}")
                else:
                    with st.spinner("Sending for batch analysis..."):
                        try:
                            r = requests.post(
                                f"{API_URL}/analyze/",
                                files={"file": file.getvalue()},
                                params={"conf": conf_threshold, "max_det": max_detections},
                                timeout=600,
                            )
                        except Exception as e:
                            st.error(f"Send failed: {e}")
                            r = None
                        if r is not None and r.status_code == 200:
                            result = r.json()
                            events = result.get("events", [])
                            st.success(f"Detected {len(events)} events (batch)")
                        else:
                            if r is not None:
                                st.error(f"Backend returned status {r.status_code}")

    # ---------------- Live CCTV (Basic RTSP test) ----------------
    elif mode == "📡 Live CCTV":
        st.header("📡 Live CCTV (Basic)")
        rtsp_url = st.text_input("Enter RTSP URL (leave blank for webcam)", "")
        start_btn = st.button("Start Live Feed")
        if start_btn:
            url_to_open = rtsp_url.strip() if rtsp_url.strip() != "" else 0
            st.info("Opening feed — using OpenCV locally.")
            try:
                if isinstance(url_to_open, str) and url_to_open.startswith("rtsp"):
                    cap = cv2.VideoCapture(url_to_open, cv2.CAP_FFMPEG)
                    if not cap.isOpened():
                        # fallback
                        cap = cv2.VideoCapture(url_to_open)
                else:
                    cap = cv2.VideoCapture(url_to_open)
                if not cap.isOpened():
                    st.error("Failed to open stream. Check URL.")
                else:
                    frame_ph = st.empty()
                    status = st.empty()
                    status.info("Streaming... close tab to end.")
                    ret, frame = cap.read()
                    if ret:
                        frame_ph.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                    else:
                        st.error("No frame received.")
                    cap.release()
            except Exception as ex:
                st.error(f"Failed to open stream: {ex}")

# ---------------- Final note ----------------
st.markdown("---")
st.markdown("**Notes:**\n- The app expects a FastAPI backend with endpoints: `/health`, `/status`, `/detect/`, `/analyze/`, and `/events/files/{filename}` to serve saved clips. If your backend differs, send `main.py` or tell me the endpoints and I'll adapt the app.\n- For RTSP: if a stream fails to open, try the same URL in VLC first, verify port forwarding, credentials, and percent-encode special characters in username/password.\n- If you want I can also add an option to push settings to the backend (PATCH/POST to an API) — send your backend route and I'll wire it.")


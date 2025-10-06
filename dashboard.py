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
from pathlib import Path
from collections import deque

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Smart Surveillance Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- Custom CSS ----------------
st.markdown("""
    <style>
    body { background-color: #0E1117; color: white; font-family: 'Poppins', sans-serif; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1117, #1A1A2E);
        color: white;
        padding: 20px;
        border-right: 2px solid rgba(255,255,255,0.1);
    }

    section[data-testid="stSidebar"] div,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {
        color: #FFFFFF !important;
        font-weight: 500;
    }

    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
        color: #FF4B4B !important;
        font-weight: bold;
        text-align: center;
    }

    .stRadio div[role="radiogroup"] label {
        background: rgba(255, 255, 255, 0.05);
        padding: 8px 15px;
        border-radius: 10px;
        margin: 5px 0;
        transition: all 0.3s ease-in-out;
        cursor: pointer;
    }

    .stRadio div[role="radiogroup"] label[data-checked="true"] {
        background: rgba(255, 75, 75, 0.6);
        color: #FFFFFF !important;
        border: 1px solid #FF4B4B;
        font-weight: bold;
    }

    .header { text-align: center; padding: 20px; margin-bottom: 20px; }
    .header h1 { font-size: 40px; color: #FF4B4B; }
    .header h3 { font-size: 20px; color: #CCCCCC; }

    .card {
        padding: 20px; border-radius: 16px; margin: 15px; text-align: center;
        font-weight: bold; background: rgba(255, 255, 255, 0.05);
        box-shadow: 0px 4px 20px rgba(0, 0, 0, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.3s ease-in-out;
    }
    .card:hover { transform: scale(1.05); border: 1px solid #FF4B4B; box-shadow: 0px 6px 25px rgba(255, 75, 75, 0.7); cursor: pointer; }
    .theft { background: rgba(255, 75, 75, 0.2); border: 1px solid rgba(255, 75, 75, 0.6); }
    .gesture { background: rgba(255, 215, 0, 0.2); border: 1px solid rgba(255, 215, 0, 0.6); }
    .normal { background: rgba(40, 167, 69, 0.2); border: 1px solid rgba(40, 167, 69, 0.6); }

    /* advanced event styles */
    .fall { background: rgba(100, 100, 255, 0.12); border: 1px solid rgba(100,100,255,0.4); }
    .fight { background: rgba(255, 0, 90, 0.12); border: 1px solid rgba(255,0,90,0.4); }
    .left { background: rgba(255, 165, 0, 0.12); border: 1px solid rgba(255,165,0,0.4); }
    .crowd { background: rgba(128,0,128,0.12); border: 1px solid rgba(128,0,128,0.4); }
    .aggressive { background: rgba(200,0,0,0.12); border: 1px solid rgba(200,0,0,0.4); }

    /* clip gallery */
    .clip-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px; }
    .clip-card { background: rgba(255,255,255,0.03); padding: 8px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.06); }
    .clip-meta { font-size: 13px; color: #ddd; margin-top: 6px; }
    </style>
""", unsafe_allow_html=True)

# ---------------- Config ----------------
API_URL = "http://127.0.0.1:8000"
SAVE_DIR = "saved_sessions"
LOCAL_CLIP_DIR = "events"   # consistent with backend StaticFiles mount
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOCAL_CLIP_DIR, exist_ok=True)

# ---------------- Sidebar ----------------
st.sidebar.markdown("## 🔍 Navigation")
mode = st.sidebar.radio("Choose Mode", ["🏠 Home", "📷 Webcam Detection", "🖼 Upload Image", "🎥 Upload Video", "📡 Live CCTV"])

st.sidebar.markdown("---")
st.sidebar.markdown("## ⚙️ Settings")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25)

st.sidebar.markdown("---")
st.sidebar.info("✅ Backend Connected\n\n📅 " + time.strftime("%Y-%m-%d %H:%M:%S"))

# ---------------- Header ----------------
st.markdown("""
<div class="header">
    <h1>🚨 Smart Surveillance Dashboard</h1>
    <h3>AI-Powered Theft & Suspicious Behavior Detection</h3>
</div>
""", unsafe_allow_html=True)

# ---------------- Helpers ----------------
def get_local_clips():
    """Return sorted newest-first list of clip filenames in LOCAL_CLIP_DIR."""
    files = [f for f in os.listdir(LOCAL_CLIP_DIR) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
    files = sorted(files, key=lambda x: os.path.getmtime(os.path.join(LOCAL_CLIP_DIR, x)), reverse=True)
    return files

def remote_clip_url(filename: str) -> str:
    """URL to backend-served clip."""
    return f"{API_URL}/events/{filename}"

def download_and_save_remote_clip(clip_path: str) -> str:
    """Download clip from backend events/ and save to LOCAL_CLIP_DIR (if not exists)."""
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

# mapping event type -> style & friendly name (NEW: used to render advanced events)
EVENT_STYLE = {
    "hand_to_pocket_with_item": ("theft", "Theft / Pocketing"),
    "hand_to_pocket_fallback": ("theft", "Possible Pocketing (fallback)"),
    "put_item_in_bag": ("normal", "Put Item in Bag"),
    "aggressive_action": ("aggressive", "Aggressive Action"),
    "loitering_person": ("gesture", "Loitering"),
    "hands_up_surrender": ("gesture", "Hands Up / Surrender"),
    # additional advanced detections you mentioned
    "fall_down": ("fall", "Fall Detected"),
    "fighting_action": ("fight", "Fighting / Scuffle"),
    "object_left_behind": ("left", "Object Left Behind"),
    "crowd_density": ("crowd", "High Crowd Density"),
    "aggressive_action": ("aggressive", "Aggressive Action"),
}

# ---------------- Home ----------------
if mode == "🏠 Home":
    st.subheader("Welcome! Use the sidebar to begin.")
    st.write("This dashboard helps monitor real-time CCTV feeds and detect suspicious behavior using AI.")
    col1, col2, col3 = st.columns(3)
    col1.markdown("<div class='card'>📷 Webcam Detection<br><small>Live detection from your webcam</small></div>", unsafe_allow_html=True)
    col2.markdown("<div class='card'>🖼 Image Upload<br><small>Upload images for analysis</small></div>", unsafe_allow_html=True)
    col3.markdown("<div class='card'>🎥 Video Analysis<br><small>AI theft & gesture detection</small></div>", unsafe_allow_html=True)

# ---------------- Webcam Detection ----------------
elif mode == "📷 Webcam Detection":
    st.header("📷 Webcam Detection")
    st.write("Webcam detection active. When a person + object appears (confidence >= threshold), a short clip may be saved by backend.")
    start = st.button("Start Webcam")
    stop = st.button("Stop Webcam")

    frame_placeholder = st.empty()
    info_placeholder = st.empty()

    if start:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Failed to open webcam. Ensure no other app is using it.")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            info_placeholder.info("Webcam started. Close or click Stop to end.")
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
                    frame_placeholder.image(frame_rgb, use_column_width=True)

                    # Send at lower interval to reduce CPU & network
                    _, buf = cv2.imencode(".jpg", frame)
                    try:
                        resp = requests.post(f"{API_URL}/detect/?conf={conf_threshold}", files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")}, timeout=6)
                        if resp.status_code == 200:
                            data = resp.json()
                            dets = data.get("detections", [])
                            # show a short summary
                            persons = sum(1 for d in dets if d["class_id"] == 0)
                            others = len(dets) - persons
                            info_placeholder.info(f"Detections: persons={persons}, other_objects={others}")
                    except Exception as e:
                        info_placeholder.error(f"Detect call failed: {e}")
                        break

                    # small throttle
                    time.sleep(0.2)
            except Exception as e:
                st.exception(e)
            finally:
                cap.release()
                info_placeholder.info("Webcam stopped.")

elif mode == "📷 Live Detection":
    st.header("📷 Live Detection")
    st.write("Starts your local webcam and optionally sends frames to the backend when available.")
    start = st.button("Start Detection")
    stop = st.button("Stop Detection")

    frame_placeholder = st.empty()
    info_placeholder = st.empty()

    if start:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Failed to open webcam. Ensure no other app is using it.")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            info_placeholder.info("Live detection started. Close or click Stop to end.")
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
                    frame_placeholder.image(frame_rgb, use_column_width=True)

                    # Optional backend call; ignore failures if API is down
                    _, buf = cv2.imencode(".jpg", frame)
                    try:
                        requests.post(
                            f"{API_URL}/detect/?conf={conf_threshold}",
                            files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")},
                            timeout=6,
                        )
                    except Exception:
                        pass

                    time.sleep(0.2)
            except Exception as e:
                st.exception(e)
            finally:
                cap.release()
                info_placeholder.info("Webcam stopped.")

    # show saved clips quick view
    st.markdown("### Saved Clips (local)")
    clips = get_local_clips()
    if clips:
        for c in clips[:10]:
            cols = st.columns([6,1,1])
            cols[0].write(c)
            if cols[1].button(f"Open##{c}"):
                try:
                    st.video(os.path.join(LOCAL_CLIP_DIR, c))
                except:
                    st.markdown(f"[Open remote clip]({remote_clip_url(c)})")
            if cols[2].button(f"Delete##{c}"):
                deleted = delete_local_clip(c)
                if deleted:
                    st.success(f"Deleted {c}")
                    st.rerun()
                else:
                        st.error("Delete failed.")
            else:
                            st.info("No local saved clips found.")

# ---------------- Upload Image ----------------
elif mode == "🖼 Upload Image":
    st.header("🖼 Upload an image for object detection.")
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file:
        st.image(file, caption="Uploaded Image")
        try:
            response = requests.post(f"{API_URL}/detect/?conf={conf_threshold}", files={"file": file.getvalue()}, timeout=20)
            if response.status_code == 200:
                detections = response.json().get("detections", [])
                st.subheader("Detections")
                if detections:
                    for d in detections:
                        st.markdown(f"<div class='card normal'>✅ {d['class_name']} ({d['confidence']:.2f})</div>", unsafe_allow_html=True)
                else:
                    st.info("No detections above threshold.")
            else:
                st.error(f"Backend error {response.status_code}")
        except Exception as e:
            st.error(f"Detect call failed: {e}")

# ---------------- Upload Video ----------------
elif mode == "🎥 Upload Video":
    st.header("🎥 Upload Video for Analysis")
    file = st.file_uploader("Upload a video (MP4/AVI/MOV/MKV)", type=["mp4", "avi", "mov", "mkv"])
    # NEW: choose streaming vs batch
    use_stream = st.checkbox("Use streaming analysis (show progress)", value=False)
    if file:
        st.write(f"Uploaded: {file.name} ({round(len(file.getvalue()) / 1e6, 2)} MB)")
        analyze_btn = st.button("Analyze video")
        if analyze_btn:
            if use_stream:
                st.info("Starting streaming analysis — will show incremental progress.")
                progress_bar = st.progress(0.0)
                status_box = st.empty()
                events_accum = []
                try:
                    # stream endpoint returns JSON lines; iterate
                    r = requests.post(f"{API_URL}/analyze_stream/?conf={conf_threshold}", files={"file": file.getvalue()}, stream=True, timeout=600)
                except Exception as e:
                    st.error(f"Could not start streaming analysis: {e}")
                    r = None

                if r is not None and r.status_code == 200:
                    try:
                        for line in r.iter_lines(decode_unicode=True):
                            if not line:
                                continue
                            try:
                                obj = json.loads(line)
                            except Exception:
                                # ignore parse errors
                                continue
                            # streaming updates: {"frame":..., "progress":..., "events": [...]}
                            if obj.get("status") == "done":
                                status_box.success("Analysis finished")
                                # last events maybe in obj["events"]
                                events_accum.extend(obj.get("events", []))
                                break
                            prog = obj.get("progress", 0.0)
                            progress_bar.progress(min(max(prog, 0.0), 1.0))
                            frame_no = obj.get("frame", None)
                            eves = obj.get("events", [])
                            if eves:
                                # show them live
                                for ev in eves:
                                    events_accum.append(ev)
                                    etype = ev.get("type", "unknown")
                                    frame_no = ev.get("frame", "")
                                    style_key, friendly = EVENT_STYLE.get(etype, ("gesture", etype))
                                    status_box.markdown(f"<div class='card {style_key}'>🔔 <b>{friendly}</b> — frame {frame_no} — <small>{etype}</small></div>", unsafe_allow_html=True)
                        # final display summary
                        if events_accum:
                            df = pd.DataFrame(events_accum)
                            st.success(f"✅ {len(events_accum)} events detected (stream)")
                            st.subheader("📊 Event Summary")
                            st.write(df["type"].value_counts())
                            fig = px.scatter(df, x="frame", y="type", color="type", size=[10]*len(df), title="Event Timeline (stream)")
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("No suspicious activity detected (stream).")
                    except Exception as e:
                        st.error(f"Streaming iterate failed: {e}")
                else:
                    if r is not None:
                        st.error(f"Backend returned status {r.status_code} for streaming endpoint.")
            else:
                # Old batch analyze (keeps behavior but we extended display)
                with st.spinner("Sending video to backend for analysis (may take time)..."):
                    try:
                        r = requests.post(f"{API_URL}/analyze/?conf={conf_threshold}", files={"file": file.getvalue()}, timeout=600)
                    except requests.exceptions.ReadTimeout:
                        st.error("Backend timed out (analysis took too long).")
                        r = None
                    except Exception as e:
                        st.error(f"Send failed: {e}")
                        r = None

                    if r is not None and r.status_code == 200:
                        result = r.json()
                        events = result.get("events", [])
                        if events:
                            df = pd.DataFrame(events)
                            st.success(f"✅ {len(events)} events detected")
                            for _, e in df.iterrows():
                                etype = e.get("type", "")
                                frame_no = e.get("frame", "")
                                clip = e.get("clip", "")
                                # render with friendly names + styles when available
                                style_key, friendly = EVENT_STYLE.get(etype, ("gesture", etype))
                                # theft/pocket still treated as theft visually
                                st.markdown(f"<div class='card {style_key}'>🚨 {friendly} — frame {frame_no} — <small>{etype}</small></div>", unsafe_allow_html=True)

                                # remote clip actions
                                if clip:
                                    filename = os.path.basename(clip)
                                    col1, col2 = st.columns([1,1])
                                    if col1.button(f"Download & Save {filename}"):
                                        try:
                                            saved = download_and_save_remote_clip(clip)
                                            st.success(f"Saved clip to {saved}")
                                        except Exception as ex:
                                            st.error(f"Download failed: {ex}")
                                    if col2.button(f"Open remote {filename}"):
                                        st.markdown(f"[Open remote clip]({remote_clip_url(filename)})")
                            st.subheader("📊 Event Summary")
                            st.write(df["type"].value_counts())
                            fig = px.scatter(df, x="frame", y="type", color="type", size=[10]*len(df), title="Event Timeline")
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

    # Load saved analyses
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

    # Clear saved analysis JSONs
    if st.button("🗑 Clear saved analysis JSONs"):
        for fname in os.listdir(SAVE_DIR):
            if fname.endswith(".json"):
                os.remove(os.path.join(SAVE_DIR, fname))
        st.success("Cleared saved analysis JSONs")
        st.rerun()

    # ---------- NEW: Latest Clips Gallery (playable thumbnails) ----------
    st.markdown("### 🎬 Latest Event Clips")
    col_refresh, col_cleanup = st.columns([1,1])
    if col_refresh.button("🔄 Refresh Clips"):
        st.rerun()
    keep = st.number_input("Keep latest (manual cleanup threshold)", min_value=1, max_value=100, value=10, step=1)
    if col_cleanup.button("🧹 Cleanup old clips (manual)"):
        removed = cleanup_old_clips(keep_last=keep)
        st.success(f"Removed {removed} old clips")
        st.rerun()

    clips = get_local_clips()
    if clips:
        # show grid of up to 'keep' newest clips
        show = clips[:keep]
        st.markdown("<div class='clip-grid'>", unsafe_allow_html=True)
        for c in show:
            clip_path = os.path.join(LOCAL_CLIP_DIR, c)
            st.markdown("<div class='clip-card'>", unsafe_allow_html=True)
            st.markdown(f"**{c}**")
            # playable remote link first (lighter) — if remote reachable use remote url
            try:
                # Use remote streaming URL so click doesn't read heavy local file unnecessarily
                remote_url = remote_clip_url(c)
                st.video(remote_url)
            except Exception:
                # fallback to local playback
                try:
                    st.video(clip_path)
                except:
                    st.write("Preview not available")
            # actions
            cols = st.columns([1,1,1])
            if cols[0].button(f"Open##{c}"):
                try:
                    st.video(clip_path)
                except:
                    st.markdown(f"[Open remote clip]({remote_clip_url(c)})")
            if cols[1].button(f"Download##{c}"):
                # provide link to remote URL
                st.markdown(f"[Download remote clip]({remote_clip_url(c)})")
            if cols[2].button(f"Delete##{c}"):
                if delete_local_clip(c):
                    st.success(f"Deleted {c}")
                    st.rerun()
                else:
                    st.error("Delete failed")
            st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("No event clips found in events/")

# ---------------- Live CCTV ----------------
elif mode == "📡 Live CCTV":
    st.header("📡 Live CCTV Feed with Alerts")
    rtsp_url = st.text_input("Enter RTSP URL (leave blank for webcam)", "")
    start_btn = st.button("Start Live Feed")
    if start_btn:
        url_to_open = rtsp_url.strip() if rtsp_url.strip() != "" else 0
        st.info("Opening feed — note: for RTSP the dashboard will attempt to open the stream locally (OpenCV).")
        try:
            cap = cv2.VideoCapture(url_to_open)
            if not cap.isOpened():
                st.error("Failed to open the RTSP stream or webcam. Check URL and camera availability.")
            else:
                frame_ph = st.empty()
                status = st.empty()
                status.info("Streaming... press Stop in the sidebar or close the tab to end.")
                ret, frame = cap.read()
                if ret:
                    frame_ph.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)
                else:
                    st.error("No frame received.")
                cap.release()
        except Exception as ex:
            st.error(f"Failed to open stream: {ex}")

# End of file

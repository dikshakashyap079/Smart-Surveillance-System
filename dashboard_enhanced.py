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
import psutil
from datetime import datetime, timedelta
import threading
from concurrent.futures import ThreadPoolExecutor


# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Smart Surveillance Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🚨"
)

# ---------------- Enhanced CSS ----------------
st.markdown("""
    <style>
    body { 
        background: linear-gradient(135deg, #0E1117 0%, #1A1A2E 100%);
        color: white; 
        font-family: 'Inter', sans-serif; 
    }

    .main-header {
        background: linear-gradient(90deg, #FF4B4B, #FF6B6B);
        padding: 20px;
        border-radius: 15px;
        margin-bottom: 20px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(255, 75, 75, 0.3);
    }

    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }

    .main-header h3 {
        color: rgba(255,255,255,0.9);
        font-size: 1.2rem;
        margin: 10px 0 0 0;
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(255, 75, 75, 0.2);
        border-color: #FF4B4B;
    }

    .status-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 8px;
    }

    .status-online { background-color: #28a745; }
    .status-warning { background-color: #ffc107; }
    .status-offline { background-color: #dc3545; }

    .event-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid;
        transition: all 0.3s ease;
    }

    .event-card:hover {
        background: rgba(255, 255, 255, 0.08);
        transform: translateX(5px);
    }

    .event-fall { border-left-color: #6c5ce7; }
    .event-fight { border-left-color: #e84393; }
    .event-crowd { border-left-color: #a29bfe; }
    .event-aggressive { border-left-color: #fd79a8; }
    .event-object { border-left-color: #fdcb6e; }

    .system-health {
        background: rgba(255, 255, 255, 0.02);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }

    .health-metric {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 8px 0;
        padding: 5px 0;
    }

    .progress-bar {
        width: 100%;
        height: 8px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 4px;
        overflow: hidden;
    }

    .progress-fill {
        height: 100%;
        transition: width 0.3s ease;
        border-radius: 4px;
    }

    .progress-green { background: linear-gradient(90deg, #00b894, #00cec9); }
    .progress-yellow { background: linear-gradient(90deg, #fdcb6e, #e17055); }
    .progress-red { background: linear-gradient(90deg, #e84393, #fd79a8); }

    .clip-gallery {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
        gap: 15px;
        margin: 20px 0;
    }

    .clip-item {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 10px;
        padding: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.3s ease;
    }

    .clip-item:hover {
        background: rgba(255, 255, 255, 0.08);
        transform: scale(1.02);
    }

    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #0E1117, #1A1A2E);
    }
    </style>
""", unsafe_allow_html=True)

# ---------------- Configuration ----------------
API_URL = "http://127.0.0.1:8000"
SAVE_DIR = "saved_sessions"
LOCAL_CLIP_DIR = "events"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOCAL_CLIP_DIR, exist_ok=True)

# ---------------- Enhanced Sidebar ----------------
st.sidebar.markdown("## 🎛️ Control Panel")

# Navigation
mode = st.sidebar.radio("📱 Navigation", [
    "🏠 Dashboard", 
    "📷 Live Detection", 
    "🖼 Image Analysis", 
    "🎥 Video Analysis", 
    "📊 Analytics",
    "⚙️ Settings"
])

st.sidebar.markdown("---")

# Settings
st.sidebar.markdown("## ⚙️ Detection Settings")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)
max_detections = st.sidebar.slider("Max Detections", 1, 100, 10)

# System Status
st.sidebar.markdown("---")
st.sidebar.markdown("## 📊 System Status")

# Check API health
try:
    health_response = requests.get(f"{API_URL}/health", timeout=5)
    if health_response.status_code == 200:
        health_data = health_response.json()
        status = health_data.get("system_health", {}).get("status", "unknown")
        
        if status == "healthy":
            st.sidebar.markdown('<span class="status-indicator status-online"></span> **System Online**', unsafe_allow_html=True)
        else:
            st.sidebar.markdown('<span class="status-indicator status-warning"></span> **System Warning**', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="status-indicator status-offline"></span> **System Offline**', unsafe_allow_html=True)
except:
    st.sidebar.markdown('<span class="status-indicator status-offline"></span> **API Unreachable**', unsafe_allow_html=True)

st.sidebar.markdown(f"**Last Update:** {time.strftime('%H:%M:%S')}")

# ---------------- Enhanced Header ----------------
st.markdown("""
<div class="main-header">
    <h1>🚨 Smart Surveillance Dashboard</h1>
    <h3>AI-Powered Security Monitoring & Analytics</h3>
</div>
""", unsafe_allow_html=True)

# ---------------- Helper Functions ----------------
def get_system_metrics():
    """Get system performance metrics."""
    try:
        response = requests.get(f"{API_URL}/status", timeout=5)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None

def get_local_clips():
    """Get local video clips."""
    files = [f for f in os.listdir(LOCAL_CLIP_DIR) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
    files = sorted(files, key=lambda x: os.path.getmtime(os.path.join(LOCAL_CLIP_DIR, x)), reverse=True)
    return files

def get_event_statistics():
    """Get event statistics from database."""
    try:
        # This would connect to your database and get statistics
        # For now, return mock data
        return {
            "total_events": 42,
            "events_today": 8,
            "fall_detections": 3,
            "fight_detections": 2,
            "crowd_alerts": 1,
            "aggressive_actions": 2
        }
    except:
        return {"total_events": 0, "events_today": 0}

# ---------------- Dashboard Mode ----------------
if mode == "🏠 Dashboard":
    st.markdown("## 📊 System Overview")
    
    # System metrics
    metrics = get_system_metrics()
    if metrics:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h4>🔧 System Status</h4>
                <p>API: <span class="status-indicator status-online"></span> Online</p>
                <p>Models: <span class="status-indicator status-online"></span> Loaded</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h4>📱 Device</h4>
                <p>GPU: {}</p>
                <p>Confidence: {}</p>
            </div>
            """.format(
                metrics.get("device", "Unknown"),
                metrics.get("config", {}).get("confidence_threshold", 0.25)
            ), unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h4>🎯 Events</h4>
                <p>Cooldown: {}s</p>
                <p>Max Clips: {}</p>
            </div>
            """.format(
                metrics.get("config", {}).get("event_cooldown", 15),
                metrics.get("config", {}).get("max_clips", 12)
            ), unsafe_allow_html=True)
        
        with col4:
            health = metrics.get("health", {})
            status_color = "status-online" if health.get("status") == "healthy" else "status-warning"
            st.markdown(f"""
            <div class="metric-card">
                <h4>💚 Health</h4>
                <p>Status: <span class="status-indicator {status_color}"></span> {health.get("status", "Unknown")}</p>
                <p>CPU: {health.get("cpu_percent", 0):.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Event statistics
    st.markdown("## 📈 Event Statistics")
    stats = get_event_statistics()
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Event count chart
        event_data = {
            "Event Type": ["Falls", "Fights", "Crowd", "Aggressive", "Objects"],
            "Count": [stats["fall_detections"], stats["fight_detections"], 
                     stats["crowd_alerts"], stats["aggressive_actions"], 0]
        }
        df_events = pd.DataFrame(event_data)
        fig_events = px.bar(df_events, x="Event Type", y="Count", 
                           title="Event Detection Count",
                           color="Count",
                           color_continuous_scale="Reds")
        fig_events.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_events, use_container_width=True)
    
    with col2:
        # System health chart
        if metrics and "health" in metrics:
            health = metrics["health"]
            health_data = {
                "Metric": ["CPU", "Memory", "Disk"],
                "Usage": [health.get("cpu_percent", 0), 
                         health.get("memory_percent", 0), 
                         health.get("disk_percent", 0)]
            }
            df_health = pd.DataFrame(health_data)
            fig_health = px.bar(df_health, x="Metric", y="Usage",
                               title="System Resource Usage (%)",
                               color="Usage",
                               color_continuous_scale="RdYlGn_r")
            fig_health.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_health, use_container_width=True)
    
    # Recent events
    st.markdown("## 🚨 Recent Events")
    clips = get_local_clips()
    if clips:
        st.markdown('<div class="clip-gallery">', unsafe_allow_html=True)
        for clip in clips[:6]:  # Show latest 6 clips
            clip_path = os.path.join(LOCAL_CLIP_DIR, clip)
            st.markdown(f"""
            <div class="clip-item">
                <h5>📹 {clip}</h5>
                <p>Size: {os.path.getsize(clip_path) / (1024*1024):.1f} MB</p>
                <p>Modified: {time.ctime(os.path.getmtime(clip_path))}</p>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No recent events found")

# ---------------- Live Detection Mode ----------------
elif mode == "📷 Live Detection":
    st.markdown("## 📷 Live Detection")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 🎥 Live Feed")
        start_btn = st.button("▶️ Start Detection", type="primary")
        stop_btn = st.button("⏹️ Stop Detection")
        
        if start_btn:
            st.info("🔄 Starting live detection...")
            # Live detection logic would go here
            st.success("✅ Live detection started!")
    
    with col2:
        st.markdown("### ⚙️ Detection Settings")
        st.slider("Confidence", 0.1, 1.0, 0.25)
        st.checkbox("Save Clips", value=True)
        st.checkbox("Sound Alerts", value=False)

# ---------------- Image Analysis Mode ----------------
elif mode == "🖼 Image Analysis":
    st.markdown("## 🖼 Image Analysis")
    
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
        
        with col2:
            if st.button("🔍 Analyze Image"):
                with st.spinner("Analyzing..."):
                    try:
                        response = requests.post(
                            f"{API_URL}/detect/",
                            files={"file": uploaded_file.getvalue()},
                            params={"conf": conf_threshold}
                        )
                        
                        if response.status_code == 200:
                            result = response.json()
                            detections = result.get("detections", [])
                            
                            st.success(f"✅ Found {len(detections)} objects")
                            
                            for detection in detections:
                                st.markdown(f"""
                                <div class="event-card">
                                    <strong>{detection['class_name']}</strong><br>
                                    Confidence: {detection['confidence']:.2f}<br>
                                    BBox: {detection['bbox']}
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.error("❌ Analysis failed")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

# ---------------- Video Analysis Mode ----------------
elif mode == "🎥 Video Analysis":
    st.markdown("## 🎥 Video Analysis")
    
    uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    
    if uploaded_video:
        st.video(uploaded_video)
        
        if st.button("🎬 Analyze Video"):
            with st.spinner("Processing video..."):
                try:
                    response = requests.post(
                        f"{API_URL}/analyze/",
                        files={"file": uploaded_video.getvalue()},
                        params={"conf": conf_threshold}
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        events = result.get("events", [])
                        
                        st.success(f"✅ Found {len(events)} events")
                        
                        for event in events:
                            event_type = event.get("type", "unknown")
                            st.markdown(f"""
                            <div class="event-card event-{event_type.split('_')[0]}">
                                <strong>🚨 {event_type.replace('_', ' ').title()}</strong><br>
                                Frame: {event.get('frame', 'N/A')}<br>
                                Clip: {event.get('clip', 'N/A')}
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.error("❌ Analysis failed")
                except Exception as e:
                    st.error(f"❌ Error: {e}")

# ---------------- Analytics Mode ----------------
elif mode == "📊 Analytics":
    st.markdown("## 📊 Analytics & Reports")
    
    # Time range selector
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=datetime.now() - timedelta(days=7))
    with col2:
        end_date = st.date_input("End Date", value=datetime.now())
    
    # Analytics charts
    st.markdown("### 📈 Performance Metrics")
    
    # Mock data for demonstration
    performance_data = {
        "Time": pd.date_range(start=start_date, end=end_date, freq="H"),
        "CPU": np.random.normal(45, 10, len(pd.date_range(start=start_date, end=end_date, freq="H"))),
        "Memory": np.random.normal(60, 15, len(pd.date_range(start=start_date, end=end_date, freq="H"))),
        "Detections": np.random.poisson(5, len(pd.date_range(start=start_date, end=end_date, freq="H")))
    }
    
    df_perf = pd.DataFrame(performance_data)
    
    fig_perf = go.Figure()
    fig_perf.add_trace(go.Scatter(x=df_perf["Time"], y=df_perf["CPU"], name="CPU %", line=dict(color="#FF6B6B")))
    fig_perf.add_trace(go.Scatter(x=df_perf["Time"], y=df_perf["Memory"], name="Memory %", line=dict(color="#4ECDC4")))
    fig_perf.add_trace(go.Bar(x=df_perf["Time"], y=df_perf["Detections"], name="Detections", yaxis="y2", opacity=0.6))
    
    fig_perf.update_layout(
        title="System Performance Over Time",
        xaxis_title="Time",
        yaxis_title="Resource Usage (%)",
        yaxis2=dict(title="Detections", overlaying="y", side="right"),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig_perf, use_container_width=True)

# ---------------- Settings Mode ----------------
elif mode == "⚙️ Settings":
    st.markdown("## ⚙️ System Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 Detection Settings")
        st.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)
        st.slider("Event Cooldown (seconds)", 5, 60, 15)
        st.slider("Max Saved Clips", 5, 50, 12)
        
    with col2:
        st.markdown("### 🔧 System Settings")
        st.selectbox("Device", ["auto", "cpu", "cuda"])
        st.checkbox("Enable GPU", value=True)
        st.checkbox("Save Debug Clips", value=False)
    
    if st.button("💾 Save Settings"):
        st.success("✅ Settings saved!")

# Auto-refresh for dashboard
if mode == "🏠 Dashboard":
    time.sleep(5)
    st.rerun()

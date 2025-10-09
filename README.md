# AI-Powered Smart Surveillance System

An intelligent surveillance system that uses computer vision and AI to detect suspicious activities like theft, loitering, fighting, and other security threats in real-time.

## 🚀 Features

### Core Detection Capabilities
- **Theft Detection**: Detects hand-to-pocket and put-item-in-bag gestures
- **Suspicious Behavior**: Identifies loitering, fighting, and unusual activities
- **Object Monitoring**: Detects objects left behind or removed from shelves
- **Fall Detection**: Monitors for people falling or collapsing
- **Multi-Object Tracking**: Uses ByteTrack for stable ID assignment and temporal reasoning

### Smart Features
- **Event-Only Recording**: Saves video clips ONLY when suspicious activity is detected
- **Real-time Alerts**: Pop-up notifications for 5 seconds when suspicious events occur
- **Zone-Based Detection**: Define specific areas (shelves, exits) for targeted monitoring
- **CCTV Integration**: Connect to live camera feeds via RTSP
- **Responsive Dashboard**: Persistent data that survives page refreshes

### Technical Features
- **Pose Estimation**: Advanced body gesture recognition
- **Multi-Object Tracking**: Stable tracking across frames
- **Real-time Processing**: Fast inference with YOLOv8
- **RESTful API**: FastAPI backend with comprehensive endpoints
- **Modern UI**: Streamlit dashboard with intuitive controls

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- Webcam or CCTV camera
- Windows/Linux/macOS

### Setup
1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd MyProject
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   # or
   source .venv/bin/activate  # Linux/macOS
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download YOLO models** (first run will auto-download)
   - YOLOv8n.pt (object detection)
   - YOLOv8n-pose.pt (pose estimation)

## 🚀 Quick Start

### Option 1: Start Everything (Recommended)
```bash
# Windows
start_system.bat

# Linux/macOS
python start_system.py
```

### Option 2: Start Components Separately
```bash
# Terminal 1: Start Backend API
start_backend.bat  # Windows
# or
uvicorn main:app --host 127.00.1 --port 8001  # Linux/macOS

# Terminal 2: Start Dashboard
start_dashboard.bat  # Windows
# or
streamlit run dashboard_enhanced.py  # Linux/macOS
```

### Access the System
- **Dashboard**: http://localhost:8501
- **API Documentation**: http://localhost:8001/docs
- **API Health**: http://localhost:8001/health

## 📱 Usage

### Dashboard Features

1. **Live Detection**
   - Upload video files or use webcam
   - Real-time object detection and tracking
   - Automatic suspicious event detection

2. **Live CCTV**
   - Connect to IP cameras via RTSP
   - Configure camera settings
   - Monitor multiple camera feeds

3. **Event Management**
   - View saved suspicious activity clips
   - Download and analyze events
   - Clean up old recordings

4. **Settings & Configuration**
   - Adjust detection confidence thresholds
   - Configure zones for targeted monitoring
   - System performance monitoring

### API Endpoints

- `POST /detect/` - Analyze images/videos for objects and poses
- `POST /analyze/` - Advanced suspicious activity analysis
- `GET /events/list` - List all saved event clips
- `GET /events/files/{filename}` - Download event clips
- `GET /zones` - Get configured detection zones
- `POST /zones` - Update detection zones
- `GET /cctv/stream-url` - Get CCTV stream configuration

## ⚙️ Configuration

### CCTV Setup
Edit `config.py` to configure your camera:
```python
CCTV_CONFIG = {
    "ip": "192.168.1.140",
    "port": "80",
    "path": "/main.html",
    "username": "",
    "password": ""
}
```

### Detection Zones
Define areas of interest in `config.py`:
```python
ZONES = {
    "shelf_1": {"x1": 100, "y1": 100, "x2": 300, "y2": 200},
    "exit_door": {"x1": 400, "y1": 50, "x2": 500, "y2": 300}
}
```

### Event Types
Configure which events trigger recording:
```python
SAVE_EVENT_TYPES = [
    "theft_suspected",
    "hand_to_pocket", 
    "put_item_in_bag",
    "loitering_person",
    "fighting",
    "fall_down",
    "object_left_behind"
]
```

## 🔧 Advanced Features

### Multi-Object Tracking
- Uses ByteTrack algorithm for stable ID assignment
- Tracks objects across frames for temporal analysis
- Enables sophisticated theft detection rules

### Zone-Based Detection
- Define specific areas for targeted monitoring
- Implement custom rules per zone
- Detect item removal from shelves + nearby pocketing

### Pose-Based Gesture Recognition
- Hand-to-pocket detection using pose estimation
- Put-item-in-bag gesture recognition
- Advanced body language analysis

## 📊 System Requirements

### Minimum
- CPU: Intel i5 or AMD Ryzen 5
- RAM: 8GB
- Storage: 10GB free space
- GPU: Optional (CUDA-compatible for faster inference)

### Recommended
- CPU: Intel i7 or AMD Ryzen 7
- RAM: 16GB
- Storage: 50GB free space
- GPU: NVIDIA GTX 1060 or better

## 🐛 Troubleshooting

### Common Issues

1. **Camera not working**
   - Check camera permissions
   - Verify camera is not used by other applications
   - Test with different camera indices (0, 1, 2...)

2. **CCTV connection failed**
   - Verify IP address and port
   - Check network connectivity
   - Test with VLC or other media players

3. **Low detection accuracy**
   - Adjust confidence threshold in settings
   - Ensure good lighting conditions
   - Check camera positioning and focus

4. **Performance issues**
   - Reduce video resolution
   - Lower detection confidence
   - Use GPU acceleration if available

### Logs and Debugging
- Check `logs/surveillance.log` for detailed logs
- Use debug mode in dashboard for troubleshooting
- Monitor system resources in dashboard

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for object detection
- [ByteTrack](https://github.com/ifzhang/ByteTrack) for multi-object tracking
- [OpenCV](https://opencv.org/) for computer vision
- [FastAPI](https://fastapi.tiangolo.com/) for the backend API
- [Streamlit](https://streamlit.io/) for the dashboard UI

## 📞 Support

For support, email your-email@example.com or create an issue in the repository.

---

**⚠️ Important**: This system is for security and surveillance purposes. Ensure compliance with local privacy laws and regulations when deploying in production environments.
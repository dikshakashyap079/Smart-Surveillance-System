"""
Configuration Management for Smart Surveillance System
Centralized configuration for all system settings.
"""

import os
from typing import Dict, Any, Optional
from pathlib import Path

class Config:
    """Centralized configuration management."""
    
    # API Configuration
    API_VERSION = "1.0.0"
    HOST = "127.0.0.1"
    PORT = 8000
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    
    # Model Configuration
    MODEL_PATH = "yolov8n.pt"
    POSE_MODEL_PATH = "yolov8n-pose.pt"
    CONFIDENCE_THRESHOLD = 0.25
    IOU_THRESHOLD = 0.45
    MAX_DETECTIONS = 1000
    
    # Device Configuration
    DEVICE = "auto"  # auto, cpu, cuda
    HALF_PRECISION = True
    
    # Event Detection Settings
    EVENT_COOLDOWN_SECONDS = 15
    MAX_SAVED_CLIPS = 12
    PRE_CLIP_SECONDS = 2.0
    POST_CLIP_SECONDS = 2.0
    # Only these event types are allowed to trigger clip saving (strict mode)
    # Only these event types will save clips (tightened to avoid normal activity)
    SAVE_EVENT_TYPES = [
        "theft_suspected",
        # Temporarily disable gesture event until trained to reduce false positives
        # "hand_to_pocket_with_item",
        "put_item_in_bag",
        "loitering_person",
        "fighting_action",
        "fall_down",
        # deliberately excluding: aggressive_action, crowd_density, object_left_behind
    ]
    
    # Motion Detection Thresholds
    MOTION_THRESHOLD_FIGHT = 22.0
    MOTION_THRESHOLD_AGGRESSIVE = 35.0
    CROWD_DENSITY_THRESHOLD = 4
    FALL_DETECTION_RATIO = 0.7
    # Additional gesture/theft heuristics (used by custom detectors)
    LOITER_MOTION_MAX = 8.0  # mean absdiff below this considered low motion
    LOITER_MIN_FRAMES = 75   # ~5s at 15 fps
    HAND_TO_POCKET_DIST_RATIO = 0.2  # wrist-hip distance < ratio * bbox_diag
    HAND_TO_BAG_DIST_RATIO = 0.2     # wrist-bag distance < ratio * bbox_diag
    
    # File Paths
    EVENTS_DIR = "events"
    SAVED_SESSIONS_DIR = "saved_sessions"
    DATABASE_PATH = "events.db"
    
    # Zones (rectangles) for shelves/exits, in pixel coords by default
    # rect: [x1, y1, x2, y2]
    ZONES = {
        # example placeholders; adjust via /zones API
        # "shelf_A": {"type": "shelf", "rect": [100, 150, 380, 420]},
        # "exit_1": {"type": "exit", "rect": [10, 10, 200, 120]},
    }
    ZONES_NORMALIZED = False  # set True if coords are 0..1 relative to frame size
    
    # Dashboard Configuration
    DASHBOARD_TITLE = "Smart Surveillance Dashboard"
    DASHBOARD_THEME = "dark"
    
    # Performance Settings
    MAX_FRAME_SIZE = 640
    FPS_LIMIT = 30
    BUFFER_SIZE = 6
    
    # Tracking (Phase 4)
    # Tracker type and config are used by Ultralytics .track API
    TRACKING_ENABLED_DEFAULT = True
    TRACKER_TYPE = "bytetrack"  # bytetrack|botsort (ultralytics built-ins)
    TRACKER_CONFIG_PATH = "bytetrack.yaml"  # use package-provided defaults if present
    TRACK_LOITER_MIN_SECONDS = 5  # per-ID loitering minimum duration (approx, depends on FPS)
    
    # Logging Configuration
    LOG_LEVEL = "INFO"
    LOG_FILE = "surveillance.log"
    MAX_LOG_SIZE = 10 * 1024 * 1024  # 10MB
    LOG_BACKUP_COUNT = 5
    
    @classmethod
    def load_from_env(cls) -> Dict[str, Any]:
        """Load configuration from environment variables."""
        return {
            "API_VERSION": os.getenv("API_VERSION", cls.API_VERSION),
            "HOST": os.getenv("HOST", cls.HOST),
            "PORT": int(os.getenv("PORT", cls.PORT)),
            "DEBUG": os.getenv("DEBUG", "false").lower() == "true",
            "MODEL_PATH": os.getenv("MODEL_PATH", cls.MODEL_PATH),
            "CONFIDENCE_THRESHOLD": float(os.getenv("CONFIDENCE_THRESHOLD", cls.CONFIDENCE_THRESHOLD)),
            "DEVICE": os.getenv("DEVICE", cls.DEVICE),
            "EVENT_COOLDOWN_SECONDS": int(os.getenv("EVENT_COOLDOWN_SECONDS", cls.EVENT_COOLDOWN_SECONDS)),
            "MAX_SAVED_CLIPS": int(os.getenv("MAX_SAVED_CLIPS", cls.MAX_SAVED_CLIPS)),
        }
    
    @classmethod
    def get_model_config(cls) -> Dict[str, Any]:
        """Get model-specific configuration."""
        return {
            "model": cls.MODEL_PATH,
            "pose_model": cls.POSE_MODEL_PATH,
            "device": cls.DEVICE,
            "conf": cls.CONFIDENCE_THRESHOLD,
            "iou": cls.IOU_THRESHOLD,
            "max_det": cls.MAX_DETECTIONS,
            "half": cls.HALF_PRECISION,
            "imgsz": cls.MAX_FRAME_SIZE
        }
    
    @classmethod
    def get_event_config(cls) -> Dict[str, Any]:
        """Get event detection configuration."""
        return {
            "cooldown_seconds": cls.EVENT_COOLDOWN_SECONDS,
            "max_clips": cls.MAX_SAVED_CLIPS,
            "pre_clip_seconds": cls.PRE_CLIP_SECONDS,
            "post_clip_seconds": cls.POST_CLIP_SECONDS,
            "motion_threshold_fight": cls.MOTION_THRESHOLD_FIGHT,
            "motion_threshold_aggressive": cls.MOTION_THRESHOLD_AGGRESSIVE,
            "crowd_threshold": cls.CROWD_DENSITY_THRESHOLD,
            "fall_ratio": cls.FALL_DETECTION_RATIO
        }
    
    @classmethod
    def get_tracker_config(cls) -> Dict[str, Any]:
        """Tracker configuration for Ultralytics tracking."""
        return {
            "enabled": cls.TRACKING_ENABLED_DEFAULT,
            "type": cls.TRACKER_TYPE,
            "config_path": cls.TRACKER_CONFIG_PATH,
            "loiter_min_seconds": cls.TRACK_LOITER_MIN_SECONDS,
        }
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories."""
        directories = [
            cls.EVENTS_DIR,
            cls.SAVED_SESSIONS_DIR,
            "logs",
            "temp"
        ]
        
        for directory in directories:
            Path(directory).mkdir(exist_ok=True)
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate configuration settings."""
        # Check if model files exist
        if not Path(cls.MODEL_PATH).exists():
            print(f"⚠️  Warning: Model file not found: {cls.MODEL_PATH}")
            return False
        
        if not Path(cls.POSE_MODEL_PATH).exists():
            print(f"⚠️  Warning: Pose model file not found: {cls.POSE_MODEL_PATH}")
            return False
        
        # Validate thresholds
        if not 0 <= cls.CONFIDENCE_THRESHOLD <= 1:
            print(f"❌ Invalid confidence threshold: {cls.CONFIDENCE_THRESHOLD}")
            return False
        
        if cls.EVENT_COOLDOWN_SECONDS < 0:
            print(f"❌ Invalid cooldown seconds: {cls.EVENT_COOLDOWN_SECONDS}")
            return False
        
        print("✅ Configuration validation passed")
        return True

# Global config instance
config = Config()

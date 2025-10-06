"""
Advanced Logging System for Smart Surveillance
Provides structured logging with rotation and monitoring.
"""

import logging
import logging.handlers
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import json

class SurveillanceLogger:
    """Advanced logging system for surveillance application."""
    
    def __init__(self, name: str = "surveillance", log_level: str = "INFO"):
        self.name = name
        self.log_level = getattr(logging, log_level.upper())
        self.logger = self._setup_logger()
        
    def _setup_logger(self) -> logging.Logger:
        """Setup logger with file and console handlers."""
        logger = logging.getLogger(self.name)
        logger.setLevel(self.log_level)
        
        # Clear existing handlers
        logger.handlers.clear()
        
        # Create logs directory
        Path("logs").mkdir(exist_ok=True)
        
        # File handler with rotation
        file_handler = logging.handlers.RotatingFileHandler(
            "logs/surveillance.log",
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        file_handler.setLevel(self.log_level)
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Add handlers
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def info(self, message: str, **kwargs):
        """Log info message with optional context."""
        self._log_with_context(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message with optional context."""
        self._log_with_context(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message with optional context."""
        self._log_with_context(logging.ERROR, message, **kwargs)
    
    def debug(self, message: str, **kwargs):
        """Log debug message with optional context."""
        self._log_with_context(logging.DEBUG, message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message with optional context."""
        self._log_with_context(logging.CRITICAL, message, **kwargs)
    
    def _log_with_context(self, level: int, message: str, **kwargs):
        """Log message with additional context."""
        if kwargs:
            context = json.dumps(kwargs, default=str)
            message = f"{message} | Context: {context}"
        
        self.logger.log(level, message)
    
    def log_event(self, event_type: str, frame: int, clip_path: str, confidence: float = None):
        """Log surveillance event with structured data."""
        event_data = {
            "event_type": event_type,
            "frame": frame,
            "clip_path": clip_path,
            "timestamp": datetime.now().isoformat(),
            "confidence": confidence
        }
        self.info(f"Surveillance Event: {event_type}", **event_data)
    
    def log_detection(self, detections: list, processing_time: float):
        """Log detection results with performance metrics."""
        detection_data = {
            "detection_count": len(detections),
            "processing_time_ms": processing_time * 1000,
            "detections": detections
        }
        self.info("Detection Results", **detection_data)
    
    def log_performance(self, operation: str, duration: float, **metrics):
        """Log performance metrics."""
        perf_data = {
            "operation": operation,
            "duration_ms": duration * 1000,
            **metrics
        }
        self.info(f"Performance: {operation}", **perf_data)
    
    def log_system_health(self, **health_metrics):
        """Log system health metrics."""
        self.info("System Health Check", **health_metrics)
    
    def log_model_loading(self, model_name: str, device: str, load_time: float):
        """Log model loading information."""
        model_data = {
            "model_name": model_name,
            "device": device,
            "load_time_ms": load_time * 1000
        }
        self.info(f"Model Loaded: {model_name}", **model_data)
    
    def log_api_request(self, endpoint: str, method: str, status_code: int, duration: float):
        """Log API request information."""
        request_data = {
            "endpoint": endpoint,
            "method": method,
            "status_code": status_code,
            "duration_ms": duration * 1000
        }
        self.info(f"API Request: {method} {endpoint}", **request_data)

# Global logger instance
logger = SurveillanceLogger()

# Convenience functions
def log_info(message: str, **kwargs):
    """Log info message."""
    logger.info(message, **kwargs)

def log_warning(message: str, **kwargs):
    """Log warning message."""
    logger.warning(message, **kwargs)

def log_error(message: str, **kwargs):
    """Log error message."""
    logger.error(message, **kwargs)

def log_debug(message: str, **kwargs):
    """Log debug message."""
    logger.debug(message, **kwargs)

def log_event(event_type: str, frame: int, clip_path: str, confidence: float = None):
    """Log surveillance event."""
    logger.log_event(event_type, frame, clip_path, confidence)

def log_detection(detections: list, processing_time: float):
    """Log detection results."""
    logger.log_detection(detections, processing_time)

def log_performance(operation: str, duration: float, **metrics):
    """Log performance metrics."""
    logger.log_performance(operation, duration, **metrics)

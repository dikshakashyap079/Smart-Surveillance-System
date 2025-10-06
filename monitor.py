"""
System Monitoring and Health Checks
Monitors system performance, model status, and resource usage.
"""

import psutil
import time
import torch
import cv2
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import threading
from collections import deque
import json
from pathlib import Path

class SystemMonitor:
    """System monitoring and health check system."""
    
    def __init__(self, check_interval: int = 30):
        self.check_interval = check_interval
        self.monitoring = False
        self.monitor_thread = None
        self.health_history = deque(maxlen=100)
        self.performance_history = deque(maxlen=50)
        
    def start_monitoring(self):
        """Start background monitoring."""
        if not self.monitoring:
            self.monitoring = True
            self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.monitor_thread.start()
            print("🔍 System monitoring started")
    
    def stop_monitoring(self):
        """Stop background monitoring."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        print("🛑 System monitoring stopped")
    
    def _monitor_loop(self):
        """Background monitoring loop."""
        while self.monitoring:
            try:
                health_data = self.get_system_health()
                self.health_history.append(health_data)
                
                # Check for issues
                self._check_health_alerts(health_data)
                
                time.sleep(self.check_interval)
            except Exception as e:
                print(f"❌ Monitoring error: {e}")
                time.sleep(5)
    
    def get_system_health(self) -> Dict[str, Any]:
        """Get comprehensive system health data."""
        timestamp = datetime.now().isoformat()
        
        # CPU and Memory
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        # GPU (if available)
        gpu_info = self._get_gpu_info()
        
        # Model status
        model_status = self._get_model_status()
        
        # File system
        events_dir_size = self._get_directory_size("events")
        logs_dir_size = self._get_directory_size("logs")
        
        health_data = {
            "timestamp": timestamp,
            "cpu_percent": cpu_percent,
            "memory": {
                "total": memory.total,
                "available": memory.available,
                "percent": memory.percent,
                "used": memory.used
            },
            "disk": {
                "total": disk.total,
                "used": disk.used,
                "free": disk.free,
                "percent": disk.percent
            },
            "gpu": gpu_info,
            "model_status": model_status,
            "storage": {
                "events_dir_mb": events_dir_size,
                "logs_dir_mb": logs_dir_size
            }
        }
        
        return health_data
    
    def _get_gpu_info(self) -> Dict[str, Any]:
        """Get GPU information if available."""
        gpu_info = {"available": False}
        
        try:
            if torch.cuda.is_available():
                gpu_info = {
                    "available": True,
                    "device_count": torch.cuda.device_count(),
                    "current_device": torch.cuda.current_device(),
                    "device_name": torch.cuda.get_device_name(0),
                    "memory_allocated": torch.cuda.memory_allocated(0),
                    "memory_reserved": torch.cuda.memory_reserved(0),
                    "memory_total": torch.cuda.get_device_properties(0).total_memory
                }
        except Exception as e:
            gpu_info["error"] = str(e)
        
        return gpu_info
    
    def _get_model_status(self) -> Dict[str, Any]:
        """Get model loading and status information."""
        model_status = {
            "yolo_loaded": False,
            "pose_loaded": False,
            "device": "unknown"
        }
        
        try:
            # Check if models are loaded (this would need to be passed from main)
            # For now, return basic status
            model_status["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception as e:
            model_status["error"] = str(e)
        
        return model_status
    
    def _get_directory_size(self, directory: str) -> float:
        """Get directory size in MB."""
        try:
            if Path(directory).exists():
                total_size = sum(f.stat().st_size for f in Path(directory).rglob('*') if f.is_file())
                return total_size / (1024 * 1024)  # Convert to MB
        except Exception:
            pass
        return 0.0
    
    def _check_health_alerts(self, health_data: Dict[str, Any]):
        """Check for health issues and generate alerts."""
        alerts = []
        
        # CPU usage alert
        if health_data["cpu_percent"] > 90:
            alerts.append(f"High CPU usage: {health_data['cpu_percent']:.1f}%")
        
        # Memory usage alert
        if health_data["memory"]["percent"] > 90:
            alerts.append(f"High memory usage: {health_data['memory']['percent']:.1f}%")
        
        # Disk usage alert
        if health_data["disk"]["percent"] > 90:
            alerts.append(f"High disk usage: {health_data['disk']['percent']:.1f}%")
        
        # GPU memory alert
        if health_data["gpu"]["available"]:
            gpu_memory_percent = (health_data["gpu"]["memory_allocated"] / 
                                health_data["gpu"]["memory_total"]) * 100
            if gpu_memory_percent > 90:
                alerts.append(f"High GPU memory usage: {gpu_memory_percent:.1f}%")
        
        # Storage alerts
        if health_data["storage"]["events_dir_mb"] > 1000:  # 1GB
            alerts.append(f"Large events directory: {health_data['storage']['events_dir_mb']:.1f}MB")
        
        if alerts:
            print(f"⚠️  Health Alerts: {'; '.join(alerts)}")
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics."""
        if not self.health_history:
            return {}
        
        latest = self.health_history[-1]
        
        # Calculate averages over last 10 checks
        recent_checks = list(self.health_history)[-10:]
        
        avg_cpu = sum(h["cpu_percent"] for h in recent_checks) / len(recent_checks)
        avg_memory = sum(h["memory"]["percent"] for h in recent_checks) / len(recent_checks)
        
        return {
            "current": latest,
            "averages": {
                "cpu_percent": avg_cpu,
                "memory_percent": avg_memory
            },
            "history_count": len(self.health_history)
        }
    
    def get_health_summary(self) -> Dict[str, Any]:
        """Get health summary for dashboard."""
        if not self.health_history:
            return {"status": "no_data"}
        
        latest = self.health_history[-1]
        
        # Determine overall health status
        status = "healthy"
        issues = []
        
        if latest["cpu_percent"] > 80:
            status = "warning"
            issues.append("High CPU usage")
        
        if latest["memory"]["percent"] > 80:
            status = "warning"
            issues.append("High memory usage")
        
        if latest["disk"]["percent"] > 85:
            status = "critical"
            issues.append("Low disk space")
        
        return {
            "status": status,
            "issues": issues,
            "timestamp": latest["timestamp"],
            "cpu_percent": latest["cpu_percent"],
            "memory_percent": latest["memory"]["percent"],
            "disk_percent": latest["disk"]["percent"],
            "gpu_available": latest["gpu"]["available"]
        }
    
    def export_health_data(self, filename: str = None) -> str:
        """Export health data to JSON file."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"health_export_{timestamp}.json"
        
        export_data = {
            "export_timestamp": datetime.now().isoformat(),
            "health_history": list(self.health_history),
            "performance_history": list(self.performance_history),
            "summary": self.get_health_summary()
        }
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        return filename

# Global monitor instance
monitor = SystemMonitor()

def start_monitoring():
    """Start system monitoring."""
    monitor.start_monitoring()

def stop_monitoring():
    """Stop system monitoring."""
    monitor.stop_monitoring()

def get_health_summary():
    """Get current health summary."""
    return monitor.get_health_summary()

def get_performance_metrics():
    """Get performance metrics."""
    return monitor.get_performance_metrics()

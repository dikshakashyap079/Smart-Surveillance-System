#!/usr/bin/env python3
"""
Smart Surveillance System Startup Script
Launches both API and Dashboard with proper configuration.
"""

import subprocess
import sys
import time
import os
import signal
import threading
from pathlib import Path

class SurveillanceSystem:
    def __init__(self):
        self.api_process = None
        self.dashboard_process = None
        self.running = False
        
    def check_dependencies(self):
        """Check if all required dependencies are installed."""
        print("Checking dependencies...")
        
        required_packages = [
            ("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("ultralytics", "ultralytics"), 
            ("opencv-python", "cv2"), ("numpy", "numpy"), ("streamlit", "streamlit"), 
            ("pandas", "pandas"), ("plotly", "plotly"), ("torch", "torch"), ("psutil", "psutil")
        ]
        
        missing = []
        for package_name, import_name in required_packages:
            try:
                __import__(import_name)
                print(f"[OK] {package_name}")
            except ImportError:
                print(f"[FAIL] {package_name}")
                missing.append(package_name)
        
        if missing:
            print(f"\n[ERROR] Missing packages: {', '.join(missing)}")
            print("Install them with: pip install -r requirements.txt")
            return False
        
        print("[SUCCESS] All dependencies satisfied!")
        return True
    
    def check_models(self):
        """Check if model files exist."""
        print("\nChecking model files...")
        
        models = ["yolov8n.pt", "yolov8n-pose.pt"]
        missing_models = []
        
        for model in models:
            if Path(model).exists():
                print(f"[OK] {model}")
            else:
                print(f"[MISSING] {model}")
                missing_models.append(model)
        
        if missing_models:
            print(f"\n[WARNING] Missing models: {', '.join(missing_models)}")
            print("Models will be downloaded automatically on first run.")
        
        return True
    
    def start_api(self):
        """Start the FastAPI backend."""
        print("\nStarting API server...")
        try:
            self.api_process = subprocess.Popen([
                sys.executable, "-m", "uvicorn", 
                "main:app", 
                "--host", "127.0.0.1", 
                "--port", "8000",
                "--reload"
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Wait a moment for startup
            time.sleep(3)
            
            if self.api_process.poll() is None:
                print("[SUCCESS] API server started successfully!")
                return True
            else:
                print("[ERROR] API server failed to start")
                return False
                
        except Exception as e:
            print(f"[ERROR] Failed to start API: {e}")
            return False
    
    def start_dashboard(self):
        """Start the Streamlit dashboard."""
        print("\nStarting dashboard...")
        try:
            # Use enhanced dashboard if available, otherwise fallback to original
            dashboard_file = "dashboard_enhanced.py" if Path("dashboard_enhanced.py").exists() else "dashboard.py"
            
            self.dashboard_process = subprocess.Popen([
                sys.executable, "-m", "streamlit", "run", dashboard_file,
                "--server.port", "8501",
                "--server.address", "127.0.0.1"
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Wait a moment for startup
            time.sleep(3)
            
            if self.dashboard_process.poll() is None:
                print("[SUCCESS] Dashboard started successfully!")
                return True
            else:
                print("[ERROR] Dashboard failed to start")
                return False
                
        except Exception as e:
            print(f"[ERROR] Failed to start dashboard: {e}")
            return False
    
    def monitor_processes(self):
        """Monitor running processes."""
        while self.running:
            try:
                # Check API process
                if self.api_process and self.api_process.poll() is not None:
                    print("[ERROR] API process stopped unexpectedly")
                    break
                
                # Check dashboard process
                if self.dashboard_process and self.dashboard_process.poll() is not None:
                    print("[ERROR] Dashboard process stopped unexpectedly")
                    break
                
                time.sleep(5)
                
            except KeyboardInterrupt:
                break
    
    def stop_system(self):
        """Stop all processes."""
        print("\nStopping surveillance system...")
        self.running = False
        
        if self.api_process:
            self.api_process.terminate()
            print("[SUCCESS] API server stopped")
        
        if self.dashboard_process:
            self.dashboard_process.terminate()
            print("[SUCCESS] Dashboard stopped")
    
    def run(self):
        """Run the complete surveillance system."""
        print("Smart Surveillance System Startup")
        print("=" * 50)
        
        # Check dependencies
        if not self.check_dependencies():
            return False
        
        # Check models
        self.check_models()
        
        # Start API
        if not self.start_api():
            return False
        
        # Start dashboard
        if not self.start_dashboard():
            self.stop_system()
            return False
        
        # System is running
        self.running = True
        
        print("\nSurveillance system is running!")
        print("=" * 50)
        print("API Server: http://127.0.0.1:8000")
        print("Dashboard: http://127.0.0.1:8501")
        print("API Docs: http://127.0.0.1:8000/docs")
        print("\nPress Ctrl+C to stop the system")
        print("=" * 50)
        
        try:
            # Monitor processes
            self.monitor_processes()
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            self.stop_system()
        
        return True

def main():
    """Main function."""
    system = SurveillanceSystem()
    
    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        print("\n🛑 Received interrupt signal")
        system.stop_system()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    # Run the system
    success = system.run()
    
    if success:
        print("[SUCCESS] System shutdown complete")
    else:
        print("[ERROR] System startup failed")
        sys.exit(1)

if __name__ == "__main__":
    main()

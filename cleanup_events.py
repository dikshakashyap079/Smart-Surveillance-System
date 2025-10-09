#!/usr/bin/env python3
"""
Event Clips Cleanup Script
Automatically cleans up old event clips to free disk space
"""

import os
import glob
from pathlib import Path
from datetime import datetime, timedelta

def cleanup_events(events_dir="events", keep_latest=3, older_than_days=None):
    """
    Clean up event clips
    
    Args:
        events_dir (str): Directory containing event clips
        keep_latest (int): Number of latest clips to keep
        older_than_days (int): Remove clips older than this many days (optional)
    """
    
    if not os.path.exists(events_dir):
        print(f"ERROR: Events directory '{events_dir}' not found")
        return
    
    # Get all video files
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
    all_files = []
    
    for ext in video_extensions:
        all_files.extend(glob.glob(os.path.join(events_dir, ext)))
    
    if not all_files:
        print("SUCCESS: No event clips found to clean up")
        return
    
    # Sort by modification time (newest first)
    all_files.sort(key=os.path.getmtime, reverse=True)
    
    print(f"Found {len(all_files)} event clips")
    
    # Calculate total size before cleanup
    total_size_before = sum(os.path.getsize(f) for f in all_files) / (1024*1024)  # MB
    print(f"Total size before cleanup: {total_size_before:.2f} MB")
    
    files_to_remove = []
    
    # Strategy 1: Keep only the latest N files
    if keep_latest and len(all_files) > keep_latest:
        files_to_remove.extend(all_files[keep_latest:])
        print(f"Will remove {len(files_to_remove)} oldest clips (keeping latest {keep_latest})")
    
    # Strategy 2: Remove files older than X days
    if older_than_days:
        cutoff_date = datetime.now() - timedelta(days=older_than_days)
        old_files = [f for f in all_files if datetime.fromtimestamp(os.path.getmtime(f)) < cutoff_date]
        files_to_remove.extend(old_files)
        print(f"Will remove {len(old_files)} clips older than {older_than_days} days")
    
    # Remove duplicates
    files_to_remove = list(set(files_to_remove))
    
    if not files_to_remove:
        print("SUCCESS: No files need to be removed")
        return
    
    # Remove files
    removed_count = 0
    removed_size = 0
    
    for file_path in files_to_remove:
        try:
            file_size = os.path.getsize(file_path) / (1024*1024)  # MB
            os.remove(file_path)
            removed_count += 1
            removed_size += file_size
            print(f"Removed: {os.path.basename(file_path)} ({file_size:.2f} MB)")
        except Exception as e:
            print(f"ERROR: Failed to remove {file_path}: {e}")
    
    # Calculate final size
    remaining_files = [f for f in all_files if f not in files_to_remove]
    total_size_after = sum(os.path.getsize(f) for f in remaining_files) / (1024*1024)  # MB
    
    print(f"\nCleanup Summary:")
    print(f"   Files removed: {removed_count}")
    print(f"   Space freed: {removed_size:.2f} MB")
    print(f"   Remaining files: {len(remaining_files)}")
    print(f"   Final size: {total_size_after:.2f} MB")
    print(f"   Space saved: {total_size_before - total_size_after:.2f} MB")

def main():
    """Main cleanup function with configurable options"""
    
    print("Event Clips Cleanup Script")
    print("=" * 40)
    
    # Configuration
    EVENTS_DIR = "events"
    KEEP_LATEST = 3  # Keep only the 3 most recent clips
    OLDER_THAN_DAYS = 7  # Remove clips older than 7 days
    
    cleanup_events(
        events_dir=EVENTS_DIR,
        keep_latest=KEEP_LATEST,
        older_than_days=OLDER_THAN_DAYS
    )
    
    print("\nSUCCESS: Cleanup completed!")

if __name__ == "__main__":
    main()

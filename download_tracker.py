"""Track download progress for the UI."""

import os
import time
import threading
import uuid
from pathlib import Path

from config import MODELS_DIR

# Active downloads: id -> {status, progress, total, speed, filename, error}
active_downloads = {}
_lock = threading.Lock()


def start_download(download_fn, download_id=None):
    """Start a download in a background thread. Returns download_id."""
    if download_id is None:
        download_id = uuid.uuid4().hex[:8]

    with _lock:
        active_downloads[download_id] = {
            "status": "starting",
            "progress": 0,
            "total": 0,
            "speed": 0,
            "filename": "",
            "error": None,
        }

    def run():
        try:
            with _lock:
                active_downloads[download_id]["status"] = "downloading"
            result = download_fn()
            with _lock:
                active_downloads[download_id]["status"] = "done"
                active_downloads[download_id]["progress"] = active_downloads[download_id].get("total", 100)
                if result:
                    active_downloads[download_id]["filename"] = str(result)
        except Exception as e:
            with _lock:
                active_downloads[download_id]["status"] = "error"
                active_downloads[download_id]["error"] = str(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return download_id


def get_status(download_id):
    """Get current download status."""
    with _lock:
        return active_downloads.get(download_id, {"status": "not_found"}).copy()


def monitor_directory_progress(download_id, target_dir, expected_size=None):
    """Monitor a directory for growing files and update progress.
    Run this in a background thread alongside the download."""

    def monitor():
        last_size = 0
        last_time = time.time()

        while True:
            with _lock:
                status = active_downloads.get(download_id, {}).get("status")
            if status in ("done", "error", "not_found"):
                break

            # Calculate current total size of target dir
            current_size = 0
            target = Path(target_dir)
            if target.exists():
                if target.is_file():
                    current_size = target.stat().st_size
                else:
                    for f in target.rglob("*"):
                        if f.is_file():
                            current_size += f.stat().st_size

            now = time.time()
            elapsed = now - last_time
            if elapsed > 0:
                speed = (current_size - last_size) / elapsed
            else:
                speed = 0

            with _lock:
                if download_id in active_downloads:
                    active_downloads[download_id]["progress"] = current_size
                    active_downloads[download_id]["speed"] = speed
                    if expected_size:
                        active_downloads[download_id]["total"] = expected_size

            last_size = current_size
            last_time = now
            time.sleep(1)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()


def cleanup_old(max_age=300):
    """Remove finished downloads older than max_age seconds."""
    with _lock:
        to_remove = []
        for did, info in active_downloads.items():
            if info["status"] in ("done", "error"):
                to_remove.append(did)
        for did in to_remove:
            del active_downloads[did]

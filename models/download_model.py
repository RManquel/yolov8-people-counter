#!/usr/bin/env python3
"""
download_model.py
Downloads YOLOv8n weights from Ultralytics if not already present.
Run once on Jetson before first launch.

Usage:
    python download_model.py
    python download_model.py --model yolov8s.pt   # larger/more accurate
"""

import argparse
import os
from pathlib import Path


def download(model_name: str = "yolov8n.pt"):
    dest = Path("models") / model_name
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        print(f"[✓] Model already present: {dest}")
        return

    print(f"[↓] Downloading {model_name} via Ultralytics...")
    from ultralytics import YOLO
    model = YOLO(model_name)
    # Move from current dir to models/
    src = Path(model_name)
    if src.exists() and src != dest:
        src.rename(dest)
    print(f"[✓] Saved to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n.pt",
                        help="YOLOv8 variant (yolov8n/s/m/l/x.pt)")
    args = parser.parse_args()
    download(args.model)

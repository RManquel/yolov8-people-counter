"""
main.py
Entry point for the People Counter system on NVIDIA Jetson Orin NX.
Orchestrates: VideoStream → Detector → Tracker → Counter → AlertManager → Overlay → Display
"""

import argparse
import logging
import logging.handlers
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml

# Project modules
from src.detector import PersonDetector
from src.tracker import ObjectTracker, TrackedObject
from src.counter import LineCounter
from src.alert_manager import AlertManager
from src.video_stream import VideoStream
from utils.gpu_utils import get_device, check_fp16_support, set_cuda_optimizations, log_memory_usage


# ──────────────────────────────────────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────────────────────────────────────

def setup_logging(cfg: dict) -> logging.Logger:
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    log_file = log_cfg.get("log_file", "logs/people_counter.log")

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    handlers = [logging.StreamHandler(sys.stdout)]
    handlers.append(
        logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=log_cfg.get("max_bytes", 10_485_760),
            backupCount=log_cfg.get("backup_count", 5),
        )
    )
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )
    return logging.getLogger("main")


# ──────────────────────────────────────────────────────────────────────────────
# Config loader
# ──────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ──────────────────────────────────────────────────────────────────────────────
# Overlay rendering
# ──────────────────────────────────────────────────────────────────────────────

def draw_overlay(
    frame: np.ndarray,
    tracked: List[TrackedObject],
    counter: LineCounter,
    alert: AlertManager,
    fps: float,
    cfg: dict,
) -> np.ndarray:
    """Render bounding boxes, IDs, counters, FPS, and alert status onto frame."""
    ov = cfg.get("overlay", {})
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = ov.get("font_scale", 0.7)
    thickness = ov.get("thickness", 2)

    overlay_color = alert.overlay_color  # BGR tuple
    line_color = tuple(ov.get("line_color", [255, 255, 0]))
    line_thickness = ov.get("line_thickness", 3)

    # ── Virtual counting line ─────────────────────────────────────────────────
    p1, p2 = counter.get_line_endpoints()
    cv2.line(frame, p1, p2, line_color, line_thickness)

    # ── Bounding boxes + IDs ──────────────────────────────────────────────────
    if ov.get("show_boxes", True):
        for obj in tracked:
            x1, y1, x2, y2 = obj.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), overlay_color, thickness)
            if ov.get("show_ids", True):
                label = f"ID:{obj.track_id} {obj.confidence:.2f}"
                (tw, th), _ = cv2.getTextSize(label, font, font_scale * 0.8, 1)
                cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), overlay_color, -1)
                cv2.putText(
                    frame, label, (x1 + 2, y1 - 4),
                    font, font_scale * 0.8, (0, 0, 0), 1, cv2.LINE_AA
                )

    # ── Stats panel (top-left) ────────────────────────────────────────────────
    panel_x, panel_y = 10, 30
    line_h = 30
    stats = [
        (f"IN:  {counter.count_in}", overlay_color),
        (f"OUT: {counter.count_out}", overlay_color),
        (f"NET: {counter.net_count}", overlay_color),
        (f"FPS: {fps:.1f}" if ov.get("show_fps", True) else "", (200, 200, 200)),
        (alert.status_text, alert.overlay_color),
    ]
    for i, (text, color) in enumerate(stats):
        if not text:
            continue
        y = panel_y + i * line_h
        # Shadow for readability
        cv2.putText(frame, text, (panel_x + 1, y + 1), font, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, text, (panel_x, y), font, font_scale, color, thickness, cv2.LINE_AA)

    # ── Alert banner ──────────────────────────────────────────────────────────
    if alert.is_active:
        h, w = frame.shape[:2]
        banner_text = f"⚠ ALERTA: CUPO MAXIMO ALCANZADO  (NET={counter.net_count})"
        (bw, bh), _ = cv2.getTextSize(banner_text, font, 0.8, 2)
        bx = (w - bw) // 2
        by = h - 40
        # Semi-transparent red banner
        overlay_copy = frame.copy()
        cv2.rectangle(overlay_copy, (bx - 10, by - bh - 8), (bx + bw + 10, by + 8),
                      (0, 0, 200), -1)
        cv2.addWeighted(overlay_copy, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, banner_text, (bx, by), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    return frame


# ──────────────────────────────────────────────────────────────────────────────
# FPS tracker
# ──────────────────────────────────────────────────────────────────────────────

class FPSMeter:
    """Exponential moving average FPS meter."""
    def __init__(self, alpha: float = 0.05):
        self._alpha = alpha
        self._fps = 0.0
        self._last_time = time.monotonic()

    def tick(self) -> float:
        now = time.monotonic()
        instant = 1.0 / max(now - self._last_time, 1e-9)
        self._fps = self._alpha * instant + (1 - self._alpha) * self._fps
        self._last_time = now
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def run(cfg: dict, logger: logging.Logger, show_window: bool = True):
    """Main processing loop."""
    import torch

    # ── GPU setup ─────────────────────────────────────────────────────────────
    device = get_device()
    fp16_ok = check_fp16_support(device)
    set_cuda_optimizations()
    use_fp16 = cfg["model"].get("use_fp16", True) and fp16_ok

    # ── Video stream ──────────────────────────────────────────────────────────
    v_cfg = cfg.get("video", {})
    source = v_cfg.get("source", 0)
    # Convert string "0" to int for camera index
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass  # Keep as string (file path / RTSP)

    stream = VideoStream(
        source=source,
        width=v_cfg.get("width", 1280),
        height=v_cfg.get("height", 720),
        fps=v_cfg.get("fps", 30),
    ).start()

    # Wait for first frame
    logger.info("[Main] Waiting for first frame...")
    for _ in range(100):
        ok, frame = stream.read()
        if ok:
            break
        time.sleep(0.05)
    else:
        logger.error("[Main] No frame received after 5s. Check video source.")
        stream.stop()
        return

    frame_h, frame_w = frame.shape[:2]
    logger.info(f"[Main] Frame size: {frame_w}x{frame_h}")

    # ── Component init ────────────────────────────────────────────────────────
    m_cfg = cfg.get("model", {})
    detector = PersonDetector(
        model_path=m_cfg.get("path", "models/yolov8n.pt"),
        confidence=m_cfg.get("confidence_threshold", 0.45),
        iou=m_cfg.get("iou_threshold", 0.50),
        device=device,
        use_fp16=use_fp16,
    )
    tracker = ObjectTracker(cfg)
    counter = LineCounter(cfg, frame_width=frame_w, frame_height=frame_h)
    alert_manager = AlertManager(cfg)
    fps_meter = FPSMeter()

    # ── Window setup ──────────────────────────────────────────────────────────
    window_name = "People Counter | Jetson Orin NX"
    if show_window:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, frame_w, frame_h)

    logger.info("[Main] Starting main loop. Press 'q' to quit.")
    frame_number = 0
    memory_log_interval = 300  # Log GPU memory every N frames

    try:
        while True:
            ok, frame = stream.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            # ── Inference ─────────────────────────────────────────────────────
            detections = detector.detect(frame)
            det_array = detector.to_tracker_format(detections)

            # ── Tracking ──────────────────────────────────────────────────────
            tracked = tracker.update(det_array, (frame_h, frame_w))

            # ── Counting ──────────────────────────────────────────────────────
            events = counter.update(tracked, frame_number)

            # ── Alert evaluation ──────────────────────────────────────────────
            alert_manager.evaluate(counter.net_count)

            # ── FPS ───────────────────────────────────────────────────────────
            fps = fps_meter.tick()

            # ── Overlay ───────────────────────────────────────────────────────
            frame = draw_overlay(frame, tracked, counter, alert_manager, fps, cfg)

            # ── Display ───────────────────────────────────────────────────────
            if show_window:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logger.info("[Main] Quit key pressed.")
                    break
                elif key == ord("r"):
                    logger.info("[Main] Reset triggered by user.")
                    counter.reset()
                    tracker._tracker.reset()

            frame_number += 1

            # Periodic GPU memory log
            if frame_number % memory_log_interval == 0:
                log_memory_usage()

    except KeyboardInterrupt:
        logger.info("[Main] KeyboardInterrupt received.")

    finally:
        stream.stop()
        if show_window:
            cv2.destroyAllWindows()
        logger.info(
            f"[Main] Session ended | "
            f"Frames: {frame_number} | "
            f"IN: {counter.count_in} | OUT: {counter.count_out} | NET: {counter.net_count}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Bidirectional People Counter for NVIDIA Jetson Orin NX"
    )
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml",
        help="Path to config YAML file"
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Override video source (camera index, RTSP URL, or file path)"
    )
    parser.add_argument(
        "--no-window", action="store_true",
        help="Disable display window (headless mode)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # CLI override for video source
    if args.source is not None:
        cfg["video"]["source"] = args.source

    logger = setup_logging(cfg)
    logger.info("=" * 60)
    logger.info("People Counter — NVIDIA Jetson Orin NX")
    logger.info(f"Config: {args.config}")
    logger.info("=" * 60)

    run(cfg, logger, show_window=not args.no_window)


if __name__ == "__main__":
    main()

"""
detector.py
YOLOv8 person detector with CUDA/FP16 acceleration for Jetson Orin NX.
Filters strictly to COCO class 0 (person) only.
"""

import logging
from typing import List, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

# COCO class index for person
PERSON_CLASS_ID = 0


class Detection:
    """Lightweight container for a single detection result."""
    __slots__ = ("bbox", "confidence", "class_id")

    def __init__(self, bbox: Tuple[int, int, int, int], confidence: float, class_id: int):
        # bbox format: (x1, y1, x2, y2) in pixel coordinates
        self.bbox = bbox
        self.confidence = confidence
        self.class_id = class_id

    def __repr__(self) -> str:
        return f"Detection(bbox={self.bbox}, conf={self.confidence:.2f})"


class PersonDetector:
    """
    YOLOv8 inference wrapper.
    - Runs on CUDA device
    - FP16 half precision support
    - Filters to person class only
    - Stateless: thread-safe for single-thread use
    """

    def __init__(self, model_path: str, confidence: float = 0.45,
                 iou: float = 0.50, device: torch.device = None,
                 use_fp16: bool = True):
        """
        Args:
            model_path: Path to YOLOv8 .pt weights file.
            confidence: Minimum detection confidence threshold.
            iou: NMS IoU threshold.
            device: torch.device to run on.
            use_fp16: Enable half-precision inference on GPU.
        """
        from ultralytics import YOLO  # deferred import for cold-start speed

        self.confidence = confidence
        self.iou = iou
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = use_fp16 and self.device.type == "cuda"

        logger.info(f"[Detector] Loading YOLOv8 from: {model_path}")
        self.model = YOLO(model_path)
        self.model.to(self.device)

        if self.use_fp16:
            self.model.model.half()
            logger.info("[Detector] FP16 half-precision enabled.")

        # Warm-up pass to initialize CUDA kernels (avoids first-frame latency spike)
        self._warmup()
        logger.info(f"[Detector] Ready | device={self.device} | conf={confidence} | iou={iou}")

    def _warmup(self, iterations: int = 3):
        """Run dummy inference to warm up CUDA context and cuDNN auto-tuner."""
        logger.info("[Detector] Running warm-up inference passes...")
        dummy = torch.zeros((1, 3, 640, 640), device=self.device)
        if self.use_fp16:
            dummy = dummy.half()
        for _ in range(iterations):
            with torch.no_grad():
                self.model.model(dummy)
        torch.cuda.synchronize() if self.device.type == "cuda" else None
        logger.info("[Detector] Warm-up complete.")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single BGR frame.

        Args:
            frame: numpy array (H, W, 3) BGR from OpenCV.

        Returns:
            List of Detection objects filtered to persons only.
        """
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            half=self.use_fp16,
            verbose=False,
            stream=False,
        )

        detections: List[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            # Move to CPU for numpy conversion (minimal overhead, single frame)
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy().astype(float)
            cls_ids = boxes.cls.cpu().numpy().astype(int)

            for bbox, conf, cls_id in zip(xyxy, confs, cls_ids):
                if cls_id != PERSON_CLASS_ID:
                    continue
                detections.append(
                    Detection(
                        bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                        confidence=float(conf),
                        class_id=int(cls_id),
                    )
                )

        return detections

    def to_tracker_format(self, detections: List[Detection]) -> np.ndarray:
        """
        Convert Detection list to numpy array for tracker input.
        Format: [[x1, y1, x2, y2, confidence], ...]
        """
        if not detections:
            return np.empty((0, 5), dtype=np.float32)
        return np.array(
            [[*d.bbox, d.confidence] for d in detections],
            dtype=np.float32
        )

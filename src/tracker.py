"""
tracker.py
ByteTrack-based multi-object tracker for persistent person ID assignment.
Falls back to SORT if ByteTrack is unavailable.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    """Represents a single tracked person with a persistent ID."""
    track_id: int
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2)
    confidence: float
    age: int = 1                       # Frames tracked
    # Center point history for crossing detection
    center_history: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)


class ByteTrackWrapper:
    """
    Wrapper around ultralytics ByteTrack (included in ultralytics package).
    Uses the built-in tracker from YOLOv8 when using model.track().
    This wrapper provides a clean interface independent of tracker internals.
    """

    def __init__(self, track_thresh: float = 0.50, track_buffer: int = 30,
                 match_thresh: float = 0.80, max_age: int = 30, min_hits: int = 3):
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self._tracker = None
        self._init_tracker()

    def _init_tracker(self):
        """Initialize ByteTrack. Falls back gracefully to SORT."""
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker

            class _Args:
                # Nombres que BYTETracker.update() espera en Ultralytics actual
                track_high_thresh = self.track_thresh
                track_low_thresh = max(0.1, self.track_thresh * 0.5)   # típico: mitad del high
                new_track_thresh = self.track_thresh                   # umbral para crear nuevas tracks
                track_buffer = self.track_buffer
                match_thresh = self.match_thresh
                fuse_score = True                                      # Ultralytics lo consulta si existe [1](https://forums.developer.nvidia.com/t/jetpack6-1-install-torchvision/310007)
                mot20 = False

            self._tracker = BYTETracker(_Args(), frame_rate=30)
            self._mode = "bytetrack"
            logger.info("[Tracker] ByteTrack initialized.")
        except ImportError:
            logger.warning("[Tracker] ByteTrack not available. Falling back to SORT.")
            self._init_sort()

    def _init_sort(self):
        """SORT fallback tracker."""
        try:
            from sort import Sort
            self._tracker = Sort(
                max_age=self.max_age,
                min_hits=self.min_hits,
                iou_threshold=0.30,
            )
            self._mode = "sort"
            logger.info("[Tracker] SORT initialized.")
        except ImportError:
            raise RuntimeError(
                "[Tracker] Neither ByteTrack nor SORT available. "
                "Install: pip install ultralytics (includes ByteTrack)"
            )

    def update(self, detections: np.ndarray, frame_shape: Tuple[int, int]) -> List[TrackedObject]:
        """
        Update tracker with new detections.

        Args:
            detections: numpy array shape (N, 5) - [x1, y1, x2, y2, confidence]
            frame_shape: (height, width) of the current frame

        Returns:
            List of TrackedObject with persistent IDs
        """
        if self._mode == "bytetrack":
            return self._update_bytetrack(detections, frame_shape)
        elif self._mode == "sort":
            return self._update_sort(detections)
        return []

    def _update_bytetrack(self, detections: np.ndarray, frame_shape: Tuple[int, int]) -> List[TrackedObject]:
        """
        ByteTrack update path (Ultralytics current API).
        detections: (N,5) -> [x1,y1,x2,y2,conf]
        frame_shape: (H,W)
        """
        import torch
        from ultralytics.engine.results import Boxes  # Boxes(data, orig_shape) [3](https://docs.ultralytics.com/reference/engine/results/)

        H, W = frame_shape

        # 1) Construye Boxes esperado por BYTETracker.update(): requiere .conf/.cls/.xyxy y slicing por máscara [1](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/trackers/byte_tracker.py)[2](https://docs.ultralytics.com/reference/trackers/byte_tracker/)
        if detections is None or len(detections) == 0:
            empty = torch.zeros((0, 6), dtype=torch.float32)
            boxes = Boxes(empty, (H, W))
        else:
            det = detections.astype(np.float32)
            cls = np.zeros((det.shape[0], 1), dtype=np.float32)  # person=0
            data = np.concatenate([det[:, :4], det[:, 4:5], cls], axis=1)  # [x1,y1,x2,y2,conf,cls]
            data_t = torch.from_numpy(data)  # CPU tensor
            boxes = Boxes(data_t, (H, W))

        # 2) Llama la API actual: update(results, img=None, feats=None) [1](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/trackers/byte_tracker.py)[2](https://docs.ultralytics.com/reference/trackers/byte_tracker/)
        try:
            tracks = self._tracker.update(boxes)  # returns np.ndarray of STrack.result [1](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/trackers/byte_tracker.py)
        except Exception as exc:
            logger.error(f"[Tracker] ByteTrack update error: {exc}")
            return []

        # 3) tracks format: [x1,y1,x2,y2,track_id,score,cls,idx] (sin ángulo) [1](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/trackers/byte_tracker.py)[2](https://docs.ultralytics.com/reference/trackers/byte_tracker/)
        tracked: List[TrackedObject] = []
        if tracks is None or len(tracks) == 0:
            return tracked

        for row in tracks:
            # row: x1,y1,x2,y2,tid,score,cls,idx
            x1, y1, x2, y2 = map(int, row[:4])
            tid = int(row[4])
            score = float(row[5])

            # filtra cajas muy pequeñas
            if (x2 - x1) < 5 or (y2 - y1) < 5:
                continue

            obj = TrackedObject(
                track_id=tid,
                bbox=(x1, y1, x2, y2),
                confidence=score,
            )
            obj.center_history.append(obj.center)
            tracked.append(obj)

        return tracked

    def _update_sort(self, detections: np.ndarray) -> List[TrackedObject]:
        """SORT fallback update path."""
        if detections.shape[0] == 0:
            tracks = self._tracker.update(np.empty((0, 5)))
        else:
            tracks = self._tracker.update(detections)

        tracked = []
        for t in tracks:
            x1, y1, x2, y2, tid = int(t[0]), int(t[1]), int(t[2]), int(t[3]), int(t[4])
            obj = TrackedObject(
                track_id=tid,
                bbox=(x1, y1, x2, y2),
                confidence=1.0,
            )
            obj.center_history.append(obj.center)
            tracked.append(obj)

        return tracked

    def reset(self):
        """Reset tracker state (e.g. on stream restart)."""
        self._init_tracker()
        logger.info("[Tracker] State reset.")


class ObjectTracker:
    """
    High-level tracker with ID history for crossing detection.
    Maintains previous center positions per track ID across frames.
    """

    def __init__(self, cfg: dict):
        t = cfg.get("tracker", {})
        self._tracker = ByteTrackWrapper(
            track_thresh=t.get("track_thresh", 0.50),
            track_buffer=t.get("track_buffer", 30),
            match_thresh=t.get("match_thresh", 0.80),
            max_age=t.get("max_age", 30),
            min_hits=t.get("min_hits", 3),
        )
        # Persistent center history keyed by track_id
        self._center_history: Dict[int, List[Tuple[int, int]]] = {}
        self._MAX_HISTORY = 10  # Keep last N centers per track

    def update(self, detections: np.ndarray,
               frame_shape: Tuple[int, int]) -> List[TrackedObject]:
        """
        Update tracker and enrich objects with full center history.
        """
        tracked = self._tracker.update(detections, frame_shape)

        for obj in tracked:
            tid = obj.track_id
            if tid not in self._center_history:
                self._center_history[tid] = []
            self._center_history[tid].append(obj.center)
            # Trim history to last N frames
            self._center_history[tid] = self._center_history[tid][-self._MAX_HISTORY:]
            # Attach full history to object
            obj.center_history = self._center_history[tid].copy()

        return tracked

    def get_previous_center(self, track_id: int) -> Optional[Tuple[int, int]]:
        """Return second-to-last center position for a track, or None."""
        history = self._center_history.get(track_id, [])
        if len(history) >= 2:
            return history[-2]
        return None

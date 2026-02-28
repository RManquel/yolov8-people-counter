"""
counter.py
Bidirectional line-crossing counter with cooldown and anti-double-count logic.
Works with both horizontal and vertical virtual lines.
"""

import logging
from typing import Dict, List, Optional, Set, Tuple

from src.tracker import TrackedObject

logger = logging.getLogger(__name__)


class CrossingEvent:
    """Represents a single crossing event."""
    __slots__ = ("track_id", "direction", "frame_number")

    def __init__(self, track_id: int, direction: str, frame_number: int):
        self.track_id = track_id
        self.direction = direction   # "IN" or "OUT"
        self.frame_number = frame_number


class LineCounter:
    """
    Stateful bidirectional line-crossing counter.

    Line logic:
    - Horizontal line: crossing detected by Y position change relative to line_y
      - Moving downward (y increases) → IN
      - Moving upward   (y decreases) → OUT
    - Vertical line: crossing detected by X position change relative to line_x
      - Moving right (x increases) → IN
      - Moving left  (x decreases) → OUT

    Orientation convention can be swapped via config (swap_direction).
    """

    def __init__(self, cfg: dict, frame_width: int, frame_height: int):
        c = cfg.get("counter", {})
        self.orientation = c.get("line_orientation", "horizontal")  # "horizontal"|"vertical"
        self.line_pos_frac = float(c.get("line_position", 0.5))
        self.crossing_margin = int(c.get("crossing_margin", 5))
        self.cooldown_frames = int(c.get("cooldown_frames", 10))

        self.frame_width = frame_width
        self.frame_height = frame_height

        # Compute absolute pixel position of line
        if self.orientation == "horizontal":
            self.line_coord = int(self.line_pos_frac * frame_height)
        else:
            self.line_coord = int(self.line_pos_frac * frame_width)

        # Counters
        self.count_in: int = 0
        self.count_out: int = 0

        # Track state: previous side of line per track_id
        # side: -1 = above/left, +1 = below/right, 0 = on line
        self._prev_side: Dict[int, int] = {}
        # Last frame a track_id triggered a crossing (anti-double-count)
        self._last_crossed_frame: Dict[int, int] = {}
        # Set of IDs that have been seen
        self._known_ids: Set[int] = set()

        logger.info(
            f"[Counter] Line '{self.orientation}' at pixel coord {self.line_coord} "
            f"(frac={self.line_pos_frac}) | cooldown={self.cooldown_frames} frames"
        )

    @property
    def net_count(self) -> int:
        return self.count_in - self.count_out

    def get_line_endpoints(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Return (p1, p2) pixel endpoints for drawing the line."""
        if self.orientation == "horizontal":
            return (0, self.line_coord), (self.frame_width, self.line_coord)
        else:
            return (self.line_coord, 0), (self.line_coord, self.frame_height)

    def _get_side(self, center: Tuple[int, int]) -> int:
        """Return which side of the line the center is on: -1, 0, +1."""
        coord = center[1] if self.orientation == "horizontal" else center[0]
        diff = coord - self.line_coord
        if abs(diff) <= self.crossing_margin:
            return 0  # On the line margin, no classification
        return 1 if diff > 0 else -1

    def update(self, tracked_objects: List[TrackedObject],
               frame_number: int) -> List[CrossingEvent]:
        """
        Evaluate all tracked objects for line crossings.

        Args:
            tracked_objects: Current frame tracked persons.
            frame_number: Current frame index (for cooldown tracking).

        Returns:
            List of CrossingEvent that occurred this frame.
        """
        events: List[CrossingEvent] = []
        current_ids = {obj.track_id for obj in tracked_objects}

        for obj in tracked_objects:
            tid = obj.track_id
            self._known_ids.add(tid)
            current_center = obj.center
            current_side = self._get_side(current_center)

            if tid not in self._prev_side:
                # First time seeing this ID - record side, no crossing yet
                if current_side != 0:
                    self._prev_side[tid] = current_side
                continue

            prev_side = self._prev_side[tid]

            # Skip if on margin edge
            if current_side == 0 or prev_side == 0:
                continue

            # Crossing detected: sides differ
            if current_side != prev_side:
                # Enforce cooldown
                last_crossed = self._last_crossed_frame.get(tid, -999)
                if frame_number - last_crossed < self.cooldown_frames:
                    # Update side without counting
                    self._prev_side[tid] = current_side
                    continue

                # Determine direction
                # +1 = below/right = IN, -1 = above/left = OUT
                if current_side == 1:
                    direction = "IN"
                    self.count_in += 1
                else:
                    direction = "OUT"
                    self.count_out += 1

                self._last_crossed_frame[tid] = frame_number
                event = CrossingEvent(tid, direction, frame_number)
                events.append(event)
                logger.info(
                    f"[Counter] ID {tid} crossed → {direction} | "
                    f"IN={self.count_in} OUT={self.count_out} NET={self.net_count}"
                )

            self._prev_side[tid] = current_side

        # Cleanup disappeared IDs to prevent memory growth in long runs
        disappeared = set(self._prev_side.keys()) - current_ids
        for tid in disappeared:
            self._prev_side.pop(tid, None)

        return events

    def reset(self):
        """Reset all counters and tracking state."""
        self.count_in = 0
        self.count_out = 0
        self._prev_side.clear()
        self._last_crossed_frame.clear()
        self._known_ids.clear()
        logger.info("[Counter] State reset.")

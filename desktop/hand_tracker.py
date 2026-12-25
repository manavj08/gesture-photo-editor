"""
hand_tracker.py
---------------
MediaPipe Hands wrapper responsible for:
  - Initialising the MediaPipe Hands solution
  - Per-frame landmark extraction with confidence gating
  - Drawing the hand skeleton + fingertip markers onto frames
  - Exposing a clean LandmarkSet dataclass to downstream modules
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# MediaPipe landmark indices (for readability throughout the codebase)
# ──────────────────────────────────────────────────────────────────────────────
WRIST       = 0
THUMB_CMC   = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP   = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP  = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP    = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP   = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20

# Minimum per-landmark visibility/presence score to accept a detection
CONFIDENCE_THRESHOLD = 0.80


@dataclass
class Point2D:
    """Pixel-space 2-D point derived from a normalised landmark."""
    x: float
    y: float

    def as_tuple(self) -> Tuple[int, int]:
        return (int(self.x), int(self.y))

    def distance_to(self, other: "Point2D") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass
class LandmarkSet:
    """
    All 21 hand landmarks denormalised to pixel coordinates, plus metadata.

    Attributes
    ----------
    points      : list of 21 Point2D in MediaPipe landmark order
    handedness  : 'Left' | 'Right' as reported by MediaPipe (mirrored for selfie)
    confidence  : detection confidence score [0, 1]
    valid       : True only when ALL landmarks exceed CONFIDENCE_THRESHOLD
    frame_wh    : (width, height) of the source frame used for denormalisation
    """
    points:     List[Point2D]
    handedness: str
    confidence: float
    valid:      bool
    frame_wh:   Tuple[int, int]

    # ── Convenience accessors ──────────────────────────────────────────────────
    def tip(self, finger_tip_idx: int) -> Point2D:
        return self.points[finger_tip_idx]

    def pip(self, finger_pip_idx: int) -> Point2D:
        return self.points[finger_pip_idx]

    def mcp(self, finger_mcp_idx: int) -> Point2D:
        return self.points[finger_mcp_idx]

    def wrist(self) -> Point2D:
        return self.points[WRIST]

    # ── Geometry helpers ───────────────────────────────────────────────────────
    def angle_at(self, a_idx: int, b_idx: int, c_idx: int) -> float:
        """
        Return the angle (degrees) at landmark B formed by A-B-C.
        Used to determine whether a finger joint is bent or straight.
        """
        a = np.array([self.points[a_idx].x, self.points[a_idx].y])
        b = np.array([self.points[b_idx].x, self.points[b_idx].y])
        c = np.array([self.points[c_idx].x, self.points[c_idx].y])
        ba = a - b
        bc = c - b
        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))

    def pip_angle(self, pip_idx: int, mcp_idx: int, tip_idx: int) -> float:
        """Convenience wrapper: PIP joint angle for a finger."""
        return self.angle_at(mcp_idx, pip_idx, tip_idx)

    def centroid(self) -> Point2D:
        """Palm centroid – average of all 21 landmark positions."""
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return Point2D(float(np.mean(xs)), float(np.mean(ys)))


class HandTracker:
    """
    Wraps MediaPipe Hands for single-frame landmark detection.

    Parameters
    ----------
    max_hands          : hard limit on detected hands (set to 2 so we can detect
                         multi-hand states and ignore them, rather than silently
                         dropping the second hand)
    detection_conf     : minimum detection confidence for MediaPipe
    tracking_conf      : minimum tracking confidence for MediaPipe
    """

    def __init__(
        self,
        max_hands: int = 2,
        detection_conf: float = 0.70,
        tracking_conf: float = 0.60,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_draw  = mp.solutions.drawing_utils
        self._mp_style = mp.solutions.drawing_styles

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def process(
        self,
        frame_bgr: np.ndarray,
    ) -> Tuple[List[LandmarkSet], np.ndarray]:
        """
        Run MediaPipe on one BGR frame.

        Returns
        -------
        landmark_sets : list of LandmarkSet (one per detected hand, 0-2 items)
        annotated_frame : copy of the frame with skeleton drawn
        """
        h, w = frame_bgr.shape[:2]
        annotated = frame_bgr.copy()

        # MediaPipe works on RGB
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        rgb.flags.writeable = True

        landmark_sets: List[LandmarkSet] = []

        if not results.multi_hand_landmarks:
            return landmark_sets, annotated

        handedness_list = results.multi_handedness or []

        for hand_idx, hand_lms in enumerate(results.multi_hand_landmarks):
            # ── Draw skeleton ──────────────────────────────────────────────────
            self._mp_draw.draw_landmarks(
                annotated,
                hand_lms,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_style.get_default_hand_landmarks_style(),
                self._mp_style.get_default_hand_connections_style(),
            )

            # ── Extract handedness & confidence ────────────────────────────────
            if hand_idx < len(handedness_list):
                cls        = handedness_list[hand_idx].classification[0]
                handedness = cls.label       # 'Left' or 'Right'
                confidence = float(cls.score)
            else:
                handedness = "Unknown"
                confidence = 0.0

            # ── Denormalise landmarks to pixel coords ──────────────────────────
            points: List[Point2D] = []
            all_visible = True

            for lm in hand_lms.landmark:
                # MediaPipe reports presence / visibility per landmark
                vis = getattr(lm, "visibility", 1.0)
                if vis < CONFIDENCE_THRESHOLD:
                    all_visible = False
                points.append(Point2D(lm.x * w, lm.y * h))

            lm_set = LandmarkSet(
                points=points,
                handedness=handedness,
                confidence=confidence,
                valid=all_visible and confidence >= CONFIDENCE_THRESHOLD,
                frame_wh=(w, h),
            )
            landmark_sets.append(lm_set)

        # ── Overlay fingertip dots ─────────────────────────────────────────────
        for lm_set in landmark_sets:
            if lm_set.valid:
                for tip_idx in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP):
                    pt = lm_set.tip(tip_idx)
                    cv2.circle(annotated, pt.as_tuple(), 6, (0, 255, 0), -1)

        return landmark_sets, annotated

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()

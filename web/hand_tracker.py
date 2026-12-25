"""
hand_tracker.py
---------------
MediaPipe Hands wrapper — compatible with MediaPipe 0.10+ (Tasks API).

The legacy mp.solutions.hands was fully removed in 0.10.14+.  This module
uses the new mediapipe.tasks.python.vision.HandLandmarker API instead.

The HandLandmarker requires a pre-trained .task model file.  This module
downloads it automatically on first run (~9 MB) and caches it locally as
  hand_landmarker.task
alongside this script.

NOTE — desktop-only component
------------------------------
This module is used by the desktop / CLI version of the gesture editor.
The web app (app.py) drives gesture classification entirely in the browser
via the MediaPipe Tasks Vision JS SDK; hand_tracker.py and gesture_engine.py
are NOT loaded by the web server.
"""

from __future__ import annotations

import math
import os
import sys
import time as _time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# ── MediaPipe Tasks imports ────────────────────────────────────────────────────
try:
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision.hand_landmarker import (
        HandLandmarker,
        HandLandmarkerOptions,
        HandLandmarkerResult,
        HandLandmarksConnections,
    )
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
        VisionTaskRunningMode,
    )
    from mediapipe.tasks.python.vision.core.image import (
        Image as MpImage,
        ImageFormat as MpImageFormat,
    )
except ImportError as exc:
    raise ImportError(
        "MediaPipe Tasks modules not found.\n"
        "Please run:  pip install --upgrade mediapipe\n"
        f"Original error: {exc}"
    ) from exc

# ── Model download ─────────────────────────────────────────────────────────────

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_FILENAME = "hand_landmarker.task"


def _ensure_model() -> str:
    """Return path to the .task model, downloading it if necessary."""
    model_path = Path(__file__).parent / _MODEL_FILENAME

    if model_path.exists():
        return str(model_path)

    print(f"[INFO] Downloading hand landmarker model (~9 MB) ...")
    print(f"       Source : {_MODEL_URL}")
    print(f"       Target : {model_path}")

    def _reporthook(count, block_size, total_size):
        if total_size > 0:
            pct = min(100, int(count * block_size * 100 / total_size))
            print(f"\r       Progress: {pct}%", end="", flush=True)

    try:
        urllib.request.urlretrieve(_MODEL_URL, model_path, _reporthook)
        print()
        print(f"[INFO] Model saved to {model_path}")
    except Exception as exc:
        if model_path.exists():
            model_path.unlink()
        raise RuntimeError(
            f"Failed to download hand landmarker model: {exc}\n"
            f"Download it manually from:\n  {_MODEL_URL}\n"
            f"and place it as: {model_path}"
        ) from exc

    return str(model_path)


# ── Landmark index constants ───────────────────────────────────────────────────

WRIST       = 0
THUMB_CMC   = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP   = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP  = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP    = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP   = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20

CONFIDENCE_THRESHOLD = 0.80

_HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (c.start, c.end) for c in HandLandmarksConnections.HAND_CONNECTIONS
]

# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class Point2D:
    x: float
    y: float

    def as_tuple(self) -> Tuple[int, int]:
        return (int(self.x), int(self.y))

    def distance_to(self, other: "Point2D") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass
class NormPoint2D:
    """Landmark in normalised [0-1] coordinates as returned by MediaPipe."""
    x: float
    y: float
    z: float = 0.0


@dataclass
class LandmarkSet:
    """
    21 hand landmarks in pixel coords plus metadata.
    norm_points holds the raw normalised MediaPipe coordinates — use these
    when you need to pass back to the JS overlay or avoid pixel↔norm round-trips.
    """
    points:      List[Point2D]
    norm_points: List[NormPoint2D]   # raw normalised [0-1] from MediaPipe
    handedness:  str
    confidence:  float
    valid:       bool
    frame_wh:    Tuple[int, int]

    def tip(self, idx: int)  -> Point2D:  return self.points[idx]
    def pip(self, idx: int)  -> Point2D:  return self.points[idx]
    def mcp(self, idx: int)  -> Point2D:  return self.points[idx]
    def wrist(self)          -> Point2D:  return self.points[WRIST]

    def angle_at(self, a_idx: int, b_idx: int, c_idx: int) -> float:
        a  = np.array([self.points[a_idx].x, self.points[a_idx].y])
        b  = np.array([self.points[b_idx].x, self.points[b_idx].y])
        c  = np.array([self.points[c_idx].x, self.points[c_idx].y])
        ba, bc = a - b, c - b
        cos_a  = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

    def pip_angle(self, pip_idx: int, mcp_idx: int, tip_idx: int) -> float:
        return self.angle_at(mcp_idx, pip_idx, tip_idx)

    def centroid(self) -> Point2D:
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return Point2D(float(np.mean(xs)), float(np.mean(ys)))


# ── Hand tracker ───────────────────────────────────────────────────────────────

class HandTracker:
    """
    Wraps MediaPipe Tasks HandLandmarker using VIDEO running mode.

    VIDEO mode is synchronous — detect_for_video() returns results immediately,
    giving the same call pattern as the old solutions.Hands API.

    Timestamps are derived from wall-clock time (time.time()) rather than a
    fixed +33 ms increment, which correctly handles variable frame rates and
    network/CPU latency without causing MediaPipe's internal state to drift.
    """

    def __init__(
        self,
        max_hands:      int   = 2,
        detection_conf: float = 0.70,
        tracking_conf:  float = 0.60,
    ) -> None:
        model_path = _ensure_model()

        options = HandLandmarkerOptions(
            base_options                  = BaseOptions(model_asset_path=model_path),
            running_mode                  = VisionTaskRunningMode.VIDEO,
            num_hands                     = max_hands,
            min_hand_detection_confidence = detection_conf,
            min_hand_presence_confidence  = detection_conf,
            min_tracking_confidence       = tracking_conf,
        )
        self._landmarker    = HandLandmarker.create_from_options(options)
        # Wall-clock epoch for this tracker instance (ms)
        self._epoch_ms: int = int(_time.time() * 1000)
        # Last timestamp we passed to detect_for_video; must be strictly increasing
        self._last_ts_ms: int = 0

    # ── Public API ─────────────────────────────────────────────────────────────

    def process(
        self,
        frame_bgr: np.ndarray,
    ) -> Tuple[List[LandmarkSet], np.ndarray]:
        """
        Run the hand landmarker on one BGR camera frame.

        Returns
        -------
        landmark_sets   : list[LandmarkSet] – one per detected hand (0-2)
        annotated_frame : BGR ndarray with skeleton + fingertip dots drawn
        """
        h, w      = frame_bgr.shape[:2]
        annotated = frame_bgr.copy()

        # Build an RGB MpImage (Tasks API requirement)
        rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = MpImage(image_format=MpImageFormat.SRGB, data=rgb)

        # Real wall-clock timestamp — strictly increasing, handles variable fps
        ts_ms = int(_time.time() * 1000) - self._epoch_ms
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result: HandLandmarkerResult = self._landmarker.detect_for_video(
            mp_image, ts_ms
        )

        landmark_sets: List[LandmarkSet] = []

        if not result.hand_landmarks:
            return landmark_sets, annotated

        for hand_idx, norm_lms in enumerate(result.hand_landmarks):
            # Handedness & confidence
            if hand_idx < len(result.handedness) and result.handedness[hand_idx]:
                cat        = result.handedness[hand_idx][0]
                handedness = cat.display_name or cat.category_name
                confidence = float(cat.score)
            else:
                handedness = "Unknown"
                confidence = 0.0

            # Pixel coordinates
            points: List[Point2D] = [
                Point2D(lm.x * w, lm.y * h) for lm in norm_lms
            ]

            # Normalised coordinates — stored directly, no re-normalisation needed
            norm_points: List[NormPoint2D] = [
                NormPoint2D(lm.x, lm.y, lm.z) for lm in norm_lms
            ]

            lm_set = LandmarkSet(
                points      = points,
                norm_points = norm_points,
                handedness  = handedness,
                confidence  = confidence,
                valid       = confidence >= CONFIDENCE_THRESHOLD,
                frame_wh    = (w, h),
            )
            landmark_sets.append(lm_set)
            self._draw_skeleton(annotated, lm_set)

        return landmark_sets, annotated

    # ── Drawing ────────────────────────────────────────────────────────────────

    def _draw_skeleton(self, frame: np.ndarray, lm_set: LandmarkSet) -> None:
        """Draw connections + landmark circles directly onto a BGR ndarray."""
        pts = lm_set.points

        # Connection lines
        for (s, e) in _HAND_CONNECTIONS:
            cv2.line(
                frame, pts[s].as_tuple(), pts[e].as_tuple(),
                (224, 224, 224), 2, cv2.LINE_AA,
            )

        # Per-finger landmark colours
        _GROUPS = [
            (range(1,  5), (255, 180,  50)),   # thumb  – gold
            (range(5,  9), ( 50, 255, 100)),   # index  – green
            (range(9, 13), ( 50, 180, 255)),   # middle – blue
            (range(13, 17), (255,  80, 200)),  # ring   – pink
            (range(17, 21), (200,  80, 255)),  # pinky  – purple
        ]
        tip_set = {THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP}

        for idx, pt in enumerate(pts):
            color = (0, 200, 255)   # wrist default
            for rng, col in _GROUPS:
                if idx in rng:
                    color = col
                    break
            r = 6 if idx in tip_set else 4
            cv2.circle(frame, pt.as_tuple(), r, color,        -1, cv2.LINE_AA)
            cv2.circle(frame, pt.as_tuple(), r, (255, 255, 255), 1, cv2.LINE_AA)

        # Bright green ring on index fingertip
        if lm_set.valid:
            cv2.circle(frame, pts[INDEX_TIP].as_tuple(), 9, (0, 255, 0), 2, cv2.LINE_AA)

    def close(self) -> None:
        self._landmarker.close()

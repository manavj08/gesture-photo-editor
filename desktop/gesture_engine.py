"""
gesture_engine.py
-----------------
Gesture classification with production-grade safety mechanisms:

  • Raw gesture classification from a LandmarkSet
  • 10-frame history buffer  – all frames must agree before activation
  • 500 ms debounce timer    – hand must be STEADY for this duration
  • 500 ms cooldown          – minimum gap between two distinct activations
  • Velocity guard           – rejects unnatural movement speeds
  • Dead-zone filter         – ignores landmarks near screen edges (50 px)
  • Multi-hand suppression   – any frame with >1 hand resets to NEUTRAL

All thresholds are collected in the GestureConfig dataclass so they can be
tuned from main.py without touching the classification logic.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from hand_tracker import (
    LandmarkSet, Point2D,
    INDEX_MCP, INDEX_PIP, INDEX_TIP,
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP,
    RING_MCP,   RING_PIP,   RING_TIP,
    PINKY_MCP,  PINKY_PIP,  PINKY_TIP,
    THUMB_CMC,  THUMB_MCP,  THUMB_IP,  THUMB_TIP,
    WRIST,
)


# ──────────────────────────────────────────────────────────────────────────────
# Gesture enumeration
# ──────────────────────────────────────────────────────────────────────────────

class Gesture(Enum):
    NEUTRAL          = auto()   # No intentional gesture
    POINTER          = auto()   # Index only extended
    PINCH            = auto()   # Thumb + index tips close
    TWO_FINGER_PAN   = auto()   # Index + middle extended, hand moving
    FIST             = auto()   # All fingers curled (→ grayscale)
    OPEN_PALM        = auto()   # All fingers spread  (→ reset or brightness)
    BRIGHTNESS_UP    = auto()   # Open palm moving upward
    BRIGHTNESS_DOWN  = auto()   # Open palm moving downward
    SWIPE_RIGHT      = auto()   # Fist rapid rightward
    SWIPE_LEFT       = auto()   # Fist rapid leftward
    PEACE_SIGN       = auto()   # V-shape index+middle (→ save / exit)


# Human-readable labels shown in the UI
GESTURE_LABELS: Dict[Gesture, str] = {
    Gesture.NEUTRAL:         "—",
    Gesture.POINTER:         "Pointer",
    Gesture.PINCH:           "Pinch / Zoom",
    Gesture.TWO_FINGER_PAN:  "Two-Finger Pan",
    Gesture.FIST:            "Fist",
    Gesture.OPEN_PALM:       "Open Palm",
    Gesture.BRIGHTNESS_UP:   "Brightness ↑",
    Gesture.BRIGHTNESS_DOWN: "Brightness ↓",
    Gesture.SWIPE_RIGHT:     "Swipe Right →",
    Gesture.SWIPE_LEFT:      "Swipe Left ←",
    Gesture.PEACE_SIGN:      "Peace Sign ✌",
}


# ──────────────────────────────────────────────────────────────────────────────
# Configuration dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class GestureConfig:
    # Joint angle thresholds (degrees)
    finger_straight_angle:  float = 160.0   # PIP > this → finger extended
    finger_bent_angle:      float = 90.0    # PIP < this → finger curled
    peace_spread_min:       float = 60.0    # Min angle between index & middle in V
    peace_spread_max:       float = 90.0    # Max angle between index & middle in V

    # Distance thresholds (pixels, at 640-wide frame)
    pinch_distance:         float = 30.0    # Thumb-index tip gap for pinch
    two_finger_dist:        float = 40.0    # Index-middle tip gap for pan
    finger_spread_dist:     float = 20.0    # Min spread between adjacent tips (open palm)

    # Timing (seconds)
    debounce_hold:          float = 0.50    # Steady-hold time before activation
    cooldown:               float = 0.50    # Min gap between two activations
    fist_hold:              float = 1.00    # Extra hold for fist (destructive)
    open_palm_hold:         float = 1.00    # Extra hold for open palm (reset)
    peace_hold:             float = 2.00    # Long hold for save/exit

    # Motion thresholds
    pan_min_move:           float = 50.0    # px – min displacement to trigger pan
    brightness_move:        float = 100.0   # px – vertical displacement for brightness
    swipe_distance:         float = 150.0   # px – horizontal swipe extent
    swipe_max_duration:     float = 0.30    # s  – swipe must complete within this
    velocity_reject:        float = 2000.0  # px/s – above this → reject as too fast

    # Validation
    history_frames:         int   = 10      # Frames that must agree before activation
    dead_zone_px:           int   = 50      # Ignore landmarks within N px of edges


# ──────────────────────────────────────────────────────────────────────────────
# Internal snapshot stored per frame in the history buffer
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FrameSnapshot:
    gesture:    Gesture
    centroid:   Point2D
    timestamp:  float


# ──────────────────────────────────────────────────────────────────────────────
# Main gesture engine
# ──────────────────────────────────────────────────────────────────────────────

class GestureEngine:
    """
    Consumes one LandmarkSet per frame and emits *activated* gestures.

    Usage
    -----
        engine = GestureEngine()
        while True:
            lm_sets, frame = tracker.process(cam_frame)
            result = engine.update(lm_sets, frame_size)
            if result.activated:
                handle(result.gesture)
    """

    def __init__(self, config: Optional[GestureConfig] = None) -> None:
        self.cfg = config or GestureConfig()

        # Rolling history of raw classifications
        self._history:   Deque[FrameSnapshot] = deque(maxlen=self.cfg.history_frames)
        self._last_centroid: Optional[Point2D] = None
        self._last_ts:       float = 0.0

        # Debounce state – tracks when the *current* steady gesture started
        self._steady_gesture:    Gesture = Gesture.NEUTRAL
        self._steady_start:      float   = 0.0

        # Cooldown
        self._last_activation_ts: float = 0.0
        self._last_activated:     Gesture = Gesture.NEUTRAL

        # Swipe tracking
        self._swipe_start_x:  Optional[float] = None
        self._swipe_start_ts: Optional[float] = None

        # Pan tracking – exposes live delta for the editor
        self._pan_origin: Optional[Point2D] = None

        # Pinch tracking – exposes live pinch distance for zoom
        self._pinch_ref_dist: Optional[float] = None

        # Public state (read by main.py for UI / editor)
        self.current_gesture:   Gesture = Gesture.NEUTRAL
        self.debounce_progress: float   = 0.0   # 0.0 – 1.0
        self.pan_delta:         Tuple[float, float] = (0.0, 0.0)
        self.pinch_scale:       float   = 1.0    # multiplicative zoom factor
        self.brightness_delta:  float   = 0.0    # signed delta this frame

    # ── Public update method ───────────────────────────────────────────────────

    @dataclass
    class UpdateResult:
        gesture:   Gesture = Gesture.NEUTRAL
        activated: bool    = False
        label:     str     = "—"
        # For continuous gestures the engine sets these too
        pan_delta:        Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
        pinch_scale:      float = 1.0
        brightness_delta: float = 0.0

    def update(
        self,
        lm_sets:    List[LandmarkSet],
        frame_size: Tuple[int, int],   # (width, height)
    ) -> "GestureEngine.UpdateResult":
        """
        Process one camera frame worth of hand data.

        Returns an UpdateResult.  activated=True means a gesture just fired.
        """
        now = time.monotonic()
        result = GestureEngine.UpdateResult()

        # ── 1. Multi-hand guard ────────────────────────────────────────────────
        if len(lm_sets) > 1:
            self._reset_state(now)
            return result

        # ── 2. No hand ─────────────────────────────────────────────────────────
        if not lm_sets or not lm_sets[0].valid:
            self._reset_state(now)
            return result

        lm = lm_sets[0]
        w, h = frame_size

        # ── 3. Dead-zone check: reject if palm centroid near edges ─────────────
        centroid = lm.centroid()
        dz = self.cfg.dead_zone_px
        if centroid.x < dz or centroid.x > w - dz or \
           centroid.y < dz or centroid.y > h - dz:
            self._reset_state(now)
            return result

        # ── 4. Velocity guard ──────────────────────────────────────────────────
        if self._last_centroid is not None and self._last_ts > 0:
            dt = now - self._last_ts
            if dt > 0:
                speed = centroid.distance_to(self._last_centroid) / dt
                if speed > self.cfg.velocity_reject:
                    # Fast transient – update position tracking but skip classify
                    self._last_centroid = centroid
                    self._last_ts = now
                    return result

        self._last_centroid = centroid
        self._last_ts = now

        # ── 5. Raw classification ──────────────────────────────────────────────
        raw = self._classify(lm, now, frame_size)

        # ── 6. Update history buffer ───────────────────────────────────────────
        self._history.append(FrameSnapshot(raw, centroid, now))

        # ── 7. History consensus check ────────────────────────────────────────
        if len(self._history) < self.cfg.history_frames:
            return result  # Not enough history yet

        gestures_in_window = [s.gesture for s in self._history]
        if len(set(gestures_in_window)) != 1:
            # No consensus – hand still transitioning
            self._steady_gesture = Gesture.NEUTRAL
            self._steady_start   = now
            return result

        consensus = gestures_in_window[0]

        # ── 8. Debounce timer ─────────────────────────────────────────────────
        if consensus != self._steady_gesture:
            self._steady_gesture = consensus
            self._steady_start   = now

        hold_required = self._hold_time_for(consensus)
        elapsed       = now - self._steady_start
        self.debounce_progress = min(elapsed / max(hold_required, 1e-6), 1.0)
        self.current_gesture   = consensus

        # Expose continuous gesture deltas even before activation
        result.gesture = consensus
        result.label   = GESTURE_LABELS[consensus]

        # ── 9. Cooldown guard ─────────────────────────────────────────────────
        if now - self._last_activation_ts < self.cfg.cooldown:
            return result

        # ── 10. Activation ────────────────────────────────────────────────────
        if elapsed >= hold_required and consensus != Gesture.NEUTRAL:
            # Prevent the same gesture from re-firing until it is released
            if self._last_activated != consensus or \
               (now - self._last_activation_ts) > hold_required * 2:
                self._last_activation_ts = now
                self._last_activated     = consensus
                result.activated         = True

                # Compute payload for continuous / motion-based gestures
                result.pan_delta        = self.pan_delta
                result.pinch_scale      = self.pinch_scale
                result.brightness_delta = self.brightness_delta

        return result

    # ── Raw classification ─────────────────────────────────────────────────────

    def _classify(
        self,
        lm:         LandmarkSet,
        now:        float,
        frame_size: Tuple[int, int],
    ) -> Gesture:
        """
        Classify a single validated LandmarkSet into a Gesture enum value.
        Returns NEUTRAL for any ambiguous or transitional configuration.
        """
        cfg = self.cfg

        # ── Compute PIP angles for all four fingers ────────────────────────────
        index_pip  = lm.angle_at(INDEX_MCP,  INDEX_PIP,  INDEX_TIP)
        middle_pip = lm.angle_at(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
        ring_pip   = lm.angle_at(RING_MCP,   RING_PIP,   RING_TIP)
        pinky_pip  = lm.angle_at(PINKY_MCP,  PINKY_PIP,  PINKY_TIP)

        # Boolean extension flags
        index_ext  = index_pip  > cfg.finger_straight_angle
        middle_ext = middle_pip > cfg.finger_straight_angle
        ring_ext   = ring_pip   > cfg.finger_straight_angle
        pinky_ext  = pinky_pip  > cfg.finger_straight_angle

        index_curl  = index_pip  < cfg.finger_bent_angle
        middle_curl = middle_pip < cfg.finger_bent_angle
        ring_curl   = ring_pip   < cfg.finger_bent_angle
        pinky_curl  = pinky_pip  < cfg.finger_bent_angle

        # Thumb: use distance from tip to index MCP as a relaxed indicator
        thumb_tip   = lm.tip(THUMB_TIP)
        index_mcp   = lm.mcp(INDEX_MCP)
        thumb_relaxed = thumb_tip.distance_to(index_mcp) > 20

        # ── PEACE SIGN: index + middle in V, ring + pinky curled, thumb tucked ─
        if index_ext and middle_ext and ring_curl and pinky_curl:
            # Measure angular spread between index and middle
            v_angle = lm.angle_at(INDEX_TIP, WRIST, MIDDLE_TIP)
            if cfg.peace_spread_min <= v_angle <= cfg.peace_spread_max:
                return Gesture.PEACE_SIGN

        # ── FIST: all fingers curled ──────────────────────────────────────────
        if index_curl and middle_curl and ring_curl and pinky_curl:
            # Check for swipe (motion while fist held)
            centroid = lm.centroid()
            fist_gesture = self._check_swipe(centroid, now)
            return fist_gesture   # Either SWIPE_* or FIST

        # ── OPEN PALM: all fingers extended and spread ────────────────────────
        if index_ext and middle_ext and ring_ext and pinky_ext:
            # Verify fingers are spread apart
            spread = self._check_finger_spread(lm)
            if spread:
                return self._check_open_palm_motion(lm.centroid(), now)

        # ── PINCH: thumb tip ↔ index tip very close ───────────────────────────
        pinch_dist = thumb_tip.distance_to(lm.tip(INDEX_TIP))
        if pinch_dist < cfg.pinch_distance:
            # Update pinch scale relative to reference
            if self._pinch_ref_dist is None:
                self._pinch_ref_dist = max(pinch_dist, 1.0)
            self.pinch_scale = self._pinch_ref_dist / max(pinch_dist, 1.0)
            return Gesture.PINCH
        else:
            self._pinch_ref_dist = None
            self.pinch_scale     = 1.0

        # ── POINTER: only index extended ─────────────────────────────────────
        if index_ext and middle_curl and ring_curl and pinky_curl and thumb_relaxed:
            return Gesture.POINTER

        # ── TWO-FINGER PAN: index + middle extended together ──────────────────
        if index_ext and middle_ext and ring_curl and pinky_curl:
            tip_gap = lm.tip(INDEX_TIP).distance_to(lm.tip(MIDDLE_TIP))
            if tip_gap < cfg.two_finger_dist:
                centroid = lm.centroid()
                if self._pan_origin is None:
                    self._pan_origin = centroid
                dx = centroid.x - self._pan_origin.x
                dy = centroid.y - self._pan_origin.y
                if abs(dx) > cfg.pan_min_move or abs(dy) > cfg.pan_min_move:
                    self.pan_delta   = (dx, dy)
                    self._pan_origin = centroid  # rolling origin
                    return Gesture.TWO_FINGER_PAN
                return Gesture.TWO_FINGER_PAN  # still tracking
        else:
            self._pan_origin = None
            self.pan_delta   = (0.0, 0.0)

        return Gesture.NEUTRAL

    # ── Swipe detection ────────────────────────────────────────────────────────

    def _check_swipe(self, centroid: Point2D, now: float) -> Gesture:
        """
        Detect rapid horizontal fist movement.
        Returns SWIPE_RIGHT, SWIPE_LEFT, or FIST.
        """
        cfg = self.cfg

        if self._swipe_start_x is None:
            self._swipe_start_x  = centroid.x
            self._swipe_start_ts = now
            return Gesture.FIST

        dx       = centroid.x - self._swipe_start_x
        duration = now - (self._swipe_start_ts or now)

        if duration > cfg.swipe_max_duration:
            # Window expired – reset and start fresh
            self._swipe_start_x  = centroid.x
            self._swipe_start_ts = now
            return Gesture.FIST

        if abs(dx) >= cfg.swipe_distance:
            # Valid swipe detected
            self._swipe_start_x  = None
            self._swipe_start_ts = None
            return Gesture.SWIPE_RIGHT if dx > 0 else Gesture.SWIPE_LEFT

        return Gesture.FIST

    # ── Open-palm brightness / reset detection ─────────────────────────────────

    def _check_open_palm_motion(self, centroid: Point2D, now: float) -> Gesture:
        """
        If the open palm moves vertically, emit BRIGHTNESS_UP/DOWN.
        Otherwise, emit OPEN_PALM (→ reset).
        """
        cfg = self.cfg

        if self._pan_origin is None:
            self._pan_origin = centroid
            return Gesture.OPEN_PALM

        dy = centroid.y - self._pan_origin.y  # positive = downward in image coords

        if dy < -cfg.brightness_move:
            self.brightness_delta = +10.0
            self._pan_origin = centroid
            return Gesture.BRIGHTNESS_UP

        if dy > cfg.brightness_move:
            self.brightness_delta = -10.0
            self._pan_origin = centroid
            return Gesture.BRIGHTNESS_DOWN

        self.brightness_delta = 0.0
        return Gesture.OPEN_PALM

    # ── Finger spread check ────────────────────────────────────────────────────

    def _check_finger_spread(self, lm: LandmarkSet) -> bool:
        """
        Verify that adjacent fingertips are at least finger_spread_dist apart.
        This distinguishes a relaxed open hand from a deliberate open palm.
        """
        min_gap = self.cfg.finger_spread_dist
        tips = [
            lm.tip(INDEX_TIP),
            lm.tip(MIDDLE_TIP),
            lm.tip(RING_TIP),
            lm.tip(PINKY_TIP),
        ]
        for i in range(len(tips) - 1):
            if tips[i].distance_to(tips[i + 1]) < min_gap:
                return False
        return True

    # ── Hold-time look-up ──────────────────────────────────────────────────────

    def _hold_time_for(self, gesture: Gesture) -> float:
        cfg = self.cfg
        return {
            Gesture.FIST:           cfg.fist_hold,
            Gesture.OPEN_PALM:      cfg.open_palm_hold,
            Gesture.BRIGHTNESS_UP:  cfg.open_palm_hold,
            Gesture.BRIGHTNESS_DOWN:cfg.open_palm_hold,
            Gesture.PEACE_SIGN:     cfg.peace_hold,
            Gesture.SWIPE_RIGHT:    0.0,
            Gesture.SWIPE_LEFT:     0.0,
        }.get(gesture, cfg.debounce_hold)

    # ── State reset ────────────────────────────────────────────────────────────

    def _reset_state(self, now: float) -> None:
        self._history.clear()
        self._last_centroid      = None
        self._steady_gesture     = Gesture.NEUTRAL
        self._steady_start       = now
        self._pan_origin         = None
        self._swipe_start_x      = None
        self._swipe_start_ts     = None
        self._pinch_ref_dist     = None
        self.current_gesture     = Gesture.NEUTRAL
        self.debounce_progress   = 0.0
        self.pan_delta           = (0.0, 0.0)
        self.pinch_scale         = 1.0
        self.brightness_delta    = 0.0

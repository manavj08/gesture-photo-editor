"""
gesture_engine.py
=================
Gesture → Action map (photo-calibrated, 1-second debounce)

  Pinch HELD          →  cursor mode  (hand position = cursor on image)
  Pinch + SPREAD      →  zoom in at cursor position
  Open Palm           →  fit image to screen  (zoom out / reset zoom)
  Thumbs Up ↑         →  brightness +10%  (3 s cooldown after fire)
  Thumbs Up ↓         →  brightness -10%
  L-Shape →           →  next filter
  L-Shape ←           →  prev filter
  Fist + rotate CW    →  rotate image CW
  Fist + rotate CCW   →  rotate image CCW
  Rock Sign (2 s)     →  save image

Classifier mutual-exclusion (derived from actual hand photos):
  PINCH       : thumb tip near index tip (< 0.22 normalised) AND ≥2 other fingers open
  THUMBS UP   : all 4 curled + thumb along palm axis (local-X > 0.65) + far from index
  FIST        : all 4 curled + thumb across palm (local-X < 0.30)    → dead zone 0.30-0.65 = NEUTRAL
  OPEN PALM   : all 5 fingers extended (index, middle, ring, pinky, thumb out)
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from hand_tracker import (
    LandmarkSet, Point2D,
    WRIST,
    THUMB_CMC, THUMB_MCP, THUMB_IP,  THUMB_TIP,
    INDEX_MCP,  INDEX_PIP,  INDEX_DIP,  INDEX_TIP,
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP,
    RING_MCP,   RING_PIP,   RING_DIP,   RING_TIP,
    PINKY_MCP,  PINKY_PIP,  PINKY_DIP,  PINKY_TIP,
)


# ──────────────────────────────────────────────────────────────────────────────
# Gesture enum
# ──────────────────────────────────────────────────────────────────────────────

class Gesture(Enum):
    NEUTRAL         = auto()
    THUMBS_UP       = auto()
    BRIGHTNESS_UP   = auto()
    BRIGHTNESS_DOWN = auto()
    L_SHAPE         = auto()
    FILTER_NEXT     = auto()
    FILTER_PREV     = auto()
    PINCH           = auto()   # held = cursor mode
    PINCH_ZOOM_IN   = auto()   # spread fingers = zoom in
    OPEN_PALM       = auto()   # fit image to screen
    FIST            = auto()
    ROTATE_CW       = auto()
    ROTATE_CCW      = auto()
    ROCK_SIGN       = auto()


GESTURE_LABELS: Dict[Gesture, str] = {
    Gesture.NEUTRAL:         "—",
    Gesture.THUMBS_UP:       "👍 Thumbs Up — move up/down",
    Gesture.BRIGHTNESS_UP:   "☀  Brightness +10%",
    Gesture.BRIGHTNESS_DOWN: "🌑  Brightness -10%",
    Gesture.L_SHAPE:         "L-Shape — move left/right",
    Gesture.FILTER_NEXT:     "▶  Filter: Next",
    Gesture.FILTER_PREV:     "◀  Filter: Prev",
    Gesture.PINCH:           "🤏 Pinch — cursor mode",
    Gesture.PINCH_ZOOM_IN:   "🔍 Zoom In",
    Gesture.OPEN_PALM:       "🖐  Open Palm — Fit to Screen",
    Gesture.FIST:            "✊ Fist — rotate wrist",
    Gesture.ROTATE_CW:       "↻  Rotate CW",
    Gesture.ROTATE_CCW:      "↺  Rotate CCW",
    Gesture.ROCK_SIGN:       "🤘 Rock Sign (hold 2 s → Save)",
}


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

PINCH_WINDOW = 8   # frames in zoom-in trend window (~270 ms at 30 fps)

@dataclass
class GestureConfig:
    # Finger extension/curl (normalised to hand_scale)
    extend_margin:           float = 0.12
    curl_margin:             float = 0.04
    pip_straight_min:        float = 148.0
    pip_bent_max:            float = 105.0

    # Thumbs Up
    thumb_above_mcp_margin:  float = 0.08

    # L-Shape
    l_angle_min:             float = 40.0
    l_angle_max:             float = 140.0
    l_thumb_reach:           float = 0.38

    # Open Palm — thumb must also be extended out from palm
    open_palm_thumb_reach:   float = 0.30   # normalised min thumb spread

    # Pinch machine
    pinch_enter_dist:        float = 0.28   # normalised dist to enter pinch mode
    pinch_exit_dist:         float = 0.75   # normalised dist to exit (hysteresis)
    pinch_exit_frames:       int   = 6      # consecutive frames above exit before reset
    pinch_slope_threshold:   float = 0.004  # min slope magnitude to call it zoom-in
    pinch_r2_min:            float = 0.40   # min R² to accept trend
    pinch_ema_alpha:         float = 0.50
    pinch_cooldown_sec:      float = 1.00   # ignore motion for 1 s after zoom fires

    # Fist rotation
    fist_rotate_deg:         float = 14.0
    fist_angle_ema:          float = 0.38

    # Motion thresholds (normalised)
    brightness_move:         float = 0.85
    filter_move:             float = 0.90

    # Timing — ALL debounce/hold times are 1 second
    debounce_sec:            float = 1.00
    cooldown_sec:            float = 0.40
    brightness_cooldown_sec: float = 3.00   # suppress thumbs-up for 3 s after brightness fires
    rock_hold_sec:           float = 2.00
    open_palm_hold_sec:      float = 1.00

    # Safety
    min_confidence:          float = 0.75
    history_frames:          int   = 10
    dead_zone_px:            int   = 45
    ema_alpha:               float = 0.35


# ──────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────────────────────

def _pt(lm: LandmarkSet, idx: int) -> np.ndarray:
    p = lm.points[idx]
    return np.array([p.x, p.y], dtype=np.float64)

def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))

def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1/n1, v2/n2), -1.0, 1.0))))

def _pip_angle(lm: LandmarkSet, mcp_i: int, pip_i: int, tip_i: int) -> float:
    return _angle_between(_pt(lm, mcp_i) - _pt(lm, pip_i),
                          _pt(lm, tip_i) - _pt(lm, pip_i))

def _hand_scale(lm: LandmarkSet) -> float:
    return max(_dist(_pt(lm, WRIST), _pt(lm, MIDDLE_MCP)), 1.0)

def _palm_rot_matrix(lm: LandmarkSet) -> np.ndarray:
    """2×2 rotation: wrist→middle-MCP maps to +X (palm-up direction)."""
    axis = _pt(lm, MIDDLE_MCP) - _pt(lm, WRIST)
    n = np.linalg.norm(axis)
    if n < 1e-6:
        return np.eye(2, dtype=np.float64)
    axis /= n
    c, s = axis[0], axis[1]
    return np.array([[c, s], [-s, c]], dtype=np.float64)

def _to_local(lm: LandmarkSet, idx: int, R: np.ndarray) -> np.ndarray:
    return R @ (_pt(lm, idx) - _pt(lm, WRIST))

def _lin_regression_slope_r2(values: List[float]) -> Tuple[float, float]:
    n = len(values)
    if n < 3:
        return 0.0, 0.0
    xs = np.arange(n, dtype=np.float64)
    ys = np.array(values, dtype=np.float64)
    xm, ym = xs.mean(), ys.mean()
    ss_xx = float(np.sum((xs - xm) ** 2))
    ss_xy = float(np.sum((xs - xm) * (ys - ym)))
    ss_yy = float(np.sum((ys - ym) ** 2))
    if ss_xx < 1e-10:
        return 0.0, 0.0
    slope = ss_xy / ss_xx
    r2    = (ss_xy ** 2) / (ss_xx * ss_yy + 1e-10)
    return slope, float(np.clip(r2, 0.0, 1.0))


# ──────────────────────────────────────────────────────────────────────────────
# Finger state detectors
# ──────────────────────────────────────────────────────────────────────────────

def _extended(lm, mcp, pip, dip, tip, scale, cfg) -> bool:
    wrist = _pt(lm, WRIST)
    tip_d = _dist(wrist, _pt(lm, tip)) / scale
    pip_d = _dist(wrist, _pt(lm, pip)) / scale
    return (tip_d > pip_d + cfg.extend_margin and
            _pip_angle(lm, mcp, pip, tip) > cfg.pip_straight_min)

def _curled(lm, mcp, pip, dip, tip, scale, cfg) -> bool:
    wrist = _pt(lm, WRIST)
    tip_d = _dist(wrist, _pt(lm, tip)) / scale
    mcp_d = _dist(wrist, _pt(lm, mcp)) / scale
    return (tip_d < mcp_d + cfg.curl_margin and
            _pip_angle(lm, mcp, pip, tip) < cfg.pip_bent_max)

def _finger_states(lm, scale, cfg):
    args = [
        (INDEX_MCP,  INDEX_PIP,  INDEX_DIP,  INDEX_TIP),
        (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
        (RING_MCP,   RING_PIP,   RING_DIP,   RING_TIP),
        (PINKY_MCP,  PINKY_PIP,  PINKY_DIP,  PINKY_TIP),
    ]
    ext  = [_extended(lm, *a, scale, cfg) for a in args]
    curl = [_curled  (lm, *a, scale, cfg) for a in args]
    return ext, curl


# ──────────────────────────────────────────────────────────────────────────────
# Classifier
# ──────────────────────────────────────────────────────────────────────────────

# Constants for gesture thresholds
_THUMB_UP_MIN    = 0.65   # palm-local X above this → thumb pointing up
_THUMB_FIST_MAX  = 0.30   # palm-local X below this → thumb across palm
_PINCH_DIST_MAX  = 0.22   # normalised thumb-index dist for pinch (photo-calibrated)
_PINCH_MIN_OPEN  = 2      # min extended fingers (mid/rng/pnk) for pinch to fire


def _classify(lm: LandmarkSet, cfg: GestureConfig) -> Tuple[Gesture, float]:
    scale = _hand_scale(lm)
    R     = _palm_rot_matrix(lm)

    ext, curl = _finger_states(lm, scale, cfg)
    idx_ext,  mid_ext,  rng_ext,  pnk_ext  = ext
    idx_curl, mid_curl, rng_curl, pnk_curl = curl

    thumb_index_dist = _dist(_pt(lm, THUMB_TIP), _pt(lm, INDEX_TIP)) / scale
    thumb_local      = _to_local(lm, THUMB_TIP, R)
    thumb_rise       = thumb_local[0] / scale
    other_open_count = sum([mid_ext, rng_ext, pnk_ext])
    all_curled       = idx_curl and mid_curl and rng_curl and pnk_curl

    # ── 1. PINCH (photo 1: touching thumb+index, other fingers open) ──────────
    if thumb_index_dist < _PINCH_DIST_MAX and other_open_count >= _PINCH_MIN_OPEN:
        conf = _score([
            thumb_index_dist < _PINCH_DIST_MAX,
            other_open_count >= _PINCH_MIN_OPEN,
            not all_curled,
        ])
        return Gesture.PINCH, max(conf, 0.82)

    # ── 2. OPEN PALM (photo 4: ALL 5 fingers extended and spread) ─────────────
    # All 4 fingers extended + thumb spread away from palm
    thumb_spread = _dist(_pt(lm, THUMB_TIP), _pt(lm, INDEX_MCP)) / scale
    if idx_ext and mid_ext and rng_ext and pnk_ext:
        if thumb_spread > cfg.open_palm_thumb_reach:
            conf = _score([idx_ext, mid_ext, rng_ext, pnk_ext,
                           thumb_spread > cfg.open_palm_thumb_reach])
            if conf >= cfg.min_confidence:
                return Gesture.OPEN_PALM, conf

    # ── 3. ROCK SIGN ──────────────────────────────────────────────────────────
    if idx_ext and pnk_ext and mid_curl and rng_curl:
        conf = _score([idx_ext, pnk_ext, mid_curl, rng_curl,
                       not mid_ext, not rng_ext])
        if conf >= cfg.min_confidence:
            return Gesture.ROCK_SIGN, conf

    # ── 4. THUMBS UP (photo 3: all 4 curled, thumb up, far from index) ────────
    if all_curled and thumb_rise > _THUMB_UP_MIN and thumb_index_dist > 0.45:
        mcp_xs     = [_to_local(lm, i, R)[0] / scale
                      for i in (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)]
        clears_mcp = thumb_rise > max(mcp_xs) + cfg.thumb_above_mcp_margin
        conf = _score([idx_curl, mid_curl, rng_curl, pnk_curl,
                       clears_mcp, thumb_rise > _THUMB_UP_MIN,
                       thumb_index_dist > 0.45])
        if conf >= cfg.min_confidence:
            return Gesture.THUMBS_UP, conf

    # ── 5. FIST (photo 2: all 4 curled, thumb ACROSS palm) ────────────────────
    # Dead zone: 0.30–0.65 → NEUTRAL (prevents thumbs-up/fist confusion)
    if all_curled and thumb_rise < _THUMB_FIST_MAX and thumb_index_dist > 0.25:
        conf = _score([idx_curl, mid_curl, rng_curl, pnk_curl,
                       thumb_rise < _THUMB_FIST_MAX, thumb_index_dist > 0.25])
        if conf >= cfg.min_confidence:
            return Gesture.FIST, conf

    # ── 6. L-SHAPE ────────────────────────────────────────────────────────────
    if idx_ext and mid_curl and rng_curl and pnk_curl:
        thumb_reach = _dist(_pt(lm, THUMB_TIP), _pt(lm, INDEX_MCP)) / scale
        index_vec   = _pt(lm, INDEX_TIP) - _pt(lm, INDEX_MCP)
        thumb_vec   = _pt(lm, THUMB_TIP) - _pt(lm, THUMB_MCP)
        angle       = _angle_between(index_vec, thumb_vec)
        angle_ok    = cfg.l_angle_min <= angle <= cfg.l_angle_max
        reach_ok    = thumb_reach > cfg.l_thumb_reach
        not_up      = thumb_rise < _THUMB_UP_MIN * 0.70
        conf = _score([idx_ext, mid_curl, rng_curl, pnk_curl,
                       angle_ok, reach_ok, not_up])
        if conf >= cfg.min_confidence:
            return Gesture.L_SHAPE, conf

    return Gesture.NEUTRAL, 0.0


def _score(tests: List[bool]) -> float:
    return sum(tests) / max(len(tests), 1)


# ──────────────────────────────────────────────────────────────────────────────
# Pinch state machine
# ──────────────────────────────────────────────────────────────────────────────
#
# Behaviours:
#   IDLE    → waiting for pinch pose (dist < enter_dist AND classifier says PINCH)
#   LOCKED  → pinch held = CURSOR MODE; collect distance window for zoom-in detection
#   COOLDOWN→ zoom just fired; ignore all motion for pinch_cooldown_sec
#
# Zoom-in only (no zoom-out from pinch):
#   Positive slope in distance window + R² > min → ZOOM IN
#   Negative slope → ignored (user is re-closing; that is fine)
#
# ──────────────────────────────────────────────────────────────────────────────

class _PinchState(Enum):
    IDLE     = auto()
    LOCKED   = auto()   # cursor mode active
    COOLDOWN = auto()   # zoom just fired, waiting


class _PinchMachine:

    def __init__(self, cfg: GestureConfig) -> None:
        self.cfg              = cfg
        self.state            = _PinchState.IDLE
        self._window: Deque[float] = deque(maxlen=PINCH_WINDOW)
        self._smooth_dist:    Optional[float] = None
        self._exit_counter:   int   = 0
        self._cooldown_until: float = 0.0
        # Normalised cursor position (0-1) within the webcam frame
        self.cursor_norm:     Tuple[float, float] = (0.5, 0.5)

    def update(
        self,
        raw_dist_norm:  float,
        in_pinch_pose:  bool,
        now:            float,
        centroid_norm:  Tuple[float, float],  # hand position normalised 0-1 in frame
    ) -> Tuple[bool, Gesture, float]:
        """
        Returns (active, action_gesture, zoom_factor).
          active        – True while pinch is held (cursor mode)
          action_gesture– PINCH_ZOOM_IN or NEUTRAL
          zoom_factor   – multiplicative zoom factor (1.0 = no change)
        """
        cfg = self.cfg

        # Smooth distance
        if self._smooth_dist is None:
            self._smooth_dist = raw_dist_norm
        else:
            a = cfg.pinch_ema_alpha
            self._smooth_dist = a * raw_dist_norm + (1 - a) * self._smooth_dist
        dist = self._smooth_dist

        # ── COOLDOWN ──────────────────────────────────────────────────────────
        if self.state == _PinchState.COOLDOWN:
            if now < self._cooldown_until:
                self._window.clear()
                self.cursor_norm = centroid_norm
                return True, Gesture.NEUTRAL, 1.0
            else:
                self.state = _PinchState.LOCKED
                self._exit_counter = 0

        # ── IDLE ──────────────────────────────────────────────────────────────
        if self.state == _PinchState.IDLE:
            if dist < cfg.pinch_enter_dist and in_pinch_pose:
                self.state = _PinchState.LOCKED
                self._window.clear()
                self._exit_counter = 0
            return False, Gesture.NEUTRAL, 1.0

        # ── LOCKED (cursor mode active) ───────────────────────────────────────
        # Update cursor position from hand centroid
        self.cursor_norm = centroid_norm

        # Exit check: fingers fully spread apart for long enough
        if dist > cfg.pinch_exit_dist:
            self._exit_counter += 1
            if self._exit_counter >= cfg.pinch_exit_frames:
                self._reset()
                return False, Gesture.NEUTRAL, 1.0
        else:
            self._exit_counter = 0

        # Collect distance into window
        self._window.append(dist)

        if len(self._window) < PINCH_WINDOW:
            # Not enough data yet — still in cursor mode, no zoom
            return True, Gesture.NEUTRAL, 1.0

        # Trend analysis — only fire on POSITIVE slope (spreading = zoom in)
        slope, r2 = _lin_regression_slope_r2(list(self._window))

        if slope > cfg.pinch_slope_threshold and r2 > cfg.pinch_r2_min:
            # Fingers spreading → ZOOM IN
            magnitude  = float(np.clip(slope / cfg.pinch_slope_threshold, 1.0, 5.0))
            zoom_delta = 1.0 + 0.025 * magnitude
            # Enter cooldown so re-close doesn't trigger anything
            self.state           = _PinchState.COOLDOWN
            self._cooldown_until = now + cfg.pinch_cooldown_sec
            self._window.clear()
            return True, Gesture.PINCH_ZOOM_IN, zoom_delta

        # Negative slope (closing) → cursor mode only, no action
        return True, Gesture.NEUTRAL, 1.0

    def _reset(self) -> None:
        self.state           = _PinchState.IDLE
        self._window.clear()
        self._smooth_dist    = None
        self._exit_counter   = 0
        self._cooldown_until = 0.0


# ──────────────────────────────────────────────────────────────────────────────
# History snapshot
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class _Snap:
    gesture:    Gesture
    centroid:   np.ndarray
    scale:      float
    fist_angle: Optional[float]
    ts:         float


# ──────────────────────────────────────────────────────────────────────────────
# Main engine
# ──────────────────────────────────────────────────────────────────────────────

class GestureEngine:

    @dataclass
    class UpdateResult:
        gesture:          Gesture = Gesture.NEUTRAL
        activated:        bool    = False
        label:            str     = "—"
        zoom_delta:       float   = 1.0
        rotation_delta:   float   = 0.0
        brightness_delta: float   = 0.0
        filter_direction: int     = 0
        cursor_norm:      Tuple   = field(default_factory=lambda: (0.5, 0.5))
        pinch_active:     bool    = False   # True while pinch held (cursor mode)

    def __init__(self, config: Optional[GestureConfig] = None) -> None:
        self.cfg = config or GestureConfig()
        self._history:        Deque[_Snap] = deque(maxlen=self.cfg.history_frames)
        self._steady_gesture: Gesture = Gesture.NEUTRAL
        self._steady_start:   float   = 0.0
        self._last_act_ts:    float   = 0.0
        self._smooth_c:       Optional[np.ndarray] = None
        self._motion_origin:  Optional[np.ndarray] = None
        self._pinch           = _PinchMachine(self.cfg)
        self._smooth_fist_angle:        Optional[float] = None
        self._fist_angle_at_last_fire:  Optional[float] = None
        self._brightness_cooldown_until: float = 0.0
        self.current_gesture:   Gesture = Gesture.NEUTRAL
        self.debounce_progress: float   = 0.0

    # ── update() ───────────────────────────────────────────────────────────────

    def update(
        self,
        lm_sets:    List[LandmarkSet],
        frame_size: Tuple[int, int],
    ) -> "GestureEngine.UpdateResult":

        now = time.monotonic()
        result = GestureEngine.UpdateResult()

        if len(lm_sets) != 1 or not lm_sets[0].valid:
            self._reset(now)
            return result

        lm = lm_sets[0]
        w, h = frame_size
        raw_c = np.array([lm.centroid().x, lm.centroid().y], dtype=np.float64)
        dz    = self.cfg.dead_zone_px
        if raw_c[0] < dz or raw_c[0] > w - dz or raw_c[1] < dz or raw_c[1] > h - dz:
            self._reset(now)
            return result

        scale = _hand_scale(lm)

        # Smooth centroid
        if self._smooth_c is None:
            self._smooth_c = raw_c.copy()
        else:
            a = self.cfg.ema_alpha
            self._smooth_c = a * raw_c + (1 - a) * self._smooth_c
        centroid = self._smooth_c

        # Normalised cursor position in frame (0-1, mirrored for display)
        cursor_norm = (1.0 - centroid[0] / w, centroid[1] / h)

        # Raw classify
        raw_g, conf = _classify(lm, self.cfg)

        # Brightness cooldown: suppress THUMBS_UP for N sec after firing
        if raw_g == Gesture.THUMBS_UP and now < self._brightness_cooldown_until:
            raw_g = Gesture.NEUTRAL

        # Pinch distance (always computed for the pinch machine)
        pinch_dist_norm = _dist(_pt(lm, THUMB_TIP), _pt(lm, INDEX_TIP)) / scale
        in_pinch_pose   = (raw_g == Gesture.PINCH)

        fist_angle = self._smooth_fist(lm) if raw_g == Gesture.FIST else None
        if raw_g != Gesture.FIST:
            self._smooth_fist_angle          = None
            self._fist_angle_at_last_fire    = None

        # Always feed pinch machine (it runs outside the history buffer)
        pinch_active, pinch_action, pinch_zoom = self._pinch.update(
            pinch_dist_norm, in_pinch_pose, now, cursor_norm
        )

        result.cursor_norm  = self._pinch.cursor_norm
        result.pinch_active = pinch_active

        if pinch_active:
            self.current_gesture   = Gesture.PINCH if pinch_action == Gesture.NEUTRAL \
                                     else pinch_action
            self.debounce_progress = 1.0
            result.gesture = self.current_gesture
            result.label   = GESTURE_LABELS[self.current_gesture]
            if pinch_action == Gesture.PINCH_ZOOM_IN:
                result.activated  = True
                result.zoom_delta = pinch_zoom
            return result

        # History buffer for all non-pinch gestures
        snap = _Snap(gesture=raw_g, centroid=centroid.copy(),
                     scale=scale, fist_angle=fist_angle, ts=now)
        self._history.append(snap)

        if len(self._history) < self.cfg.history_frames:
            return result

        window_g = [s.gesture for s in self._history]
        if len(set(window_g)) != 1:
            self._steady_gesture = Gesture.NEUTRAL
            self._steady_start   = now
            self._motion_origin  = None
            return result

        consensus = window_g[0]

        if consensus != self._steady_gesture:
            self._steady_gesture = consensus
            self._steady_start   = now
            self._motion_origin  = centroid.copy()
            if consensus == Gesture.FIST:
                self._fist_angle_at_last_fire = fist_angle

        hold_req = self._hold_time(consensus)
        elapsed  = now - self._steady_start
        self.debounce_progress = min(elapsed / max(hold_req, 1e-6), 1.0)
        self.current_gesture   = consensus
        result.gesture         = consensus
        result.label           = GESTURE_LABELS[consensus]

        if now - self._last_act_ts < self.cfg.cooldown_sec:
            return result

        if elapsed >= hold_req and consensus != Gesture.NEUTRAL:
            action, extra = self._resolve(consensus, snap)
            if action != Gesture.NEUTRAL:
                self._last_act_ts       = now
                result.activated        = True
                result.gesture          = action
                result.label            = GESTURE_LABELS[action]
                result.zoom_delta       = extra.get("zoom_delta", 1.0)
                result.rotation_delta   = extra.get("rotation_delta", 0.0)
                result.brightness_delta = extra.get("brightness_delta", 0.0)
                result.filter_direction = extra.get("filter_direction", 0)
                if action in (Gesture.BRIGHTNESS_UP, Gesture.BRIGHTNESS_DOWN):
                    self._brightness_cooldown_until = now + self.cfg.brightness_cooldown_sec

        return result

    # ── Motion resolver ────────────────────────────────────────────────────────

    def _resolve(self, base: Gesture, snap: _Snap) -> Tuple[Gesture, dict]:
        cfg   = self.cfg
        extra: dict = {}

        if base == Gesture.THUMBS_UP:
            if self._motion_origin is None:
                return Gesture.NEUTRAL, extra
            dy_norm = (snap.centroid[1] - self._motion_origin[1]) / snap.scale
            if dy_norm < -cfg.brightness_move:
                extra["brightness_delta"] = +10.0
                self._motion_origin = snap.centroid.copy()
                return Gesture.BRIGHTNESS_UP, extra
            if dy_norm > cfg.brightness_move:
                extra["brightness_delta"] = -10.0
                self._motion_origin = snap.centroid.copy()
                return Gesture.BRIGHTNESS_DOWN, extra

        elif base == Gesture.L_SHAPE:
            if self._motion_origin is None:
                return Gesture.NEUTRAL, extra
            dx_norm = (snap.centroid[0] - self._motion_origin[0]) / snap.scale
            if dx_norm > cfg.filter_move:
                extra["filter_direction"] = +1
                self._motion_origin = snap.centroid.copy()
                return Gesture.FILTER_NEXT, extra
            if dx_norm < -cfg.filter_move:
                extra["filter_direction"] = -1
                self._motion_origin = snap.centroid.copy()
                return Gesture.FILTER_PREV, extra

        elif base == Gesture.FIST:
            if snap.fist_angle is None:
                return Gesture.NEUTRAL, extra
            ref = self._fist_angle_at_last_fire
            if ref is None:
                self._fist_angle_at_last_fire = snap.fist_angle
                return Gesture.NEUTRAL, extra
            delta = snap.fist_angle - ref
            if delta >  180: delta -= 360
            if delta < -180: delta += 360
            if abs(delta) >= cfg.fist_rotate_deg:
                self._fist_angle_at_last_fire = snap.fist_angle
                extra["rotation_delta"] = delta
                return (Gesture.ROTATE_CW if delta > 0 else Gesture.ROTATE_CCW), extra

        elif base == Gesture.OPEN_PALM:
            return Gesture.OPEN_PALM, extra

        elif base == Gesture.ROCK_SIGN:
            return Gesture.ROCK_SIGN, extra

        return Gesture.NEUTRAL, extra

    # ── Fist angle EMA ─────────────────────────────────────────────────────────

    def _smooth_fist(self, lm: LandmarkSet) -> float:
        raw = math.degrees(math.atan2(
            _pt(lm, MIDDLE_MCP)[1] - _pt(lm, WRIST)[1],
            _pt(lm, MIDDLE_MCP)[0] - _pt(lm, WRIST)[0],
        ))
        if self._smooth_fist_angle is None:
            self._smooth_fist_angle = raw
        else:
            a = self.cfg.fist_angle_ema
            diff = raw - self._smooth_fist_angle
            if diff >  180: diff -= 360
            if diff < -180: diff += 360
            self._smooth_fist_angle += a * diff
        return self._smooth_fist_angle

    def _hold_time(self, g: Gesture) -> float:
        return {
            Gesture.ROCK_SIGN:  self.cfg.rock_hold_sec,
            Gesture.OPEN_PALM:  self.cfg.open_palm_hold_sec,
        }.get(g, self.cfg.debounce_sec)

    def _reset(self, now: float) -> None:
        self._history.clear()
        self._smooth_c                   = None
        self._steady_gesture             = Gesture.NEUTRAL
        self._steady_start               = now
        self._motion_origin              = None
        self._smooth_fist_angle          = None
        self._fist_angle_at_last_fire    = None
        self._pinch._reset()
        self.current_gesture             = Gesture.NEUTRAL
        self.debounce_progress           = 0.0
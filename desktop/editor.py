"""
editor.py
---------
Pure image-processing layer.  All transformations are non-destructive:
  - The *original* image is stored and never mutated.
  - Each call to render() recomposes the full pipeline from scratch:
      original → brightness → filter → zoom → pan → output canvas

Public API
----------
    editor = ImageEditor(image_bgr)
    editor.apply_grayscale()
    editor.adjust_brightness(+10)
    editor.zoom(1.2)
    editor.pan(dx, dy)
    editor.reset()
    frame = editor.render(target_w, target_h)
"""

from __future__ import annotations

import copy
from enum import Enum, auto
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Filter catalogue
# ──────────────────────────────────────────────────────────────────────────────

class FilterType(Enum):
    NONE      = auto()
    GRAYSCALE = auto()
    SEPIA     = auto()
    BLUR      = auto()
    SHARPEN   = auto()
    EDGE      = auto()
    WARM      = auto()
    COOL      = auto()
    INVERT    = auto()

FILTER_NAMES: List[str] = [f.name.capitalize() for f in FilterType]

# Ordered cycle used by swipe left/right
FILTER_CYCLE: List[FilterType] = list(FilterType)


def _apply_filter(image: np.ndarray, ftype: FilterType) -> np.ndarray:
    """Apply the requested filter to a BGR image; return new ndarray."""
    if ftype == FilterType.NONE:
        return image.copy()

    if ftype == FilterType.GRAYSCALE:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if ftype == FilterType.SEPIA:
        kernel = np.array([[0.272, 0.534, 0.131],
                            [0.349, 0.686, 0.168],
                            [0.393, 0.769, 0.189]], dtype=np.float32)
        sepia = cv2.transform(image.astype(np.float32), kernel)
        return np.clip(sepia, 0, 255).astype(np.uint8)

    if ftype == FilterType.BLUR:
        return cv2.GaussianBlur(image, (15, 15), 0)

    if ftype == FilterType.SHARPEN:
        kernel = np.array([[ 0, -1,  0],
                            [-1,  5, -1],
                            [ 0, -1,  0]], dtype=np.float32)
        return cv2.filter2D(image, -1, kernel)

    if ftype == FilterType.EDGE:
        gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    if ftype == FilterType.WARM:
        warm = image.copy().astype(np.float32)
        warm[:, :, 2] = np.clip(warm[:, :, 2] * 1.2, 0, 255)  # boost red
        warm[:, :, 0] = np.clip(warm[:, :, 0] * 0.8, 0, 255)  # reduce blue
        return warm.astype(np.uint8)

    if ftype == FilterType.COOL:
        cool = image.copy().astype(np.float32)
        cool[:, :, 0] = np.clip(cool[:, :, 0] * 1.2, 0, 255)  # boost blue
        cool[:, :, 2] = np.clip(cool[:, :, 2] * 0.8, 0, 255)  # reduce red
        return cool.astype(np.uint8)

    if ftype == FilterType.INVERT:
        return cv2.bitwise_not(image)

    return image.copy()


# ──────────────────────────────────────────────────────────────────────────────
# ImageEditor
# ──────────────────────────────────────────────────────────────────────────────

class ImageEditor:
    """
    Manages the non-destructive editing state for a single loaded image.

    State
    -----
    _original       : immutable source (BGR ndarray)
    _brightness     : additive offset applied to all channels [-100, +100]
    _filter_index   : index into FILTER_CYCLE
    _zoom           : float zoom factor (1.0 = no zoom)
    _pan_x, _pan_y  : pixel offsets applied after zoom
    """

    BRIGHTNESS_MIN  = -100.0
    BRIGHTNESS_MAX  =  100.0
    ZOOM_MIN        =   0.5
    ZOOM_MAX        =   5.0

    def __init__(self, image_bgr: np.ndarray) -> None:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("ImageEditor received an empty or None image.")
        self._original:      np.ndarray  = image_bgr.copy()
        self._brightness:    float       = 0.0
        self._filter_index:  int         = 0   # FilterType.NONE
        self._zoom:          float       = 1.0
        self._pan_x:         float       = 0.0
        self._pan_y:         float       = 0.0

        # Transient flash message for the status overlay
        self.flash_message:  str         = ""

    # ── Editing commands ───────────────────────────────────────────────────────

    def apply_grayscale(self) -> None:
        """Force-switch to the GRAYSCALE filter."""
        self._filter_index = FILTER_CYCLE.index(FilterType.GRAYSCALE)
        self.flash_message = "FILTER: Grayscale"

    def reset(self) -> None:
        """Restore all edits to their defaults."""
        self._brightness   = 0.0
        self._filter_index = 0
        self._zoom         = 1.0
        self._pan_x        = 0.0
        self._pan_y        = 0.0
        self.flash_message = "RESET"

    def adjust_brightness(self, delta: float) -> None:
        """Add delta to current brightness (clamped to [MIN, MAX])."""
        self._brightness = float(
            np.clip(self._brightness + delta, self.BRIGHTNESS_MIN, self.BRIGHTNESS_MAX)
        )
        sign = "+" if delta >= 0 else ""
        self.flash_message = f"BRIGHTNESS: {sign}{int(self._brightness)}%"

    def next_filter(self) -> None:
        self._filter_index = (self._filter_index + 1) % len(FILTER_CYCLE)
        name = FILTER_CYCLE[self._filter_index].name.capitalize()
        self.flash_message = f"FILTER: {name}"

    def prev_filter(self) -> None:
        self._filter_index = (self._filter_index - 1) % len(FILTER_CYCLE)
        name = FILTER_CYCLE[self._filter_index].name.capitalize()
        self.flash_message = f"FILTER: {name}"

    def zoom(self, factor: float) -> None:
        """Multiply current zoom by factor (clamped)."""
        self._zoom = float(np.clip(self._zoom * factor, self.ZOOM_MIN, self.ZOOM_MAX))
        self.flash_message = f"ZOOM: {int(self._zoom * 100)}%"

    def pan(self, dx: float, dy: float) -> None:
        """Shift the viewport by (dx, dy) pixels in source-image space."""
        self._pan_x += dx / self._zoom
        self._pan_y += dy / self._zoom
        self._clamp_pan()
        self.flash_message = "PANNING"

    def set_zoom_direct(self, scale: float) -> None:
        """Set zoom to an absolute factor (used by pinch gesture)."""
        self._zoom = float(np.clip(scale, self.ZOOM_MIN, self.ZOOM_MAX))
        self.flash_message = f"ZOOM: {int(self._zoom * 100)}%"

    # ── Render ─────────────────────────────────────────────────────────────────

    def render(self, target_w: int, target_h: int) -> np.ndarray:
        """
        Recompose the full editing pipeline and return a BGR frame sized
        (target_w × target_h) ready for display.

        Pipeline: original → brightness → filter → zoom/pan → fit to canvas
        """
        img = self._original.copy()

        # 1. Brightness adjustment
        if self._brightness != 0.0:
            img = np.clip(img.astype(np.float32) + self._brightness, 0, 255).astype(np.uint8)

        # 2. Filter
        img = _apply_filter(img, FILTER_CYCLE[self._filter_index])

        # 3. Zoom + pan crop
        img = self._apply_zoom_pan(img)

        # 4. Fit into target canvas with letterbox/pillarbox
        img = self._fit_to_canvas(img, target_w, target_h)

        return img

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _apply_zoom_pan(self, img: np.ndarray) -> np.ndarray:
        """Crop the image to simulate zoom + pan."""
        h, w = img.shape[:2]
        crop_w = int(w / self._zoom)
        crop_h = int(h / self._zoom)

        # Centre of the virtual viewport, offset by pan
        cx = w / 2.0 - self._pan_x
        cy = h / 2.0 - self._pan_y

        x1 = int(np.clip(cx - crop_w / 2, 0, w - crop_w))
        y1 = int(np.clip(cy - crop_h / 2, 0, h - crop_h))
        x2 = x1 + crop_w
        y2 = y1 + crop_h

        cropped = img[y1:y2, x1:x2]
        if cropped.size == 0:
            return img  # safety fallback
        return cropped

    def _fit_to_canvas(
        self,
        img:      np.ndarray,
        target_w: int,
        target_h: int,
    ) -> np.ndarray:
        """Scale image to fill target canvas while preserving aspect ratio."""
        h, w = img.shape[:2]
        scale = min(target_w / max(w, 1), target_h / max(h, 1))
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Create black canvas and centre
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x_off  = (target_w - new_w) // 2
        y_off  = (target_h - new_h) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
        return canvas

    def _clamp_pan(self) -> None:
        """Keep pan within image bounds (prevent panning beyond the original image)."""
        h, w = self._original.shape[:2]
        max_pan_x = (w / 2.0) * (1.0 - 1.0 / self._zoom)
        max_pan_y = (h / 2.0) * (1.0 - 1.0 / self._zoom)
        self._pan_x = float(np.clip(self._pan_x, -max_pan_x, max_pan_x))
        self._pan_y = float(np.clip(self._pan_y, -max_pan_y, max_pan_y))

    # ── State inspection ───────────────────────────────────────────────────────

    @property
    def current_filter_name(self) -> str:
        return FILTER_CYCLE[self._filter_index].name.capitalize()

    @property
    def zoom_level(self) -> float:
        return self._zoom

    @property
    def brightness_level(self) -> float:
        return self._brightness

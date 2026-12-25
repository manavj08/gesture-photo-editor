"""
editor.py — Non-destructive image editor
Pipeline: original → brightness → filter → rotation → zoom crop → canvas

Changes in this revision
------------------------
* Undo / redo stack (10 steps) — call undo() / redo() or send action via /apply_edit.
* Filter implementations expanded from single-line blocks to readable form.
* Blank lines added between every class method.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np


# ── Filter types ───────────────────────────────────────────────────────────────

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


FILTER_CYCLE: List[FilterType] = list(FilterType)


def _apply_filter(image: np.ndarray, ftype: FilterType) -> np.ndarray:
    if ftype == FilterType.NONE:
        return image.copy()

    if ftype == FilterType.GRAYSCALE:
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)

    if ftype == FilterType.SEPIA:
        kernel = np.array(
            [[0.272, 0.534, 0.131],
             [0.349, 0.686, 0.168],
             [0.393, 0.769, 0.189]],
            dtype=np.float32,
        )
        return np.clip(cv2.transform(image.astype(np.float32), kernel), 0, 255).astype(np.uint8)

    if ftype == FilterType.BLUR:
        return cv2.GaussianBlur(image, (15, 15), 0)

    if ftype == FilterType.SHARPEN:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(image, -1, kernel)

    if ftype == FilterType.EDGE:
        grey  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(grey, 50, 150)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    if ftype == FilterType.WARM:
        img = image.astype(np.float32)
        img[:, :, 2] = np.clip(img[:, :, 2] * 1.2, 0, 255)   # boost red
        img[:, :, 0] = np.clip(img[:, :, 0] * 0.8, 0, 255)   # reduce blue
        return img.astype(np.uint8)

    if ftype == FilterType.COOL:
        img = image.astype(np.float32)
        img[:, :, 0] = np.clip(img[:, :, 0] * 1.2, 0, 255)   # boost blue
        img[:, :, 2] = np.clip(img[:, :, 2] * 0.8, 0, 255)   # reduce red
        return img.astype(np.uint8)

    if ftype == FilterType.INVERT:
        return cv2.bitwise_not(image)

    return image.copy()


# ── Undo snapshot ──────────────────────────────────────────────────────────────

@dataclass
class _EditState:
    brightness:   float
    filter_index: int
    rotation_deg: float
    zoom:         float
    pan_x:        float
    pan_y:        float


# ── Editor ─────────────────────────────────────────────────────────────────────

class ImageEditor:

    BRIGHTNESS_MIN = -100.0
    BRIGHTNESS_MAX =  100.0
    ZOOM_MIN       =   1.0   # never zoom below fit-to-screen
    ZOOM_MAX       =   8.0
    UNDO_LIMIT     =  10

    def __init__(self, image_bgr: np.ndarray) -> None:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("ImageEditor: empty image")

        self._original:     np.ndarray = image_bgr.copy()
        self._brightness:   float      = 0.0
        self._filter_index: int        = 0
        self._rotation_deg: float      = 0.0
        self._zoom:         float      = 1.0
        self._pan_x:        float      = 0.0
        self._pan_y:        float      = 0.0
        self.flash_message: str        = ""

        self._undo_stack: Deque[_EditState] = deque(maxlen=self.UNDO_LIMIT)
        self._redo_stack: List[_EditState]  = []

    # ── Undo / redo ────────────────────────────────────────────────────────────

    def _snapshot(self) -> _EditState:
        return _EditState(
            brightness=self._brightness,
            filter_index=self._filter_index,
            rotation_deg=self._rotation_deg,
            zoom=self._zoom,
            pan_x=self._pan_x,
            pan_y=self._pan_y,
        )

    def _save_state(self) -> None:
        """Push current state onto undo stack; clears redo stack."""
        self._undo_stack.append(self._snapshot())
        self._redo_stack.clear()

    def _apply_state(self, state: _EditState) -> None:
        self._brightness   = state.brightness
        self._filter_index = state.filter_index
        self._rotation_deg = state.rotation_deg
        self._zoom         = state.zoom
        self._pan_x        = state.pan_x
        self._pan_y        = state.pan_y

    def undo(self) -> bool:
        if not self._undo_stack:
            self.flash_message = "NOTHING TO UNDO"
            return False
        self._redo_stack.append(self._snapshot())
        self._apply_state(self._undo_stack.pop())
        self.flash_message = "UNDO"
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            self.flash_message = "NOTHING TO REDO"
            return False
        self._undo_stack.append(self._snapshot())
        self._apply_state(self._redo_stack.pop())
        self.flash_message = "REDO"
        return True

    # ── Commands ───────────────────────────────────────────────────────────────

    def adjust_brightness(self, delta: float) -> None:
        self._save_state()
        self._brightness = float(
            np.clip(self._brightness + delta, self.BRIGHTNESS_MIN, self.BRIGHTNESS_MAX)
        )
        sign = "+" if delta >= 0 else ""
        self.flash_message = f"BRIGHTNESS: {sign}{int(self._brightness)}%"

    def next_filter(self) -> None:
        self._save_state()
        self._filter_index = (self._filter_index + 1) % len(FILTER_CYCLE)
        self.flash_message = f"FILTER: {FILTER_CYCLE[self._filter_index].name.capitalize()}"

    def prev_filter(self) -> None:
        self._save_state()
        self._filter_index = (self._filter_index - 1) % len(FILTER_CYCLE)
        self.flash_message = f"FILTER: {FILTER_CYCLE[self._filter_index].name.capitalize()}"

    def rotate(self, delta_deg: float) -> None:
        self._save_state()
        self._rotation_deg = (self._rotation_deg + delta_deg) % 360.0
        self.flash_message = f"ROTATE: {int(self._rotation_deg)}°"

    def zoom_at_point(self, factor: float, cursor_norm: Tuple[float, float]) -> None:
        """
        Zoom by `factor` centred on the cursor position.
        cursor_norm: (cx, cy) each in [0, 1] within the image panel.
        """
        old_zoom = self._zoom
        new_zoom = float(np.clip(old_zoom * factor, self.ZOOM_MIN, self.ZOOM_MAX))
        if new_zoom == old_zoom:
            return

        self._save_state()

        h, w = self._original.shape[:2]
        view_w = w / old_zoom
        view_h = h / old_zoom

        cx_img = w / 2.0 - self._pan_x
        cy_img = h / 2.0 - self._pan_y

        dx = (cursor_norm[0] - 0.5) * view_w
        dy = (cursor_norm[1] - 0.5) * view_h

        new_view_w = w / new_zoom
        new_view_h = h / new_zoom
        new_cx = cx_img + dx - (cursor_norm[0] - 0.5) * new_view_w
        new_cy = cy_img + dy - (cursor_norm[1] - 0.5) * new_view_h

        self._zoom  = new_zoom
        self._pan_x = w / 2.0 - new_cx
        self._pan_y = h / 2.0 - new_cy
        self._clamp_pan()
        self.flash_message = f"ZOOM: {int(self._zoom * 100)}%"

    def fit_to_screen(self) -> None:
        """Reset zoom to 1 (fit image to panel) and clear pan."""
        self._save_state()
        self._zoom  = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.flash_message = "FIT TO SCREEN"

    def reset(self) -> None:
        self._save_state()
        self._brightness   = 0.0
        self._filter_index = 0
        self._rotation_deg = 0.0
        self._zoom         = 1.0
        self._pan_x        = 0.0
        self._pan_y        = 0.0
        self.flash_message = "RESET"

    # ── Render ─────────────────────────────────────────────────────────────────

    def render(self, target_w: int, target_h: int) -> np.ndarray:
        img = self._original.copy()

        if self._brightness != 0.0:
            img = np.clip(img.astype(np.float32) + self._brightness, 0, 255).astype(np.uint8)

        img = _apply_filter(img, FILTER_CYCLE[self._filter_index])

        if self._rotation_deg != 0.0:
            img = self._rotate_image(img, self._rotation_deg)

        img = self._apply_zoom_pan(img)
        img = self._fit_canvas(img, target_w, target_h)
        return img

    def render_with_cursor(
        self,
        target_w: int,
        target_h: int,
        cursor_norm: Tuple[float, float],
    ) -> np.ndarray:
        """Render and draw a cursor dot at cursor_norm position."""
        img = self.render(target_w, target_h)
        cx  = int(cursor_norm[0] * target_w)
        cy  = int(cursor_norm[1] * target_h)
        cv2.circle(img, (cx, cy), 14, (0, 255, 0),  2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy),  4, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(
            img, "CURSOR", (cx + 16, cy - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA,
        )
        return img

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
        h, w   = img.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        M      = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
        cos    = abs(M[0, 0])
        sin    = abs(M[0, 1])
        nw     = int(h * sin + w * cos)
        nh     = int(h * cos + w * sin)
        M[0, 2] += nw / 2.0 - cx
        M[1, 2] += nh / 2.0 - cy
        return cv2.warpAffine(
            img, M, (nw, nh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    def _apply_zoom_pan(self, img: np.ndarray) -> np.ndarray:
        if self._zoom == 1.0 and self._pan_x == 0.0 and self._pan_y == 0.0:
            return img

        h, w = img.shape[:2]
        cw   = max(int(w / self._zoom), 1)
        ch   = max(int(h / self._zoom), 1)
        cx   = w / 2.0 - self._pan_x
        cy   = h / 2.0 - self._pan_y
        x1   = int(np.clip(cx - cw / 2, 0, w - cw))
        y1   = int(np.clip(cy - ch / 2, 0, h - ch))
        cropped = img[y1 : y1 + ch, x1 : x1 + cw]
        return cropped if cropped.size > 0 else img

    @staticmethod
    def _fit_canvas(img: np.ndarray, tw: int, th: int) -> np.ndarray:
        h, w    = img.shape[:2]
        scale   = min(tw / max(w, 1), th / max(h, 1))
        nw, nh  = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas  = np.zeros((th, tw, 3), dtype=np.uint8)
        xo = (tw - nw) // 2
        yo = (th - nh) // 2
        canvas[yo : yo + nh, xo : xo + nw] = resized
        return canvas

    def _clamp_pan(self) -> None:
        h, w = self._original.shape[:2]
        mx   = (w / 2.0) * (1.0 - 1.0 / self._zoom)
        my   = (h / 2.0) * (1.0 - 1.0 / self._zoom)
        self._pan_x = float(np.clip(self._pan_x, -mx, mx))
        self._pan_y = float(np.clip(self._pan_y, -my, my))

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def current_filter_name(self) -> str:
        return FILTER_CYCLE[self._filter_index].name.capitalize()

    @property
    def zoom_level(self) -> float:
        return self._zoom

    @property
    def rotation_deg(self) -> float:
        return self._rotation_deg

    @property
    def brightness_level(self) -> float:
        return self._brightness

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

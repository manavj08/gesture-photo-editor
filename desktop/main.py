"""
main.py
-------
Entry point for the Gesture-Controlled Photo Editor.

Layout
------
  ┌─────────────────────────────────────────────────────┐
  │  LEFT  40% │  RIGHT  60%                             │
  │  Webcam   │  Edited image                           │
  │  + skeleton│                                        │
  │           │                                         │
  ├───────────┴─────────────────────────────────────────┤
  │  STATUS BAR: gesture | action | debounce progress   │
  └─────────────────────────────────────────────────────┘

Controls
--------
  • Q key         → quit
  • L key         → load new image (file dialog)
  • Peace Sign ✌  → start save countdown (2 s hold → save)

Run
---
  python main.py
"""

from __future__ import annotations

import os
import sys
import time
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ── Guard: graceful import errors ────────────────────────────────────────────
try:
    import mediapipe  # noqa: F401
except ImportError:
    print("[ERROR] mediapipe not installed.  Run: pip install -r requirements.txt")
    sys.exit(1)

try:
    import tkinter as tk
    from tkinter import filedialog
    _TK_AVAILABLE = True
except ImportError:
    _TK_AVAILABLE = False

from hand_tracker  import HandTracker
from gesture_engine import Gesture, GestureEngine, GestureConfig, GESTURE_LABELS
from editor        import ImageEditor, FILTER_CYCLE


# ──────────────────────────────────────────────────────────────────────────────
# Constants & colour palette
# ──────────────────────────────────────────────────────────────────────────────

WIN_TITLE   = "Gesture Photo Editor"
WINDOW_W    = 1280
WINDOW_H    = 720
CAM_W_FRAC  = 0.40   # fraction of total width devoted to webcam panel
STATUS_H    = 50     # pixels for status bar
LEGEND_H    = 160    # pixels for gesture legend overlay

COL_BG      = (20,  20,  20)    # dark background
COL_WHITE   = (255, 255, 255)
COL_GREEN   = (50,  220,  50)
COL_YELLOW  = (20,  220, 220)
COL_RED     = (50,   50, 220)
COL_ORANGE  = (30,  165, 255)
COL_PURPLE  = (220,  50, 220)
COL_CYAN    = (220, 220,  50)

FONT        = cv2.FONT_HERSHEY_SIMPLEX
FONT_SMALL  = 0.45
FONT_MED    = 0.60
FONT_LARGE  = 0.80
THICKNESS   = 1
THICKNESS_B = 2

# Placeholder shown before an image is loaded
PLACEHOLDER_TEXT = "Press L to load an image"

GESTURE_LEGEND = [
    ("☝  Pointer",         "Cursor mode"),
    ("✌  Peace Sign (2s)", "Save image / exit"),
    ("👌  Pinch",           "Zoom in / out"),
    ("✌→  Two-Finger",     "Pan image"),
    ("✊  Fist (1s)",       "Grayscale filter"),
    ("🖐  Open Palm (1s)",  "Reset all edits"),
    ("🖐↑  Palm up",        "Brightness +10%"),
    ("🖐↓  Palm down",      "Brightness -10%"),
    ("✊→  Swipe Right",    "Next filter"),
    ("✊←  Swipe Left",     "Prev filter"),
]


# ──────────────────────────────────────────────────────────────────────────────
# File dialog helper (runs in a daemon thread to avoid blocking OpenCV)
# ──────────────────────────────────────────────────────────────────────────────

def _open_file_dialog() -> Optional[str]:
    """Show a Tkinter file dialog; return selected path or None."""
    if not _TK_AVAILABLE:
        print("[WARN] tkinter unavailable – drag-drop not supported")
        return None
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
            ("All files",   "*.*"),
        ],
    )
    root.destroy()
    return path if path else None


# ──────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────────────

def _text_with_bg(
    frame: np.ndarray,
    text:  str,
    x:     int,
    y:     int,
    font_scale: float = FONT_MED,
    fg:    tuple = COL_WHITE,
    bg:    tuple = COL_BG,
    thickness: int = THICKNESS,
) -> None:
    """Draw text with a filled background rectangle for legibility."""
    (tw, th), baseline = cv2.getTextSize(text, FONT, font_scale, thickness)
    pad = 4
    cv2.rectangle(frame, (x - pad, y - th - pad), (x + tw + pad, y + baseline + pad), bg, -1)
    cv2.putText(frame, text, (x, y), FONT, font_scale, fg, thickness, cv2.LINE_AA)


def _progress_bar(
    frame:    np.ndarray,
    x:        int,
    y:        int,
    w:        int,
    h:        int,
    progress: float,          # 0.0 – 1.0
    fg:       tuple = COL_GREEN,
    bg:       tuple = (50, 50, 50),
) -> None:
    cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
    fill_w = int(w * np.clip(progress, 0, 1))
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + h), fg, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), COL_WHITE, 1)


# ──────────────────────────────────────────────────────────────────────────────
# Main application class
# ──────────────────────────────────────────────────────────────────────────────

class GesturePhotoEditor:

    def __init__(self) -> None:
        # ── Camera ────────────────────────────────────────────────────────────
        self._cap = self._open_camera()

        # ── Core modules ──────────────────────────────────────────────────────
        self._tracker = HandTracker(max_hands=2)
        self._engine  = GestureEngine(GestureConfig())
        self._editor: Optional[ImageEditor] = None

        # ── UI geometry (computed once from WINDOW_W/H) ────────────────────────
        self._cam_w   = int(WINDOW_W * CAM_W_FRAC)
        self._img_w   = WINDOW_W - self._cam_w
        self._panel_h = WINDOW_H - STATUS_H

        # ── Flash message state ───────────────────────────────────────────────
        self._flash_text:  str   = ""
        self._flash_until: float = 0.0

        # ── Peace-sign save countdown state ───────────────────────────────────
        self._saving_countdown: bool  = False
        self._save_start:       float = 0.0
        self._save_duration:    float = 2.0   # seconds (matches peace_hold)

        # ── Pinch zoom: track the reference scale at the moment of pinch ──────
        self._pinch_base_zoom: float = 1.0
        self._in_pinch:        bool  = False

        # ── Dialog lock (prevents spawning multiple dialogs) ──────────────────
        self._dialog_open: bool = False

    # ── Camera setup ──────────────────────────────────────────────────────────

    def _open_camera(self) -> cv2.VideoCapture:
        for idx in range(4):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS,          30)
                print(f"[INFO] Camera opened at index {idx}")
                return cap
        print("[ERROR] No camera found.  Connect a webcam and retry.")
        sys.exit(1)

    # ── Image loading ──────────────────────────────────────────────────────────

    def _load_image(self, path: Optional[str] = None) -> None:
        if path is None:
            path = _open_file_dialog()
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            self._set_flash(f"Could not load: {Path(path).name}", duration=3.0, colour="red")
            return
        self._editor = ImageEditor(img)
        self._set_flash(f"Loaded: {Path(path).name}", duration=2.0)
        print(f"[INFO] Image loaded: {path} ({img.shape[1]}x{img.shape[0]})")

    # ── Flash messages ─────────────────────────────────────────────────────────

    def _set_flash(
        self,
        text:     str,
        duration: float = 1.5,
        colour:   str   = "green",
    ) -> None:
        self._flash_text  = text
        self._flash_until = time.monotonic() + duration
        self._flash_colour = colour

    # ── Save ──────────────────────────────────────────────────────────────────

    def _save_image(self) -> None:
        if self._editor is None:
            self._set_flash("No image loaded!", duration=2.0, colour="red")
            return
        rendered = self._editor.render(self._editor._original.shape[1],
                                       self._editor._original.shape[0])
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path(f"gesture_edit_{ts}.png")
        ok   = cv2.imwrite(str(path), rendered)
        if ok:
            self._set_flash(f"Saved → {path.name}", duration=3.0)
            print(f"[INFO] Image saved: {path.resolve()}")
        else:
            self._set_flash("Save failed!", duration=2.0, colour="red")

    # ── Gesture dispatch ───────────────────────────────────────────────────────

    def _handle_gesture(self, result: GestureEngine.UpdateResult) -> None:
        """
        Map an activated gesture to an editor command.
        Only called when result.activated == True.
        """
        g = result.gesture

        if self._editor is None and g not in (Gesture.PEACE_SIGN, Gesture.NEUTRAL):
            self._set_flash("Load an image first  (press L)", duration=1.5, colour="red")
            return

        if g == Gesture.FIST:
            self._editor.apply_grayscale()

        elif g == Gesture.OPEN_PALM:
            self._editor.reset()

        elif g == Gesture.BRIGHTNESS_UP:
            self._editor.adjust_brightness(+10)

        elif g == Gesture.BRIGHTNESS_DOWN:
            self._editor.adjust_brightness(-10)

        elif g == Gesture.SWIPE_RIGHT:
            self._editor.next_filter()

        elif g == Gesture.SWIPE_LEFT:
            self._editor.prev_filter()

        elif g == Gesture.TWO_FINGER_PAN:
            dx, dy = result.pan_delta
            self._editor.pan(-dx, -dy)  # invert: moving hand right → image moves left

        elif g == Gesture.PINCH:
            if not self._in_pinch:
                self._pinch_base_zoom = self._editor.zoom_level
                self._in_pinch = True
            new_zoom = self._pinch_base_zoom * result.pinch_scale
            self._editor.set_zoom_direct(new_zoom)

        elif g == Gesture.PEACE_SIGN:
            if not self._saving_countdown:
                self._saving_countdown = True
                self._save_start       = time.monotonic()
            # Countdown is drawn in _draw_status; actual save fires when done

        if g != Gesture.PINCH:
            self._in_pinch = False

        # Push editor's own flash message
        if self._editor and self._editor.flash_message:
            self._set_flash(self._editor.flash_message)
            self._editor.flash_message = ""

    # ── Save countdown tick ────────────────────────────────────────────────────

    def _tick_save_countdown(self, gesture: Gesture) -> None:
        if not self._saving_countdown:
            return
        if gesture != Gesture.PEACE_SIGN:
            # Peace sign released – cancel
            self._saving_countdown = False
            return
        elapsed = time.monotonic() - self._save_start
        if elapsed >= self._save_duration:
            self._saving_countdown = False
            self._save_image()

    # ── Frame rendering ────────────────────────────────────────────────────────

    def _build_frame(
        self,
        cam_frame_annotated: np.ndarray,
        gesture:             Gesture,
        debounce_progress:   float,
        now:                 float,
    ) -> np.ndarray:
        """Compose the full display frame from sub-panels."""
        canvas = np.zeros((WINDOW_H, WINDOW_W, 3), dtype=np.uint8)
        canvas[:] = COL_BG

        # ── Left: webcam panel ─────────────────────────────────────────────────
        cam_resized = cv2.resize(cam_frame_annotated, (self._cam_w, self._panel_h))
        # Mirror horizontally for intuitive self-view
        cam_resized = cv2.flip(cam_resized, 1)
        canvas[:self._panel_h, :self._cam_w] = cam_resized

        # ── Right: image panel ─────────────────────────────────────────────────
        if self._editor is not None:
            img_rendered = self._editor.render(self._img_w, self._panel_h)
        else:
            img_rendered = self._placeholder_panel()
        canvas[:self._panel_h, self._cam_w:] = img_rendered

        # ── Divider line ───────────────────────────────────────────────────────
        cv2.line(canvas, (self._cam_w, 0), (self._cam_w, self._panel_h), COL_WHITE, 1)

        # ── Status bar ─────────────────────────────────────────────────────────
        self._draw_status(canvas, gesture, debounce_progress, now)

        # ── Gesture legend overlay (top-right of webcam panel) ─────────────────
        self._draw_legend(canvas)

        # ── Flash message ──────────────────────────────────────────────────────
        if now < self._flash_until:
            self._draw_flash(canvas, now)

        # ── Pointer dot ───────────────────────────────────────────────────────
        # (MediaPipe skeleton already drawn; just add label)
        if gesture == Gesture.POINTER:
            _text_with_bg(canvas, "POINTER", 10, self._panel_h - 10,
                          fg=COL_GREEN, bg=(0, 80, 0))

        return canvas

    def _placeholder_panel(self) -> np.ndarray:
        panel = np.zeros((self._panel_h, self._img_w, 3), dtype=np.uint8)
        panel[:] = (35, 35, 35)
        tw, th = cv2.getTextSize(PLACEHOLDER_TEXT, FONT, FONT_MED, THICKNESS)[0]
        x = (self._img_w - tw) // 2
        y = (self._panel_h + th) // 2
        cv2.putText(panel, PLACEHOLDER_TEXT, (x, y), FONT, FONT_MED,
                    (120, 120, 120), THICKNESS, cv2.LINE_AA)
        return panel

    def _draw_status(
        self,
        canvas:           np.ndarray,
        gesture:          Gesture,
        debounce_progress: float,
        now:              float,
    ) -> None:
        """Draw the status bar at the bottom of the canvas."""
        y0 = self._panel_h
        # Background strip
        cv2.rectangle(canvas, (0, y0), (WINDOW_W, WINDOW_H), (10, 10, 10), -1)
        cv2.line(canvas, (0, y0), (WINDOW_W, y0), COL_WHITE, 1)

        # Gesture label
        label = GESTURE_LABELS.get(gesture, "—")
        _text_with_bg(canvas, f"Gesture: {label}", 10, y0 + 30,
                      fg=COL_YELLOW, bg=(10, 10, 10))

        # Editor state
        if self._editor:
            info = (f"Filter: {self._editor.current_filter_name}  |  "
                    f"Zoom: {int(self._editor.zoom_level * 100)}%  |  "
                    f"Brightness: {int(self._editor.brightness_level):+d}")
            _text_with_bg(canvas, info, 230, y0 + 30,
                          fg=COL_WHITE, bg=(10, 10, 10), font_scale=FONT_SMALL)

        # Debounce progress bar
        bar_x = WINDOW_W - 220
        bar_y = y0 + 18
        _text_with_bg(canvas, "Hold:", bar_x - 45, bar_y + 12,
                      fg=(180, 180, 180), bg=(10, 10, 10), font_scale=FONT_SMALL)
        _progress_bar(canvas, bar_x, bar_y, 200, 14, debounce_progress)

        # Save countdown indicator
        if self._saving_countdown:
            elapsed   = now - self._save_start
            remaining = max(0, self._save_duration - elapsed)
            save_msg  = f"SAVING IN {remaining:.1f}s"
            _text_with_bg(canvas, save_msg, WINDOW_W // 2 - 80, y0 + 32,
                          fg=COL_RED, bg=(10, 10, 10), font_scale=FONT_MED,
                          thickness=THICKNESS_B)

        # Key hints
        _text_with_bg(canvas, "Q: Quit   L: Load image",
                      WINDOW_W - 200, WINDOW_H - 8,
                      fg=(100, 100, 100), bg=(10, 10, 10), font_scale=0.38)

    def _draw_legend(self, canvas: np.ndarray) -> None:
        """Small semi-transparent gesture legend in the bottom-left of webcam panel."""
        x0, y0 = 5, self._panel_h - LEGEND_H - 5
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0),
                      (x0 + self._cam_w - 10, y0 + LEGEND_H), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)
        cv2.putText(canvas, "— Gestures —", (x0 + 5, y0 + 14),
                    FONT, FONT_SMALL, (180, 180, 180), 1, cv2.LINE_AA)
        for i, (gname, gaction) in enumerate(GESTURE_LEGEND):
            yt = y0 + 28 + i * 13
            cv2.putText(canvas, f"{gname}",
                        (x0 + 5, yt), FONT, 0.38, COL_CYAN, 1, cv2.LINE_AA)
            cv2.putText(canvas, f" → {gaction}",
                        (x0 + 130, yt), FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

    def _draw_flash(self, canvas: np.ndarray, now: float) -> None:
        alpha  = min(1.0, (self._flash_until - now) / 0.3)  # fade out in last 300ms
        colour = {
            "green":  COL_GREEN,
            "red":    COL_RED,
            "orange": COL_ORANGE,
        }.get(getattr(self, "_flash_colour", "green"), COL_GREEN)

        overlay = canvas.copy()
        fw, _ = cv2.getTextSize(self._flash_text, FONT, FONT_LARGE, THICKNESS_B)[0]
        fx = (WINDOW_W - fw) // 2
        fy = self._panel_h // 2
        cv2.putText(overlay, self._flash_text, (fx, fy),
                    FONT, FONT_LARGE, colour, THICKNESS_B, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)

    # ── Main loop ──────────────────────────────────────────────────────────────

    def run(self) -> None:
        print("[INFO] Starting Gesture Photo Editor")
        print("[INFO] Press L to load an image, Q to quit")

        # Attempt to show the window before loading anything
        cv2.namedWindow(WIN_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_TITLE, WINDOW_W, WINDOW_H)

        # Optionally auto-load image passed as CLI arg
        if len(sys.argv) > 1:
            self._load_image(sys.argv[1])

        try:
            while True:
                now = time.monotonic()

                # ── Capture frame ──────────────────────────────────────────────
                ret, raw_frame = self._cap.read()
                if not ret:
                    print("[WARN] Camera read failed – retrying…")
                    time.sleep(0.05)
                    continue

                # ── Detect hands ───────────────────────────────────────────────
                lm_sets, annotated = self._tracker.process(raw_frame)

                # ── Update gesture engine ──────────────────────────────────────
                h, w = raw_frame.shape[:2]
                result = self._engine.update(lm_sets, (w, h))

                if result.activated:
                    self._handle_gesture(result)

                # Save countdown tick (even without a new activation)
                self._tick_save_countdown(self._engine.current_gesture)

                # ── Build display frame ────────────────────────────────────────
                display = self._build_frame(
                    annotated,
                    self._engine.current_gesture,
                    self._engine.debounce_progress,
                    now,
                )

                cv2.imshow(WIN_TITLE, display)

                # ── Key handling ───────────────────────────────────────────────
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:   # Q or ESC
                    break
                elif key == ord("l") or key == ord("L"):
                    if not self._dialog_open:
                        self._dialog_open = True
                        # Run dialog in a daemon thread so the camera loop continues
                        def _dialog_thread():
                            self._load_image()
                            self._dialog_open = False
                        t = threading.Thread(target=_dialog_thread, daemon=True)
                        t.start()

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        print("[INFO] Shutting down…")
        self._tracker.close()
        self._cap.release()
        cv2.destroyAllWindows()


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = GesturePhotoEditor()
    app.run()

# Gesture Photo Editor

Touch-free photo editor powered by **MediaPipe Hand Landmarker** and **OpenCV**, packaged in two editions:

- desktop/ — Standalone split-pane OpenCV desktop application (main.py) with real-time hand skeleton tracking.
- web/ — Browser-based Flask application (pp.py, 	emplates/, static/) with live webcam gesture controls and on-screen editing tools.

## Features
- Gesture recognition with debouncing: pinch cursor/zoom, open-palm fit-to-screen, thumbs-up/down brightness (+/-10%), L-shape filter cycling, fist+wrist rotation, and save countdown.
- 9 non-destructive filters: None, Grayscale, Sepia, Blur, Sharpen, Edge, Warm, Cool, and Invert.

## Quick Start
```bash
# Desktop edition
cd desktop && pip install -r requirements.txt && python main.py

# Web edition
cd web && pip install -r requirements.txt && python app.py
```
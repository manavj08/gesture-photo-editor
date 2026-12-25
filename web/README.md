# Gesture-Controlled Photo Editor — Web App

A Flask-powered web version of the gesture-controlled photo editor.  
Use your webcam and hand gestures **or** the on-screen buttons to edit images directly in the browser.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> MediaPipe will automatically download the `hand_landmarker.task` model (~9 MB) on first run.

### 2. Run the server

```bash
python app.py
```

### 3. Open your browser

```
http://localhost:5000
```

---

## Features

| Gesture | Action |
|---|---|
| 🤏 Pinch (hold) | Cursor mode |
| 🤏 Pinch + spread fingers | Zoom in at cursor |
| 🖐 Open Palm (1 s) | Fit image to screen |
| 👍 Thumb Up ↑ | Brightness +10 % |
| 👍 Thumb Up ↓ | Brightness −10 % |
| L-shape → right | Next filter |
| L-shape ← left | Prev filter |
| ✊ Fist + wrist rotate | Rotate image |
| 🤘 Rock sign (2 s) | Save image |

**Filters available:** None · Grayscale · Sepia · Blur · Sharpen · Edge · Warm · Cool · Invert

---

## Project Structure

```
gesture_web_app/
├── app.py              ← Flask backend (API + sessions)
├── editor.py           ← Non-destructive image editor
├── gesture_engine.py   ← Gesture → action classifier
├── hand_tracker.py     ← MediaPipe hand landmark wrapper
├── requirements.txt
├── templates/
│   └── index.html      ← Single-page UI
├── uploads/            ← Temp upload storage
└── outputs/            ← Saved edited images
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET  | `/`                | Web UI |
| POST | `/upload`          | Upload image → returns `session_id` |
| POST | `/process_frame`   | Send webcam frame (base64) → gesture + rendered image |
| POST | `/apply_edit`      | Apply manual edit action |
| POST | `/save/<sid>`      | Save current edit → download URL |
| GET  | `/download/<name>` | Download saved file |
| GET  | `/health`          | Health check |

---

## Notes

- Sessions expire after **1 hour** of inactivity; a maximum of **20 concurrent sessions** are kept.
- The gesture detection runs at ~8 fps over the network to stay responsive; for local use this is more than sufficient.
- For best gesture recognition, use a well-lit environment and keep your hand clearly visible in the webcam frame.

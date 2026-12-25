"""
app.py — Flask backend for Gesture-Controlled Photo Editor Web App

Architecture note
-----------------
Gesture classification runs entirely in the browser via MediaPipe Tasks Vision
JS SDK.  hand_tracker.py and gesture_engine.py are desktop-only components and
are NOT imported here.  /process_frame has been removed; the single source of
truth for gestures is the JS classifier.

Usage:
    python app.py                  # HTTP  on :5000
    python app.py --https          # HTTPS on :5443
    python app.py --https --port 443
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from editor import FILTER_CYCLE, ImageEditor

# ── App ────────────────────────────────────────────────────────────────────────

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

UPLOAD_FOLDER = Path("uploads");  UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER = Path("outputs");  OUTPUT_FOLDER.mkdir(exist_ok=True)

MAX_SESSIONS    = 20
SESSION_TTL     = 3600   # seconds

# Allowed image types for upload
_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif"}
_ALLOWED_MIMETYPES  = {
    "image/jpeg", "image/png", "image/gif",
    "image/bmp",  "image/webp", "image/tiff",
}

# Per-session rate limiting for /apply_edit (max 20 req/s = 50 ms min gap)
_APPLY_MIN_INTERVAL = 0.05   # seconds
_apply_last: Dict[str, float] = {}


# ── Session ────────────────────────────────────────────────────────────────────

class Session:
    def __init__(self, image_bgr: np.ndarray) -> None:
        self.id        = str(uuid.uuid4())[:8]
        self.editor    = ImageEditor(image_bgr)
        self.last_used = time.time()


sessions: Dict[str, Session] = {}


def _sess(sid: str) -> Optional[Session]:
    s = sessions.get(sid)
    if s:
        s.last_used = time.time()
    return s


def _evict() -> None:
    now  = time.time()
    dead = [k for k, v in sessions.items() if now - v.last_used > SESSION_TTL]
    for k in dead:
        del sessions[k]
        _apply_last.pop(k, None)

    if len(sessions) > MAX_SESSIONS:
        oldest = sorted(sessions.items(), key=lambda x: x[1].last_used)
        for k, _ in oldest[: len(sessions) - MAX_SESSIONS]:
            del sessions[k]
            _apply_last.pop(k, None)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _bgr_b64(img: np.ndarray, q: int = 82) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode()


def _b64_bgr(data: str) -> np.ndarray:
    raw = base64.b64decode(data.split(",")[-1])
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _editor_state(editor: ImageEditor) -> dict:
    return {
        "filter":     editor.current_filter_name,
        "zoom":       round(editor.zoom_level * 100),
        "rotation":   round(editor.rotation_deg),
        "brightness": int(editor.brightness_level),
        "can_undo":   editor.can_undo,
        "can_redo":   editor.can_redo,
    }


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({"status": "ok", "sessions": len(sessions)})


@app.route("/")
def index():
    return send_from_directory("templates", "index.html")


@app.route("/upload", methods=["POST"])
def upload():
    _evict()

    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "No image provided"}), 400

    # ── File extension validation ──────────────────────────────────────────────
    filename = f.filename or ""
    ext      = Path(filename).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type '{ext}'. Allowed: jpg, png, gif, bmp, webp, tiff"}), 400

    # ── MIME type validation ───────────────────────────────────────────────────
    content_type = (f.content_type or "").split(";")[0].strip().lower()
    if content_type and content_type not in _ALLOWED_MIMETYPES:
        return jsonify({"error": f"Unsupported MIME type '{content_type}'"}), 400

    # ── Decode and resize ──────────────────────────────────────────────────────
    data = np.frombuffer(f.read(), dtype=np.uint8)
    img  = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Could not decode image — file may be corrupt"}), 400

    h, w = img.shape[:2]
    if max(h, w) > 2048:
        scale = 2048 / max(h, w)
        img   = cv2.resize(img, (int(w * scale), int(h * scale)))

    s               = Session(img)
    sessions[s.id]  = s

    return jsonify({
        "session_id": s.id,
        "preview":    _bgr_b64(s.editor.render(800, 600)),
        "width":      img.shape[1],
        "height":     img.shape[0],
    })


@app.route("/session/<sid>")
def session_info(sid: str):
    """Return current editor state for a session — used to restore after page refresh."""
    s = _sess(sid)
    if s is None:
        return jsonify({"error": "Session not found or expired"}), 404

    iw = int(request.args.get("w", 800))
    ih = int(request.args.get("h", 600))

    return jsonify({
        "session_id":  s.id,
        "preview":     _bgr_b64(s.editor.render(iw, ih)),
        "editor_state": _editor_state(s.editor),
    })


@app.route("/apply_edit", methods=["POST"])
def apply_edit():
    body     = request.get_json(force=True)
    sid      = body.get("session_id", "")
    action   = body.get("action", "")
    render_w = int(body.get("render_w", 700))
    render_h = int(body.get("render_h", 500))

    s = _sess(sid)
    if s is None:
        return jsonify({"error": "Session not found"}), 404
    if not s.editor:
        return jsonify({"error": "No image loaded"}), 400

    # ── Per-session rate limit ─────────────────────────────────────────────────
    now  = time.time()
    last = _apply_last.get(sid, 0.0)
    if now - last < _APPLY_MIN_INTERVAL:
        return jsonify({"error": "Too many requests"}), 429
    _apply_last[sid] = now

    # ── Dispatch ───────────────────────────────────────────────────────────────
    if action == "brightness_up":
        s.editor.adjust_brightness(+2)

    elif action == "brightness_down":
        s.editor.adjust_brightness(-2)

    elif action == "set_brightness":
        target = float(body.get("value", 0))
        delta  = target - s.editor.brightness_level
        if abs(delta) > 0.5:
            s.editor.adjust_brightness(delta)

    elif action == "filter_next":
        s.editor.next_filter()

    elif action == "filter_prev":
        s.editor.prev_filter()

    elif action == "set_filter":
        idx  = int(body.get("index", 0)) % len(FILTER_CYCLE)
        cur  = s.editor._filter_index
        diff = idx - cur
        if diff > 0:
            for _ in range(diff):  s.editor.next_filter()
        elif diff < 0:
            for _ in range(-diff): s.editor.prev_filter()
        s.editor.flash_message = f"FILTER: {FILTER_CYCLE[idx].name.capitalize()}"

    elif action == "rotate_cw":
        s.editor.rotate(+15)

    elif action == "rotate_ccw":
        s.editor.rotate(-15)

    elif action == "rotate_raw":
        delta = float(body.get("delta", 0))
        if abs(delta) > 0.1:
            s.editor.rotate(delta)

    elif action == "zoom_in":
        s.editor.zoom_at_point(1.25, (0.5, 0.5))

    elif action == "zoom_out":
        s.editor.zoom_at_point(0.8, (0.5, 0.5))

    elif action == "zoom_gesture":
        zoom_delta = float(body.get("zoom_delta", 1.0))
        cx = float(body.get("cursor_x", 0.5))
        cy = float(body.get("cursor_y", 0.5))
        s.editor.zoom_at_point(zoom_delta, (cx, cy))

    elif action == "fit":
        s.editor.fit_to_screen()

    elif action == "reset":
        s.editor.reset()

    elif action == "undo":
        s.editor.undo()

    elif action == "redo":
        s.editor.redo()

    msg = s.editor.flash_message or action.replace("_", " ").upper()
    s.editor.flash_message = ""

    return jsonify({
        "rendered":     _bgr_b64(s.editor.render(render_w, render_h)),
        "flash_msg":    msg,
        "editor_state": _editor_state(s.editor),
    })


@app.route("/save/<sid>", methods=["POST"])
def save_image(sid: str):
    s = _sess(sid)
    if s is None:
        return jsonify({"error": "Session not found"}), 404
    if not s.editor:
        return jsonify({"error": "No image loaded"}), 400

    oh, ow   = s.editor._original.shape[:2]
    rendered = s.editor.render(ow, oh)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    name     = f"gesture_edit_{ts}.png"
    cv2.imwrite(str(OUTPUT_FOLDER / name), rendered)
    return jsonify({"filename": name, "url": f"/download/{name}"})


@app.route("/download/<filename>")
def download(filename: str):
    return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)


# ── HTTPS cert helper ──────────────────────────────────────────────────────────

def _ssl_context():
    cert, key = Path("cert.pem"), Path("key.pem")
    if cert.exists() and key.exists():
        print("[HTTPS] Using existing cert.pem / key.pem")
        return (str(cert), str(key))

    print("[HTTPS] Generating self-signed certificate …")
    try:
        import datetime as dt
        import ipaddress
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        pk   = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, u"localhost")])
        certificate = (
            x509.CertificateBuilder()
            .subject_name(name).issuer_name(name)
            .public_key(pk.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(dt.datetime.utcnow())
            .not_valid_after(dt.datetime.utcnow() + dt.timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([
                x509.DNSName(u"localhost"),
                x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
            ]), critical=False)
            .sign(pk, hashes.SHA256())
        )
        cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
        key.write_bytes(pk.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        ))
        print(f"[HTTPS] Saved cert.pem and key.pem  →  {cert.resolve()}")
        return (str(cert), str(key))
    except ImportError:
        print("[HTTPS] ERROR: 'cryptography' package missing.")
        print("        Install it:  pip install cryptography")
        raise


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--https", action="store_true", help="Enable HTTPS with self-signed cert")
    ap.add_argument("--port",  type=int, default=None)
    args = ap.parse_args()

    use_https = args.https
    port      = args.port or (5443 if use_https else 5000)
    proto     = "https" if use_https else "http"

    print("=" * 58)
    print("  Gesture Photo Editor — Web App")
    print(f"  Open {proto}://localhost:{port}")
    if use_https:
        print("  Browser will show a cert warning — click Advanced → Proceed.")
    print("=" * 58)

    ssl_ctx = _ssl_context() if use_https else None
    app.run(host="0.0.0.0", port=port, debug=False, ssl_context=ssl_ctx)

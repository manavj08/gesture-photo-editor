/**
 * app.js — Gesture Photo Editor (web client)
 *
 * Key changes from original
 * ─────────────────────────
 * • CONFIG object centralises every magic number (thresholds, timings, etc.)
 * • window.__SID removed; SID is a plain module-scoped let.
 * • Camera aspect-ratio operator-precedence bug fixed.
 * • sessionStorage restores the session across page refreshes.
 * • Undo / redo (Ctrl+Z / Ctrl+Shift+Z) wired to /apply_edit.
 * • Zoom-out gesture added: closing pinch (negative slope) triggers zoom out.
 * • Onboarding overlay shown on first visit; stored in localStorage.
 */

import { HandLandmarker, FilesetResolver }
  from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

// ─────────────────────────────────────────────────────────────────────────────
// CONFIG — single source of truth for all numeric thresholds
// ─────────────────────────────────────────────────────────────────────────────

const CONFIG = Object.freeze({

  // ── Classifier ─────────────────────────────────────────────────────────────
  PINCH_DIST:           0.22,   // thumb-index normalised dist → pinch pose
  SPREAD_THUMB_REACH:   0.30,   // min thumb spread for SPREAD_HAND (open palm)
  L_ANGLE_MIN:          60,
  L_ANGLE_MAX:          130,
  L_THUMB_LEN_MIN:      0.28,
  L_THUMB_REACH_MIN:    0.28,
  THUMBS_UP_DIST_MIN:   0.35,
  THUMBS_DOWN_DIST_MIN: 0.35,
  THUMBS_UP_ABOVE:      0.25,   // normalised units thumb must clear wrist upward
  THUMBS_DOWN_BELOW:    0.20,
  ROCK_THUMB_IDX_MIN:   0.30,
  SPIDER_THUMB_PINKY:   0.50,

  // ── Finger extension / curl ────────────────────────────────────────────────
  EXT_MARGIN:   0.12,
  CURL_MARGIN:  0.04,
  PIP_STRAIGHT: 148,
  PIP_BENT:     105,

  // ── In-mode pinch ──────────────────────────────────────────────────────────
  MODE_PINCH_ON:  0.24,
  MODE_PINCH_OFF: 0.38,

  // ── Outer pinch / zoom machine ─────────────────────────────────────────────
  OP_ENTER_DIST:   0.28,
  OP_EXIT_DIST:    0.75,
  OP_EXIT_FRAMES:  6,
  OP_WINDOW:       8,
  OP_SLOPE_MIN:    0.004,   // min regression slope magnitude to trigger zoom
  OP_R2_MIN:       0.40,
  OP_EMA_ALPHA:    0.50,
  OP_COOLDOWN_SEC: 1.0,

  // ── Gesture timing ─────────────────────────────────────────────────────────
  HOLD_DEFAULT_SEC:  0.40,
  HOLD_ROCK_SEC:     2.0,
  HOLD_SPIDER_SEC:   1.0,
  ACT_COOLDOWN_SEC:  0.15,

  // ── Smoothing ──────────────────────────────────────────────────────────────
  EMA_CENTROID: 0.35,
  EMA_CURSOR:   0.50,
  EMA_PALM:     0.38,

  // ── History ────────────────────────────────────────────────────────────────
  HIST_FRAMES: 6,

  // ── Sync ───────────────────────────────────────────────────────────────────
  SYNC_INTERVAL_MS: 180,
  FILTER_TAP_CD:    0.25,
  BRIGHT_RANGE:     200,   // total range −100…+100
});


// ─────────────────────────────────────────────────────────────────────────────
// Landmark indices
// ─────────────────────────────────────────────────────────────────────────────

const W=0,
  TH_CMC=1, TH_MCP=2, TH_IP=3,  TH_TIP=4,
  IX_MCP=5, IX_PIP=6, IX_DIP=7,  IX_TIP=8,
  MD_MCP=9, MD_PIP=10,MD_DIP=11, MD_TIP=12,
  RG_MCP=13,RG_PIP=14,RG_DIP=15, RG_TIP=16,
  PK_MCP=17,PK_PIP=18,PK_DIP=19, PK_TIP=20;

const CONN = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [0,9],[9,10],[10,11],[11,12],
  [0,13],[13,14],[14,15],[15,16],
  [0,17],[17,18],[18,19],[19,20],
  [5,9],[9,13],[13,17],
];
const TIPS = new Set([4, 8, 12, 16, 20]);

const LM_COL = [
  '#00c8ff',
  '#ffb432','#ffb432','#ffb432','#ffb432',
  '#32ff64','#32ff64','#32ff64','#32ff64',
  '#32b4ff','#32b4ff','#32b4ff','#32b4ff',
  '#ff50c8','#ff50c8','#ff50c8','#ff50c8',
  '#c850ff','#c850ff','#c850ff','#c850ff',
];

const FILTERS = ['None','Grayscale','Sepia','Blur','Sharpen','Edge','Warm','Cool','Invert'];


// ─────────────────────────────────────────────────────────────────────────────
// DOM refs
// ─────────────────────────────────────────────────────────────────────────────

const video     = document.getElementById('raw-video');
const camCv     = document.getElementById('cam-canvas');
const camCtx    = camCv.getContext('2d');
const ovCv      = document.getElementById('ov-canvas');
const ovCtx     = ovCv.getContext('2d');
const ia        = document.getElementById('ia');
const ib        = document.getElementById('ib');
const ph        = document.getElementById('ph');
const flashEl   = document.getElementById('flash');
const ibar      = document.getElementById('ibar');
const sfill     = document.getElementById('sfill');
const toast     = document.getElementById('toast');
const gname     = document.getElementById('gname');
const dbf       = document.getElementById('dbf');
const pS        = document.getElementById('p-s');
const pC        = document.getElementById('p-c');
const pMP       = document.getElementById('p-mp');
const pFPS      = document.getElementById('p-fps');
const pMode     = document.getElementById('p-mode');
const modeBadge = document.getElementById('mode-badge');


// ─────────────────────────────────────────────────────────────────────────────
// State
// ─────────────────────────────────────────────────────────────────────────────

let SID      = null;   // session ID — no window.__SID alias
let stream   = null;
let running  = false;
let detector = null;
let lastTs   = 0;
let activeImg= 'a';
let fpsN     = 0;
let fpsT     = performance.now();
let smoothC  = null;

// Cursor (index tip, display-space 0–1)
let cursorX = 0.5, cursorY = 0.5, cursorInited = false;

// Mode
let mode = 'NONE'; // 'NONE' | 'BRIGHTNESS' | 'FILTER'

// In-mode pinch
let isPinching = false, wasPinching = false;

// Brightness drag
let pinchStartY = null, pinchLastY = null;

// Filter hover & tap
let filterHoverIdx = -1, filterTapTs = 0;

// Filter scrub (drag when not on strip)
let pinchStartX = null, pinchLastX = null;

// LOCAL mirrors — updated immediately, synced to server on interval
let localBrightness = 0;
let localFilterIdx  = 0;
let pendingBrightSync = false;
let pendingFilterSync = false;
let lastSyncTs = 0;

// Gesture engine
let history = [], steadyG = 'NEUTRAL', steadyStart = 0, lastActTs = 0;
let smoothPalmAngle = null, palmAngleLast = null;
let savingRock = false, rockStart = 0;

// Outer pinch machine (zoom, mode=NONE only)
let oPinchState    = 'IDLE';
let oPinchDist     = null;
let oPinchWin      = [];
let oPinchExit     = 0;
let oPinchCoolUntil= 0;
let oPinchCursor   = [0.5, 0.5];
let oPinchActive   = false;


// ─────────────────────────────────────────────────────────────────────────────
// Geometry helpers
// ─────────────────────────────────────────────────────────────────────────────

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function angleBetween(v1, v2) {
  const d = v1[0]*v2[0] + v1[1]*v2[1];
  const n = Math.hypot(...v1) * Math.hypot(...v2);
  return n < 1e-6 ? 0 : Math.acos(Math.max(-1, Math.min(1, d/n))) * 180 / Math.PI;
}

function pipAngle(lm, mcp, pip, tip) {
  const b = [lm[pip].x, lm[pip].y];
  return angleBetween(
    [lm[mcp].x - b[0], lm[mcp].y - b[1]],
    [lm[tip].x - b[0], lm[tip].y - b[1]],
  );
}

function handScale(lm) {
  return Math.max(dist([lm[W].x, lm[W].y], [lm[MD_MCP].x, lm[MD_MCP].y]), 1e-4);
}

function palmAngleDeg(lm) {
  return Math.atan2(lm[MD_MCP].y - lm[W].y, lm[MD_MCP].x - lm[W].x) * 180 / Math.PI;
}

function centroid(lm) {
  return [
    lm.reduce((s, p) => s + p.x, 0) / lm.length,
    lm.reduce((s, p) => s + p.y, 0) / lm.length,
  ];
}

function ema2(prev, cur, a = CONFIG.EMA_CENTROID) {
  return prev
    ? [a*cur[0] + (1-a)*prev[0], a*cur[1] + (1-a)*prev[1]]
    : cur;
}


// ─────────────────────────────────────────────────────────────────────────────
// Finger detectors
// ─────────────────────────────────────────────────────────────────────────────

function isExt(lm, mcp, pip, dip, tip, sc) {
  const w = [lm[W].x, lm[W].y];
  return (
    dist(w, [lm[tip].x, lm[tip].y]) / sc >
    dist(w, [lm[pip].x, lm[pip].y]) / sc + CONFIG.EXT_MARGIN
    && pipAngle(lm, mcp, pip, tip) > CONFIG.PIP_STRAIGHT
  );
}

function isCurl(lm, mcp, pip, dip, tip, sc) {
  const w = [lm[W].x, lm[W].y];
  return (
    dist(w, [lm[tip].x, lm[tip].y]) / sc <
    dist(w, [lm[mcp].x, lm[mcp].y]) / sc + CONFIG.CURL_MARGIN
    && pipAngle(lm, mcp, pip, tip) < CONFIG.PIP_BENT
  );
}


// ─────────────────────────────────────────────────────────────────────────────
// Classifier
// ─────────────────────────────────────────────────────────────────────────────

function classify(lm) {
  const sc   = handScale(lm);
  const idxE = isExt(lm, IX_MCP, IX_PIP, IX_DIP, IX_TIP, sc);
  const midE = isExt(lm, MD_MCP, MD_PIP, MD_DIP, MD_TIP, sc);
  const rngE = isExt(lm, RG_MCP, RG_PIP, RG_DIP, RG_TIP, sc);
  const pnkE = isExt(lm, PK_MCP, PK_PIP, PK_DIP, PK_TIP, sc);
  const idxC = isCurl(lm, IX_MCP, IX_PIP, IX_DIP, IX_TIP, sc);
  const midC = isCurl(lm, MD_MCP, MD_PIP, MD_DIP, MD_TIP, sc);
  const rngC = isCurl(lm, RG_MCP, RG_PIP, RG_DIP, RG_TIP, sc);
  const pnkC = isCurl(lm, PK_MCP, PK_PIP, PK_DIP, PK_TIP, sc);
  const allC = idxC && midC && rngC && pnkC;

  const thumbIdxD     = dist([lm[TH_TIP].x, lm[TH_TIP].y], [lm[IX_TIP].x, lm[IX_TIP].y]) / sc;
  const thumbAbove    = (lm[W].y - lm[TH_TIP].y) / sc;
  const thumbBelow    = (lm[TH_TIP].y - lm[W].y)  / sc;
  const otherOpen     = (midE ? 1 : 0) + (rngE ? 1 : 0) + (pnkE ? 1 : 0);
  const thumbSpread   = dist([lm[TH_TIP].x, lm[TH_TIP].y], [lm[IX_MCP].x, lm[IX_MCP].y]) / sc;
  const thumbPinkyD   = dist([lm[TH_TIP].x, lm[TH_TIP].y], [lm[PK_TIP].x, lm[PK_TIP].y]) / sc;

  if (thumbIdxD < CONFIG.PINCH_DIST && otherOpen >= 2) return 'PINCH';
  if (idxE && midE && rngE && pnkE && thumbSpread > CONFIG.SPREAD_THUMB_REACH) return 'SPREAD_HAND';
  if (idxE && pnkE && midC && rngC && thumbIdxD > CONFIG.ROCK_THUMB_IDX_MIN) return 'ROCK_SIGN';

  if (!idxE && !midE && !rngE && pnkE && idxC && midC && rngC
      && thumbPinkyD > CONFIG.SPIDER_THUMB_PINKY) return 'SPIDER_MAN';

  if (allC && thumbIdxD > CONFIG.THUMBS_UP_DIST_MIN
      && thumbAbove > CONFIG.THUMBS_UP_ABOVE
      && (lm[IX_MCP].y - lm[TH_TIP].y) / sc > 0.02) return 'THUMBS_UP';

  if (allC && thumbIdxD > CONFIG.THUMBS_DOWN_DIST_MIN
      && thumbBelow > CONFIG.THUMBS_DOWN_BELOW
      && (lm[TH_TIP].y - lm[IX_MCP].y) / sc > 0.02) return 'THUMBS_DOWN';

  if (idxE && midC && rngC && pnkC) {
    const tv  = [lm[TH_TIP].x - lm[TH_MCP].x, lm[TH_TIP].y - lm[TH_MCP].y];
    const iv  = [lm[IX_TIP].x - lm[IX_MCP].x, lm[IX_TIP].y - lm[IX_MCP].y];
    const ang = angleBetween(iv, tv);
    const tl  = dist([lm[TH_TIP].x, lm[TH_TIP].y], [lm[TH_MCP].x, lm[TH_MCP].y]) / sc;
    const tr  = dist([lm[TH_TIP].x, lm[TH_TIP].y], [lm[IX_MCP].x, lm[IX_MCP].y]) / sc;
    if (ang >= CONFIG.L_ANGLE_MIN && ang <= CONFIG.L_ANGLE_MAX
        && tl > CONFIG.L_THUMB_LEN_MIN && tr > CONFIG.L_THUMB_REACH_MIN) return 'L_SHAPE';
  }

  return 'NEUTRAL';
}


// ─────────────────────────────────────────────────────────────────────────────
// Outer pinch machine (zoom in + zoom out, mode=NONE)
// ─────────────────────────────────────────────────────────────────────────────
// Positive slope (spreading fingers) → zoom IN
// Negative slope (closing fingers)   → zoom OUT  ← new
// ─────────────────────────────────────────────────────────────────────────────

function outerPinch(rawD, inPose, now, cn) {
  oPinchDist = oPinchDist === null
    ? rawD
    : CONFIG.OP_EMA_ALPHA * rawD + (1 - CONFIG.OP_EMA_ALPHA) * oPinchDist;
  const d = oPinchDist;

  if (oPinchState === 'COOLDOWN') {
    if (now < oPinchCoolUntil) {
      oPinchCursor = cn;
      oPinchWin    = [];
      return { active: true, doZoom: false, zoom: 1 };
    }
    oPinchState = 'LOCKED';
    oPinchExit  = 0;
  }

  if (oPinchState === 'IDLE') {
    if (d < CONFIG.OP_ENTER_DIST && inPose) {
      oPinchState = 'LOCKED';
      oPinchWin   = [];
      oPinchExit  = 0;
    }
    return { active: false, doZoom: false, zoom: 1 };
  }

  // LOCKED
  oPinchCursor = cn;

  if (d > CONFIG.OP_EXIT_DIST) {
    if (++oPinchExit >= CONFIG.OP_EXIT_FRAMES) {
      _resetOP();
      return { active: false, doZoom: false, zoom: 1 };
    }
  } else {
    oPinchExit = 0;
  }

  oPinchWin.push(d);
  if (oPinchWin.length > CONFIG.OP_WINDOW) oPinchWin.shift();
  if (oPinchWin.length < CONFIG.OP_WINDOW) return { active: true, doZoom: false, zoom: 1 };

  // Linear regression
  const n  = oPinchWin.length;
  const xm = (n - 1) / 2;
  const ym = oPinchWin.reduce((a, b) => a + b, 0) / n;
  let ssxx = 0, ssxy = 0, ssyy = 0;
  for (let i = 0; i < n; i++) {
    ssxx += (i - xm) ** 2;
    ssxy += (i - xm) * (oPinchWin[i] - ym);
    ssyy += (oPinchWin[i] - ym) ** 2;
  }
  const slope = ssxx < 1e-10 ? 0 : ssxy / ssxx;
  const r2    = (ssxy ** 2) / (ssxx * ssyy + 1e-10);

  // Zoom IN: spreading fingers → positive slope
  if (slope > CONFIG.OP_SLOPE_MIN && r2 > CONFIG.OP_R2_MIN) {
    const mag  = Math.max(1, Math.min(5, slope / CONFIG.OP_SLOPE_MIN));
    const zoom = 1 + 0.025 * mag;
    oPinchState    = 'COOLDOWN';
    oPinchCoolUntil= now + CONFIG.OP_COOLDOWN_SEC;
    oPinchWin      = [];
    return { active: true, doZoom: true, zoom };
  }

  // Zoom OUT: closing fingers → negative slope
  if (slope < -CONFIG.OP_SLOPE_MIN && r2 > CONFIG.OP_R2_MIN) {
    const mag  = Math.max(1, Math.min(5, -slope / CONFIG.OP_SLOPE_MIN));
    const zoom = 1 / (1 + 0.025 * mag);   // reciprocal → zoom out
    oPinchState    = 'COOLDOWN';
    oPinchCoolUntil= now + CONFIG.OP_COOLDOWN_SEC;
    oPinchWin      = [];
    return { active: true, doZoom: true, zoom };
  }

  return { active: true, doZoom: false, zoom: 1 };
}

function _resetOP() {
  oPinchState = 'IDLE';
  oPinchWin   = [];
  oPinchDist  = null;
  oPinchExit  = 0;
}


// ─────────────────────────────────────────────────────────────────────────────
// Mode badge
// ─────────────────────────────────────────────────────────────────────────────

function updateModeBadge() {
  if (mode === 'BRIGHTNESS') {
    modeBadge.textContent = '☀ BRIGHTNESS';
    modeBadge.className   = 'show bright';
    pMode.textContent     = 'BRIGHT';
    pMode.className       = 'pill warn';
  } else if (mode === 'FILTER') {
    modeBadge.textContent = '🎨 FILTER';
    modeBadge.className   = 'show filter';
    pMode.textContent     = 'FILTER';
    pMode.className       = 'pill on';
  } else {
    modeBadge.className = '';
    pMode.textContent   = 'NO MODE';
    pMode.className     = 'pill';
  }
}

function enterMode(m) {
  mode = m;
  isPinching = wasPinching = false;
  pinchStartY = pinchLastY = null;
  pinchStartX = pinchLastX = null;
  filterHoverIdx = -1;
  cursorInited   = false;
  updateModeBadge();
  flash_(m === 'BRIGHTNESS'
    ? '☀ BRIGHTNESS — point & pinch-drag'
    : '🎨 FILTER — point & pinch to pick');
}

function exitMode() {
  if (pendingBrightSync || pendingFilterSync) flushSync(true);
  mode = 'NONE';
  isPinching = wasPinching = false;
  pinchStartY = pinchLastY = null;
  pinchStartX = pinchLastX = null;
  filterHoverIdx = -1;
  updateModeBadge();
  flash_('✕ MODE OFF');
}


// ─────────────────────────────────────────────────────────────────────────────
// LOCAL-FIRST sync engine
// ─────────────────────────────────────────────────────────────────────────────

function applyBrightnessLocal(delta) {
  localBrightness       = Math.max(-100, Math.min(100, localBrightness + delta));
  pendingBrightSync     = true;
  const el = document.getElementById('i-b');
  if (el) el.textContent = (localBrightness >= 0 ? '+' : '') + localBrightness;
}

function applyFilterLocal(idx) {
  if (idx === localFilterIdx) return;
  localFilterIdx    = Math.max(0, Math.min(FILTERS.length - 1, idx));
  pendingFilterSync = true;
  const iF = document.getElementById('i-f');
  if (iF) iF.textContent = FILTERS[localFilterIdx];
  const fl = document.getElementById('flbl');
  if (fl) fl.textContent = FILTERS[localFilterIdx];
}

let syncBusy = false;

async function flushSync(force = false) {
  const now = performance.now();
  if (!force && now - lastSyncTs < CONFIG.SYNC_INTERVAL_MS) return;
  if (syncBusy) return;
  if (!pendingBrightSync && !pendingFilterSync) return;
  if (!SID) return;

  syncBusy   = true;
  lastSyncTs = now;

  const wantBright = pendingBrightSync;
  const wantFilter = pendingFilterSync;
  pendingBrightSync = pendingFilterSync = false;

  const iw = document.getElementById('iw');
  const rw = Math.max(iw.clientWidth  || 700, 100);
  const rh = Math.max(iw.clientHeight || 500, 100);

  const actions = [];
  if (wantBright) actions.push({ action: 'set_brightness', value: localBrightness });
  if (wantFilter) actions.push({ action: 'set_filter',     index: localFilterIdx });

  try {
    for (const body of actions) {
      const r = await fetch('/apply_edit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: SID, render_w: rw, render_h: rh, ...body }),
      });
      const d = await r.json();
      if (d.rendered)     showImg(d.rendered);
      if (d.editor_state) updInfo(d.editor_state, true);
    }
  } catch (_) { /* network error — will retry next frame */ }

  syncBusy = false;
}

function tickSync() {
  if (pendingBrightSync || pendingFilterSync) flushSync();
}


// ─────────────────────────────────────────────────────────────────────────────
// In-mode controller
// ─────────────────────────────────────────────────────────────────────────────

function controlMode(lm, now) {
  const g = classify(lm);
  if (g === 'THUMBS_DOWN') { exitMode(); return; }

  const sc     = handScale(lm);
  const rawX   = lm[IX_TIP].x;
  const rawY   = lm[IX_TIP].y;
  const displayX = 1 - rawX;   // mirror

  if (!cursorInited) {
    cursorX = displayX; cursorY = rawY; cursorInited = true;
  } else {
    cursorX = CONFIG.EMA_CURSOR * displayX + (1 - CONFIG.EMA_CURSOR) * cursorX;
    cursorY = CONFIG.EMA_CURSOR * rawY     + (1 - CONFIG.EMA_CURSOR) * cursorY;
  }

  const thumbIdxD = dist(
    [lm[TH_TIP].x, lm[TH_TIP].y],
    [lm[IX_TIP].x, lm[IX_TIP].y],
  ) / sc;

  wasPinching = isPinching;
  if (!isPinching && thumbIdxD < CONFIG.MODE_PINCH_ON)  isPinching = true;
  if ( isPinching && thumbIdxD > CONFIG.MODE_PINCH_OFF) isPinching = false;

  const pinchJustOn  = isPinching && !wasPinching;
  const pinchJustOff = !isPinching && wasPinching;

  // ── BRIGHTNESS MODE ────────────────────────────────────────────────────────
  if (mode === 'BRIGHTNESS') {
    const onSlider = cursorX > 0.80;

    if (pinchJustOn && onSlider) {
      pinchStartY = cursorY; pinchLastY = cursorY;
    }
    if (isPinching && pinchLastY !== null) {
      const dy = cursorY - pinchLastY;
      if (Math.abs(dy) > 0.001) {
        applyBrightnessLocal(-dy * CONFIG.BRIGHT_RANGE);
        pinchLastY = cursorY;
      }
    }
    if (pinchJustOff) { pinchStartY = pinchLastY = null; }

    gname.textContent = isPinching
      ? '☀ Dragging brightness…'
      : onSlider ? '☀ Pinch to drag' : '☀ Move to slider →';
    dbf.style.width = '100%';
  }

  // ── FILTER MODE ────────────────────────────────────────────────────────────
  else if (mode === 'FILTER') {
    const stripH = 0.18;
    const onStrip = cursorY < stripH;
    const panelW  = ovCv.clientWidth || 700;
    const n       = FILTERS.length;
    const bw      = Math.floor((panelW - 24) / n) - 4;
    const gap     = 4;
    const startX  = 12;
    const cpx     = cursorX * panelW;

    let nearest = -1, nd = 999;
    for (let i = 0; i < n; i++) {
      const cx = startX + i * (bw + gap) + bw / 2;
      const d  = Math.abs(cpx - cx);
      if (d < nd) { nd = d; nearest = i; }
    }
    filterHoverIdx = onStrip ? nearest : -1;

    if (pinchJustOn && filterHoverIdx >= 0 && now - filterTapTs > CONFIG.FILTER_TAP_CD) {
      filterTapTs = now;
      applyFilterLocal(filterHoverIdx);
    }

    if (pinchJustOn && !onStrip) { pinchStartX = cursorX; pinchLastX = cursorX; }
    if (isPinching && pinchLastX !== null && !onStrip) {
      const dx = cursorX - pinchLastX;
      if (Math.abs(dx) > 0.05) {
        applyFilterLocal(localFilterIdx + (dx > 0 ? 1 : -1));
        pinchLastX = cursorX;
      }
    }
    if (pinchJustOff) { pinchStartX = pinchLastX = null; }

    gname.textContent = filterHoverIdx >= 0
      ? `🎨 Pinch → ${FILTERS[filterHoverIdx]}`
      : isPinching ? '🎨 Drag ←→ to scrub' : '🎨 Point at top strip';
    dbf.style.width = '100%';
  }
}


// ─────────────────────────────────────────────────────────────────────────────
// Main gesture tick
// ─────────────────────────────────────────────────────────────────────────────

function gestureTick(lmResults, now) {
  const hands = lmResults?.landmarks;
  if (!hands || !hands.length) { _resetEngine(now); return; }

  const lm = hands[0];
  const c  = centroid(lm);
  if (c[0] < 0.05 || c[0] > 0.95 || c[1] < 0.05 || c[1] > 0.95) {
    _resetEngine(now); return;
  }

  smoothC  = ema2(smoothC, c, CONFIG.EMA_CENTROID);
  const sc = handScale(lm);

  if (mode !== 'NONE') { controlMode(lm, now); return; }

  // Outer pinch (zoom in + out)
  const g   = classify(lm);
  const tid = dist(
    [lm[TH_TIP].x, lm[TH_TIP].y],
    [lm[IX_TIP].x, lm[IX_TIP].y],
  ) / sc;

  const pr = outerPinch(tid, g === 'PINCH', now, [1 - smoothC[0], smoothC[1]]);
  oPinchActive = pr.active;

  if (oPinchActive) {
    gname.textContent = '🤏 Pinch';
    dbf.style.width   = '100%';
    if (pr.doZoom && SID) {
      sendRaw({
        action:    'zoom_gesture',
        zoom_delta: pr.zoom,
        cursor_x:   oPinchCursor[0],
        cursor_y:   oPinchCursor[1],
      });
    }
    return;
  }

  // Palm rotation
  let fa = null;
  if (g === 'SPREAD_HAND') {
    const raw = palmAngleDeg(lm);
    if (smoothPalmAngle === null) {
      smoothPalmAngle = raw;
    } else {
      let d = raw - smoothPalmAngle;
      if (d >  180) d -= 360;
      if (d < -180) d += 360;
      smoothPalmAngle += CONFIG.EMA_PALM * d;
    }
    fa = smoothPalmAngle;
  } else {
    smoothPalmAngle = null;
    palmAngleLast   = null;
  }

  // History buffer
  history.push({ g, c: [...smoothC], sc, fa, ts: now });
  if (history.length > CONFIG.HIST_FRAMES) history.shift();
  if (history.length < CONFIG.HIST_FRAMES) return;

  if (!history.every(h => h.g === history[0].g)) {
    steadyG = 'NEUTRAL'; steadyStart = now; return;
  }

  const con = history[0].g;
  if (con !== steadyG) {
    steadyG = con; steadyStart = now;
    if (con === 'SPREAD_HAND') palmAngleLast = fa;
  }

  const holdReq = con === 'ROCK_SIGN'   ? CONFIG.HOLD_ROCK_SEC
                : con === 'SPIDER_MAN'  ? CONFIG.HOLD_SPIDER_SEC
                : CONFIG.HOLD_DEFAULT_SEC;

  const elapsed = now - steadyStart;
  const prog    = Math.min(elapsed / holdReq, 1);

  const LBL = {
    THUMBS_UP:   '👍 Hold → BRIGHTNESS mode',
    THUMBS_DOWN: '👎 Hold → exit mode',
    L_SHAPE:     '👆 Hold → FILTER mode',
    SPREAD_HAND: '🖐 Rotate wrist',
    ROCK_SIGN:   '🤘 Hold 2s → save',
    SPIDER_MAN:  '🕷 Hold → fit screen',
    NEUTRAL:     '—',
  };
  gname.textContent = LBL[con] || con;
  dbf.style.width   = (prog * 100) + '%';

  if (now - lastActTs < CONFIG.ACT_COOLDOWN_SEC) return;

  if (elapsed >= holdReq && con !== 'NEUTRAL') {
    let fired = false;

    if (con === 'THUMBS_UP')  { enterMode('BRIGHTNESS'); fired = true; }
    else if (con === 'L_SHAPE')     { enterMode('FILTER');     fired = true; }
    else if (con === 'THUMBS_DOWN') { exitMode();              fired = true; }
    else if (con === 'SPIDER_MAN')  { sendQueue({ action: 'fit' }); fired = true; }
    else if (con === 'SPREAD_HAND' && fa !== null) {
      if (palmAngleLast === null) {
        palmAngleLast = fa;
      } else {
        let delta = fa - palmAngleLast;
        if (delta >  180) delta -= 360;
        if (delta < -180) delta += 360;
        if (Math.abs(delta) >= 12) {
          palmAngleLast = fa;
          const step = -delta * 0.6;
          if (Math.abs(step) > 0.5) {
            sendRaw({ action: 'rotate_raw', delta: step });
            fired = true;
          }
        }
      }
    }

    if (fired) lastActTs = now;
  }
}

function _resetEngine(now) {
  history         = [];
  smoothC         = null;
  steadyG         = 'NEUTRAL';
  steadyStart     = now;
  smoothPalmAngle = null;
  palmAngleLast   = null;
  _resetOP();
  oPinchActive        = false;
  gname.textContent   = '—';
  dbf.style.width     = '0%';
}

function tickRock(now) {
  if (steadyG === 'ROCK_SIGN' && !oPinchActive && mode === 'NONE') {
    if (!savingRock) { savingRock = true; rockStart = now; }
    const p = Math.min((now - rockStart) / CONFIG.HOLD_ROCK_SEC, 1);
    sfill.style.width = (p * 100) + '%';
    if (p >= 1) { savingRock = false; sfill.style.width = '0%'; doSave(); }
  } else {
    savingRock = false;
    sfill.style.width = '0%';
  }
}


// ─────────────────────────────────────────────────────────────────────────────
// Server communication
// ─────────────────────────────────────────────────────────────────────────────

let qBusy = false;
const queue = [];

async function sendQueue(body) { queue.push(body); drainQ(); }

async function drainQ() {
  if (qBusy || !queue.length || !SID) return;
  qBusy = true;
  await _post(queue.shift());
  qBusy = false;
  drainQ();
}

async function sendRaw(body) { if (SID) await _post(body); }

async function _post(body) {
  const iw = document.getElementById('iw');
  const rw = Math.max(iw.clientWidth  || 700, 100);
  const rh = Math.max(iw.clientHeight || 500, 100);
  try {
    const r = await fetch('/apply_edit', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ session_id: SID, render_w: rw, render_h: rh, ...body }),
    });
    const d = await r.json();
    if (d.rendered)     showImg(d.rendered);
    if (d.flash_msg)    flash_(d.flash_msg);
    if (d.editor_state) updInfo(d.editor_state);
  } catch (_) { /* silent */ }
}


// ─────────────────────────────────────────────────────────────────────────────
// Overlay — brightness slider + filter strip + cursor dot
// ─────────────────────────────────────────────────────────────────────────────

function drawOverlay(lm) {
  const OW = ovCv.clientWidth  || 700;
  const OH = ovCv.clientHeight || 500;
  if (ovCv.width !== OW)  ovCv.width  = OW;
  if (ovCv.height !== OH) ovCv.height = OH;
  ovCtx.clearRect(0, 0, OW, OH);

  // ── Brightness slider (right edge) ────────────────────────────────────────
  if (mode === 'BRIGHTNESS') {
    const tw = 10, tx = OW - 36;
    const ty = Math.round(OH * 0.08);
    const th = Math.round(OH * 0.84);
    const norm  = Math.max(0, Math.min(1, (localBrightness + 100) / 200));
    const knobY = Math.round(ty + th * (1 - norm));
    const onSlider = cursorX > 0.80;

    ovCtx.fillStyle = 'rgba(0,0,0,0.50)';
    ovCtx.roundRect(tx-18, ty-8, tw+36, th+16, 10); ovCtx.fill();

    ovCtx.fillStyle = 'rgba(255,255,255,0.10)';
    ovCtx.roundRect(tx, ty, tw, th, 5); ovCtx.fill();

    const g2 = ovCtx.createLinearGradient(0, ty+th, 0, ty);
    g2.addColorStop(0,   '#c0392b');
    g2.addColorStop(0.5, '#f5a05b');
    g2.addColorStop(1,   '#fff59d');
    ovCtx.fillStyle = g2;
    if (knobY < ty + th) { ovCtx.roundRect(tx, knobY, tw, ty+th-knobY, 5); ovCtx.fill(); }

    [-100,-50,0,50,100].forEach(v => {
      const yy = ty + th * (1 - (v + 100) / 200);
      ovCtx.strokeStyle = v === 0 ? 'rgba(255,255,255,0.5)' : 'rgba(255,255,255,0.2)';
      ovCtx.lineWidth   = v === 0 ? 2 : 1;
      ovCtx.beginPath(); ovCtx.moveTo(tx-6, yy); ovCtx.lineTo(tx+tw+6, yy); ovCtx.stroke();
    });

    const kR = onSlider && isPinching ? 13 : 10;
    ovCtx.beginPath(); ovCtx.arc(tx+tw/2, knobY, kR, 0, Math.PI*2);
    ovCtx.fillStyle   = isPinching ? '#ffffff' : 'rgba(255,255,255,0.88)'; ovCtx.fill();
    ovCtx.strokeStyle = isPinching ? '#f5a05b' : 'rgba(245,160,91,0.6)';
    ovCtx.lineWidth   = isPinching ? 3 : 2; ovCtx.stroke();

    ovCtx.textAlign = 'center'; ovCtx.font = 'bold 9px monospace';
    ovCtx.fillStyle = 'rgba(245,160,91,0.9)';
    ovCtx.fillText('MAX', tx+tw/2, ty-2);
    ovCtx.fillText('MIN', tx+tw/2, ty+th+14);

    const valStr = (localBrightness >= 0 ? '+' : '') + Math.round(localBrightness);
    ovCtx.font = 'bold 11px monospace'; ovCtx.fillStyle = '#f5a05b';
    ovCtx.fillText(valStr, tx+tw/2, knobY-(kR+6));

    ovCtx.textAlign = 'right'; ovCtx.font = '10px monospace';
    ovCtx.fillStyle = onSlider ? 'rgba(245,160,91,0.9)' : 'rgba(255,255,255,0.35)';
    ovCtx.fillText(onSlider ? (isPinching ? 'drag ↑↓' : 'pinch here') : '→ point here', tx-5, OH/2);
  }

  // ── Filter strip (top) ────────────────────────────────────────────────────
  else if (mode === 'FILTER') {
    const n = FILTERS.length, pad = 12, gap = 4;
    const bw = Math.floor((OW - pad*2 - gap*(n-1)) / n);
    const bh = 36, stripY = 10;

    ovCtx.fillStyle = 'rgba(0,0,0,0.58)';
    ovCtx.roundRect(pad-6, stripY-4, OW-pad*2+12, bh+8, 10); ovCtx.fill();

    for (let i = 0; i < n; i++) {
      const bx    = pad + i * (bw + gap);
      const isAct = i === localFilterIdx;
      const isHov = i === filterHoverIdx;
      const isPH  = isHov && isPinching;

      ovCtx.fillStyle = isPH  ? 'rgba(91,200,245,0.55)'
                       : isAct ? 'rgba(91,200,245,0.30)'
                       : isHov ? 'rgba(255,255,255,0.18)'
                       :         'rgba(255,255,255,0.07)';
      ovCtx.roundRect(bx, stripY, bw, bh, 6); ovCtx.fill();

      if (isAct || isHov) {
        ovCtx.strokeStyle = isAct ? '#5bc8f5' : isPH ? '#fff' : 'rgba(255,255,255,0.35)';
        ovCtx.lineWidth   = isAct ? 2 : 1;
        ovCtx.roundRect(bx, stripY, bw, bh, 6); ovCtx.stroke();
      }

      ovCtx.textAlign = 'center';
      const fs = Math.min(10, Math.floor(bw / 5.5));
      ovCtx.font      = (isAct ? 'bold ' : '') + fs + 'px monospace';
      ovCtx.fillStyle = isAct ? '#5bc8f5' : isHov ? '#fff' : 'rgba(255,255,255,0.55)';
      ovCtx.fillText(FILTERS[i], bx + bw/2, stripY + bh/2 + 4);
    }
  }

  // ── Mode cursor dot ───────────────────────────────────────────────────────
  if (mode !== 'NONE') {
    const col = mode === 'BRIGHTNESS' ? '#f5a05b' : '#5bc8f5';
    ovCtx.beginPath();
    ovCtx.arc(cursorX * OW, cursorY * OH, isPinching ? 7 : 5, 0, Math.PI*2);
    ovCtx.fillStyle = col; ovCtx.fill();
  }

  // ── Outer zoom cursor ─────────────────────────────────────────────────────
  if (oPinchActive && mode === 'NONE') {
    const cx = oPinchCursor[0] * OW;
    const cy = oPinchCursor[1] * OH;
    ovCtx.beginPath(); ovCtx.arc(cx, cy, 14, 0, Math.PI*2);
    ovCtx.strokeStyle = 'rgba(0,255,102,0.7)'; ovCtx.lineWidth = 2; ovCtx.stroke();
    ovCtx.beginPath(); ovCtx.arc(cx, cy, 4, 0, Math.PI*2);
    ovCtx.fillStyle = '#00ff66'; ovCtx.fill();
  }
}


// ─────────────────────────────────────────────────────────────────────────────
// Skeleton
// ─────────────────────────────────────────────────────────────────────────────

function drawSkeleton(lm) {
  const CW = camCv.width, CH = camCv.height;
  const p  = lm.map(pt => ({ x: (1 - pt.x) * CW, y: pt.y * CH }));

  camCtx.lineWidth   = 1.8;
  camCtx.strokeStyle = 'rgba(210,210,210,0.7)';
  camCtx.lineCap     = 'round';
  for (const [s, e] of CONN) {
    camCtx.beginPath(); camCtx.moveTo(p[s].x, p[s].y); camCtx.lineTo(p[e].x, p[e].y); camCtx.stroke();
  }
  for (let i = 0; i < 21; i++) {
    const r = TIPS.has(i) ? 6 : 4;
    camCtx.beginPath(); camCtx.arc(p[i].x, p[i].y, r, 0, Math.PI*2);
    camCtx.fillStyle = LM_COL[i] || '#fff'; camCtx.fill();
    camCtx.strokeStyle = 'rgba(255,255,255,0.5)'; camCtx.lineWidth = 1; camCtx.stroke();
  }
  camCtx.beginPath(); camCtx.arc(p[8].x, p[8].y, 9, 0, Math.PI*2);
  camCtx.strokeStyle = '#00ff66'; camCtx.lineWidth = 2; camCtx.stroke();
}


// ─────────────────────────────────────────────────────────────────────────────
// Draw loop
// ─────────────────────────────────────────────────────────────────────────────

function drawLoop(ts) {
  if (!running) return;
  requestAnimationFrame(drawLoop);

  const now = ts / 1000;

  // Mirror the camera feed
  camCtx.save();
  camCtx.translate(camCv.width, 0);
  camCtx.scale(-1, 1);
  camCtx.drawImage(video, 0, 0, camCv.width, camCv.height);
  camCtx.restore();

  let res = null;
  if (detector && ts > lastTs) {
    try { res = detector.detectForVideo(video, ts); } catch (_) {}
    lastTs = ts;
  }

  if (res) gestureTick(res, now);
  if (res?.landmarks?.length) {
    drawSkeleton(res.landmarks[0]);
    drawOverlay(res.landmarks[0]);
  } else {
    drawOverlay(null);
  }

  tickRock(now);
  tickSync();

  fpsN++;
  if (ts - fpsT >= 1000) {
    pFPS.textContent = fpsN + ' FPS';
    fpsN = 0;
    fpsT = ts;
  }
}


// ─────────────────────────────────────────────────────────────────────────────
// MediaPipe init
// ─────────────────────────────────────────────────────────────────────────────

async function initMP() {
  pMP.textContent = 'MP LOADING';
  pMP.className   = 'pill warn';
  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    detector = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 1,
      minHandDetectionConfidence: 0.60,
      minHandPresenceConfidence:  0.60,
      minTrackingConfidence:      0.55,
    });
    pMP.textContent = 'MP READY';
    pMP.className   = 'pill on';
  } catch (e) {
    pMP.textContent = 'MP ERR';
    pMP.className   = 'pill err';
    toast_('MediaPipe: ' + e.message, '#f55b5b');
  }
}

initMP();


// ─────────────────────────────────────────────────────────────────────────────
// Camera
// ─────────────────────────────────────────────────────────────────────────────

document.getElementById('b-start').addEventListener('click', async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    });
    video.srcObject = stream;
    await new Promise(r => { video.onloadedmetadata = r; });
    await video.play();

    const box = document.getElementById('cam-wrap');

    // Fixed: parentheses to ensure (w/h) || fallback, not w/(h||fallback)
    const aspectRatio = (video.videoWidth / video.videoHeight) || (4 / 3);
    box.style.height = Math.round(box.clientWidth / aspectRatio) + 'px';

    camCv.width  = video.videoWidth;
    camCv.height = video.videoHeight;

    pC.textContent = 'CAM ON';
    pC.classList.add('on');
    document.getElementById('b-start').disabled = true;
    document.getElementById('b-stop').disabled  = false;
    running = true;
    requestAnimationFrame(drawLoop);
  } catch (e) {
    pC.textContent = 'CAM ERR';
    pC.classList.add('err');
    toast_('Camera: ' + e.message, '#f55b5b');
  }
});

document.getElementById('b-stop').addEventListener('click', () => {
  running = false;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  camCtx.clearRect(0, 0, camCv.width, camCv.height);
  pC.textContent = 'CAM OFF';
  pC.classList.remove('on');
  pFPS.textContent = '— FPS';
  document.getElementById('b-start').disabled = false;
  document.getElementById('b-stop').disabled  = true;
  exitMode();
  _resetEngine(performance.now() / 1000);
});


// ─────────────────────────────────────────────────────────────────────────────
// Image double-buffer
// ─────────────────────────────────────────────────────────────────────────────

function showImg(b64) {
  if (!b64) return;
  const src = 'data:image/jpeg;base64,' + b64;
  if (activeImg === 'a') {
    ib.onload = () => {
      ib.style.opacity = '1'; ib.style.zIndex = '2';
      ia.style.opacity = '0'; ia.style.zIndex = '1';
      activeImg = 'b';
    };
    ib.src = src;
  } else {
    ia.onload = () => {
      ia.style.opacity = '1'; ia.style.zIndex = '2';
      ib.style.opacity = '0'; ib.style.zIndex = '1';
      activeImg = 'a';
    };
    ia.src = src;
  }
  ph.style.display    = 'none';
  ibar.style.display  = 'flex';
}


// ─────────────────────────────────────────────────────────────────────────────
// UI helpers
// ─────────────────────────────────────────────────────────────────────────────

let toastTimer = null;
function toast_(msg, col = '#5bf5a0') {
  toast.textContent   = msg;
  toast.style.borderColor = col;
  toast.style.color   = col;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 2800);
}

let flashTimer = null;
function flash_(msg) {
  if (!msg) return;
  flashEl.textContent = msg;
  flashEl.classList.add('show');
  clearTimeout(flashTimer);
  flashTimer = setTimeout(() => flashEl.classList.remove('show'), 1200);
}

function updInfo(s, skipLocal = false) {
  if (!s) return;
  document.getElementById('i-f').textContent = s.filter   || 'None';
  document.getElementById('i-z').textContent = s.zoom     || 100;
  document.getElementById('i-r').textContent = s.rotation || 0;

  if (!skipLocal || !isPinching) {
    const bv = s.brightness || 0;
    localBrightness = bv;
    document.getElementById('i-b').textContent = (bv >= 0 ? '+' : '') + bv;
    localFilterIdx = Math.max(0, FILTERS.indexOf(s.filter));
    const fl = document.getElementById('flbl');
    if (fl) fl.textContent = s.filter || 'None';
  }

  // Undo/redo button state
  const bUndo = document.getElementById('b-undo');
  const bRedo = document.getElementById('b-redo');
  if (bUndo) bUndo.disabled = !s.can_undo;
  if (bRedo) bRedo.disabled = !s.can_redo;
}


// ─────────────────────────────────────────────────────────────────────────────
// Upload + session restore
// ─────────────────────────────────────────────────────────────────────────────

function _setSID(id) {
  SID = id;
  sessionStorage.setItem('gesture_sid', id);
  pS.textContent = 'SID:' + id;
  pS.classList.add('on');
  document.getElementById('b-save').disabled = false;
}

async function tryRestoreSession() {
  const saved = sessionStorage.getItem('gesture_sid');
  if (!saved) return;

  try {
    const iw = document.getElementById('iw');
    const w  = iw.clientWidth  || 800;
    const h  = iw.clientHeight || 600;
    const r  = await fetch(`/session/${saved}?w=${w}&h=${h}`);
    if (!r.ok) { sessionStorage.removeItem('gesture_sid'); return; }
    const d = await r.json();
    _setSID(d.session_id);
    showImg(d.preview);
    updInfo(d.editor_state);
    toast_('Session restored');
  } catch (_) {
    sessionStorage.removeItem('gesture_sid');
  }
}

document.getElementById('fin').addEventListener('change', async e => {
  const f = e.target.files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append('image', f);
  toast_('Uploading…', '#f5a05b');
  try {
    const r = await fetch('/upload', { method: 'POST', body: fd });
    const d = await r.json();
    if (d.error) { toast_(d.error, '#f55b5b'); return; }
    _setSID(d.session_id);
    showImg(d.preview);
    localBrightness = 0;
    localFilterIdx  = 0;
    toast_('Loaded: ' + f.name);
  } catch (_) {
    toast_('Upload failed', '#f55b5b');
  }
});

const uz = document.getElementById('uz');
uz.addEventListener('dragover',  e => { e.preventDefault(); uz.style.borderColor = 'var(--a)'; });
uz.addEventListener('dragleave', () => uz.style.borderColor = '');
uz.addEventListener('drop', e => {
  e.preventDefault();
  uz.style.borderColor = '';
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith('image/')) {
    const dt = new DataTransfer(); dt.items.add(f);
    document.getElementById('fin').files = dt.files;
    document.getElementById('fin').dispatchEvent(new Event('change'));
  }
});


// ─────────────────────────────────────────────────────────────────────────────
// Manual buttons
// ─────────────────────────────────────────────────────────────────────────────

window.ed = async function(action) {
  if (!SID) { toast_('Upload an image first', '#f5a05b'); return; }
  const iw = document.getElementById('iw');
  const rw = Math.max(iw.clientWidth  || 700, 100);
  const rh = Math.max(iw.clientHeight || 500, 100);
  try {
    const r = await fetch('/apply_edit', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ session_id: SID, action, render_w: rw, render_h: rh }),
    });
    const d = await r.json();
    if (d.error) { toast_(d.error, '#f55b5b'); return; }
    if (d.rendered)     showImg(d.rendered);
    if (d.flash_msg)    flash_(d.flash_msg);
    if (d.editor_state) updInfo(d.editor_state);
  } catch (_) { toast_('Edit error', '#f55b5b'); }
};

window.doSave = async function() {
  if (!SID) { toast_('Upload an image first', '#f5a05b'); return; }
  try {
    const r = await fetch('/save/' + SID, { method: 'POST' });
    const d = await r.json();
    if (d.error) { toast_(d.error, '#f55b5b'); return; }
    const dl = document.getElementById('dlink');
    dl.href    = d.url;
    dl.download = d.filename;
    dl.textContent = '⬇ ' + d.filename;
    dl.style.display = 'block';
    toast_('Saved: ' + d.filename);
    flash_('SAVED ✓');
  } catch (_) { toast_('Save failed', '#f55b5b'); }
};


// ─────────────────────────────────────────────────────────────────────────────
// Keyboard shortcuts
// ─────────────────────────────────────────────────────────────────────────────

document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'z') {
    e.preventDefault();
    window.ed(e.shiftKey ? 'redo' : 'undo');
  }
  if ((e.ctrlKey || e.metaKey) && e.key === 's') {
    e.preventDefault();
    window.doSave();
  }
});


// ─────────────────────────────────────────────────────────────────────────────
// Onboarding overlay
// ─────────────────────────────────────────────────────────────────────────────

(function initOnboarding() {
  const el = document.getElementById('onboarding');
  if (!el) return;

  if (localStorage.getItem('gesture_onboarded')) {
    el.classList.add('hidden');
    return;
  }

  document.getElementById('ob-dismiss').addEventListener('click', () => {
    localStorage.setItem('gesture_onboarded', '1');
    el.classList.add('hidden');
  });
})();


// ─────────────────────────────────────────────────────────────────────────────
// Init
// ─────────────────────────────────────────────────────────────────────────────

tryRestoreSession();

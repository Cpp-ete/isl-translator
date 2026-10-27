// Camera + MediaPipe hand/pose landmark extraction (runs entirely in the browser).
// Only landmark coordinates ever leave the page - never video.
import { FaceLandmarker, FilesetResolver, HandLandmarker, PoseLandmarker } from '../vendor/mediapipe/vision_bundle.mjs';
import { annotateFrame } from './segmenter.js';
import { assignHands } from './handassign.js';

const WASM_LOCAL = '/vendor/mediapipe/wasm';
// same version as vendor/mediapipe/vision_bundle.mjs; used when scripts/download_models.py has not been run
const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.0/wasm';
let wasmDir = null;
async function wasmBase() {
  if (wasmDir) return wasmDir;
  try {
    const r = await fetch(`${WASM_LOCAL}/vision_wasm_internal.wasm`, { method: 'HEAD' });
    const type = r.headers.get('content-type') || '';
    wasmDir = r.ok && !type.includes('text/html') ? WASM_LOCAL : WASM_CDN;
  } catch { wasmDir = WASM_CDN; }
  return wasmDir;
}
const MODELS = {
  hand: {
    local: '/models/hand_landmarker.task',
    cdn: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  },
  pose: {
    local: '/models/pose_landmarker_lite.task',
    cdn: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  },
  face: {
    local: '/models/face_landmarker.task',
    cdn: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  },
};
// indices into MediaPipe's 33 pose landmarks: nose, L/R shoulder, L/R elbow, L/R wrist
const POSE_IDX = [0, 11, 12, 13, 14, 15, 16];

async function modelUrl(kind) {
  try {
    const r = await fetch(MODELS[kind].local, { method: 'HEAD' });
    const type = r.headers.get('content-type') || '';
    if (r.ok && !type.includes('text/html')) return MODELS[kind].local;
  } catch { /* fall through to CDN */ }
  return MODELS[kind].cdn;
}

async function createWithFallback(factory, url) {
  try {
    return await factory(url, 'GPU');
  } catch {
    return await factory(url, 'CPU');
  }
}

export class Tracker {
  constructor(video, canvas, { onFrame, onStatus, getRaiseLine, showSkeleton, getUseFace, getDebug }) {
    this.video = video;
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onFrame = onFrame;
    this.onStatus = onStatus || (() => {});
    this.getRaiseLine = getRaiseLine || (() => 0.6);
    this.showSkeleton = showSkeleton || (() => true);
    this.getDebug = getDebug || (() => false);
    this.hand = null;
    this.pose = null;
    this.face = null;
    this.brow = undefined;
    this.faceTick = 0;
    this.getUseFace = getUseFace || (() => false);
    this.running = false;
    this.gen = 0;
    this.lastVideoTime = -1;
    this.fpsCount = 0;
    this.fpsT = performance.now();
  }

  async init() {
    this.onStatus('Loading hand tracking…');
    const vision = await FilesetResolver.forVisionTasks(await wasmBase());

    const handUrl = await modelUrl('hand');
    try {
      this.hand = await createWithFallback(
        (url, delegate) => HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: url, delegate },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        }),
        handUrl,
      );
    } catch (e) {
      throw new Error(
        `Could not load the hand model from ${handUrl}. If you are offline, run ` +
        `"python scripts/download_models.py" once while online. (${e.message || e})`,
      );
    }

    this.onStatus('Loading body tracking…');
    try {
      const poseUrl = await modelUrl('pose');
      this.pose = await createWithFallback(
        (url, delegate) => PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: url, delegate },
          runningMode: 'VIDEO',
          numPoses: 1,
        }),
        poseUrl,
      );
    } catch (e) {
      this.pose = null;
      this.onStatus('Body tracking unavailable - continuing with hands only (lower accuracy)', 'warn');
    }
  }

  /** Optional: eyebrow tracking for question marking. Never blocks the rest of the app. */
  async enableFace() {
    if (this.face) return true;
    try {
      this.onStatus('Loading face model (eyebrows)…');
      const vision = await FilesetResolver.forVisionTasks(await wasmBase());
      const url = await modelUrl('face');
      this.face = await createWithFallback(
        (u, delegate) => FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: u, delegate },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
        }),
        url,
      );
      return true;
    } catch (e) {
      this.face = null;
      this.onStatus(`Face model unavailable - eyebrow questions disabled (${e.message || e})`, 'warn');
      return false;
    }
  }

  _brow(ts) {
    if (!this.face || !this.getUseFace()) return undefined;
    if (this.faceTick++ % 2) return this.brow;           // every other frame is enough
    try {
      const fr = this.face.detectForVideo(this.video, ts);
      const cats = fr.faceBlendshapes?.[0]?.categories;
      if (!cats) { this.brow = undefined; return undefined; }
      const g = (n) => cats.find((c) => c.categoryName === n)?.score ?? 0;
      this.brow = (g('browInnerUp') + g('browOuterUpLeft') + g('browOuterUpRight')) / 3;
    } catch { this.brow = undefined; }
    return this.brow;
  }

  async startCamera() {
    if (this.running) return;
    const ask = () => navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: 'user' },
      audio: false,
    });
    let stream;
    try {
      stream = await ask();
    } catch (e) {
      if (e.name !== 'NotReadableError' && e.name !== 'AbortError') throw e;
      await new Promise((r) => setTimeout(r, 700));      // the previous stream may still be releasing
      stream = await ask();
    }
    try {
      this.video.srcObject = stream;
      await this.video.play();
    } catch (e) {
      stream.getTracks().forEach((t) => t.stop());      // never leave the camera light on after a failure
      this.video.srcObject = null;
      throw e;
    }
    this.canvas.width = this.video.videoWidth;
    this.canvas.height = this.video.videoHeight;
    this.lastVideoTime = -1;
    this.running = true;
    const gen = ++this.gen;
    requestAnimationFrame(() => this._loop(gen));
  }

  stop() {
    this.running = false;
    this.gen += 1;                                       // retires any loop still queued
    const s = this.video.srcObject;
    if (s) s.getTracks().forEach((t) => t.stop());
    this.video.pause();
    this.video.srcObject = null;
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  _loop(gen) {
    if (!this.running || gen !== this.gen) return;
    const v = this.video;
    if (v.readyState >= 2 && v.currentTime !== this.lastVideoTime) {
      this.lastVideoTime = v.currentTime;
      const ts = performance.now();
      try {
        const hr = this.hand.detectForVideo(v, ts);
        const pr = this.pose ? this.pose.detectForVideo(v, ts) : null;
        const frame = this._build(hr, pr, ts);
        const b = this._brow(ts);
        if (b !== undefined) frame.b = b;
        this._draw(frame);
        this.onFrame(frame);
        this._fps(ts);
      } catch (e) {
        if (ts - (this.errT || 0) > 4000) {          // one message every few seconds, not one per frame
          this.errT = ts;
          this.onStatus(`Tracking error: ${e.message || e}`, 'warn');
        }
      }
    }
    requestAnimationFrame(() => this._loop(gen));
  }

  _fps(ts) {
    this.fpsCount += 1;
    if (ts - this.fpsT >= 1000) {
      this.onStatus(null, null, Math.round((this.fpsCount * 1000) / (ts - this.fpsT)));
      this.fpsCount = 0;
      this.fpsT = ts;
    }
  }

  _build(hr, pr, t) {
    const aspect = this.video.videoWidth / this.video.videoHeight;
    const flat = (lms) => {
      const a = new Array(lms.length * 3);
      lms.forEach((p, i) => { a[i * 3] = p.x * aspect; a[i * 3 + 1] = p.y; a[i * 3 + 2] = p.z * aspect; });
      return a;
    };
    const out = { t, l: null, r: null, p: null, draw: { hands: [], pose: null } };

    const cats = hr.handedness || hr.handednesses || [];
    const hands = hr.landmarks.map((lm, i) => ({
      lm, flat: flat(lm), name: cats[i]?.[0]?.categoryName, score: cats[i]?.[0]?.score ?? 0,
    }));
    const pl = pr && pr.landmarks && pr.landmarks[0];
    const wrists = pl ? { l: [pl[15].x * aspect, pl[15].y], r: [pl[16].x * aspect, pl[16].y] } : null;
    const got = assignHands(hands, wrists);
    out.l = got.l; out.r = got.r;
    for (const h of hands) {
      if (h.flat === out.l) out.draw.hands.push({ lm: h.lm, side: 'L' });
      else if (h.flat === out.r) out.draw.hands.push({ lm: h.lm, side: 'R' });
    }

    if (pr && pr.landmarks && pr.landmarks[0]) {
      const lm = pr.landmarks[0];
      out.p = POSE_IDX.flatMap((i) => [lm[i].x * aspect, lm[i].y, lm[i].z * aspect]);
      out.draw.pose = POSE_IDX.map((i) => lm[i]);
    }
    return annotateFrame(out, this.getRaiseLine());
  }

  _draw(frame) {
    const { ctx, canvas } = this;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!this.showSkeleton()) return;
    const W = canvas.width, H = canvas.height;
    ctx.lineWidth = 3;
    ctx.strokeStyle = frame.raised ? '#34d399' : '#94a3b8';
    ctx.fillStyle = frame.raised ? '#10b981' : '#64748b';
    for (const { lm, side } of frame.draw.hands) {
      for (const c of HandLandmarker.HAND_CONNECTIONS) {
        const a = lm[c.start], b = lm[c.end];
        ctx.beginPath(); ctx.moveTo(a.x * W, a.y * H); ctx.lineTo(b.x * W, b.y * H); ctx.stroke();
      }
      for (const p of lm) { ctx.beginPath(); ctx.arc(p.x * W, p.y * H, 3.5, 0, 6.3); ctx.fill(); }
      if (this.getDebug()) {
        // debug view: which of the signer's hands this is (the preview is mirrored with CSS, so flip the text back)
        ctx.save(); ctx.translate(lm[0].x * W, lm[0].y * H + 26); ctx.scale(-1, 1);
        ctx.font = 'bold 22px system-ui'; ctx.textAlign = 'center'; ctx.lineWidth = 4; ctx.strokeStyle = '#0b1220';
        ctx.strokeText(side, 0, 0); ctx.fillStyle = side === 'L' ? '#fbbf24' : '#60a5fa'; ctx.fillText(side, 0, 0);
        ctx.restore(); ctx.fillStyle = frame.raised ? '#10b981' : '#64748b'; ctx.lineWidth = 3;
      }
    }
    const ps = frame.draw.pose;
    if (ps) {
      ctx.strokeStyle = 'rgba(96,165,250,.8)';
      ctx.fillStyle = 'rgba(96,165,250,.9)';
      const seg = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6]];
      for (const [i, j] of seg) {
        ctx.beginPath(); ctx.moveTo(ps[i].x * W, ps[i].y * H); ctx.lineTo(ps[j].x * W, ps[j].y * H); ctx.stroke();
      }
      for (const p of ps) { ctx.beginPath(); ctx.arc(p.x * W, p.y * H, 4, 0, 6.3); ctx.fill(); }
    }
  }
}

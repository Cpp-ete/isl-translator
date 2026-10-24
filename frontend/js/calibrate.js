// Pure logic (no DOM): personal calibration of head-shake / nod / eyebrow thresholds.
// The user performs short guided gestures; thresholds are derived from their own measurements
// instead of fixed defaults. Time comes from frame timestamps, so it is deterministic in tests.

export const STEPS = [
  { id: 'neutral', prompt: 'Look at the camera, face relaxed. Keep still.', ms: 2500 },
  { id: 'shake', prompt: 'Shake your head "no" a few times, like you would while signing.', ms: 3000 },
  { id: 'nod', prompt: 'Nod your head "yes" a few times.', ms: 3000 },
  { id: 'brow', prompt: 'Raise your eyebrows high a few times (as for a question).', ms: 3000, needsFace: true },
];
const LEAD_MS = 1200;   // "get ready" time before each step starts measuring

const median = (a) => { if (!a.length) return 0; const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
const range = (a) => (a.length ? Math.max(...a) - Math.min(...a) : 0);
const smooth = (a) => a.map((_, i) => mean(a.slice(Math.max(0, i - 1), i + 2)));

/** Amplitudes of successive swings (extreme to extreme) with a small noise guard. */
export function swings(series, tiny = 0.01) {
  if (series.length < 2) return [];
  const ext = [];
  let dir = 0, lo = series[0], hi = series[0], cand = series[0];
  for (let i = 1; i < series.length; i++) {
    const v = series[i];
    if (dir === 0) {
      lo = Math.min(lo, v); hi = Math.max(hi, v);
      if (v - lo > tiny) { ext.push(lo); dir = 1; cand = v; } else if (hi - v > tiny) { ext.push(hi); dir = -1; cand = v; }
    } else if (dir === 1) {
      if (v > cand) cand = v; else if (cand - v > tiny) { ext.push(cand); dir = -1; cand = v; }
    } else if (v < cand) cand = v; else if (v - cand > tiny) { ext.push(cand); dir = 1; cand = v; }
  }
  if (dir !== 0) ext.push(cand);
  return ext.slice(1).map((e, i) => Math.abs(e - ext[i]));
}

function noseSeries(frames) {
  const xs = [], ys = [];
  for (const f of frames) {
    const p = f.p;
    if (!p || p.length !== 21) continue;
    const sw = Math.hypot(p[3] - p[6], p[4] - p[7]);
    if (sw < 0.05) continue;
    xs.push(p[0] / sw); ys.push(p[1] / sw);
  }
  return { xs: smooth(xs), ys: smooth(ys) };
}

/** data: {neutral, shake, nod, brow} arrays of frames. Returns thresholds + warnings. */
export function computeCalibration(data) {
  const warnings = [];
  const n = noseSeries(data.neutral || []);
  const sh = noseSeries(data.shake || []);
  const nd = noseSeries(data.nod || []);
  if (n.xs.length < 10) warnings.push('Body tracking was not visible during the still step – nothing calibrated.');
  const noiseX = range(n.xs), noiseY = range(n.ys);
  const out = { warnings };

  const shakeAmp = median(swings(sh.xs).filter((a) => a > 2 * noiseX));
  if (shakeAmp > 0 && shakeAmp > 3 * noiseX) {
    out.shakeSwing = Math.min(0.15, Math.max(0.5 * shakeAmp, 2 * noiseX, 0.02));
  } else warnings.push('Head shake was too small to tell apart from keeping still – keep default or shake wider.');

  const nodAmp = median(swings(nd.ys).filter((a) => a > 2 * noiseY));
  if (nodAmp > 0 && nodAmp > 3 * noiseY) {
    out.nodSwing = Math.min(0.12, Math.max(0.5 * nodAmp, 2 * noiseY, 0.015));
  } else warnings.push('Nod was too small to tell apart from keeping still – keep default or nod wider.');

  const nb = (data.neutral || []).map((f) => f.b).filter((b) => typeof b === 'number');
  const rb = (data.brow || []).map((f) => f.b).filter((b) => typeof b === 'number');
  if (nb.length >= 8 && rb.length >= 8) {
    const base = mean(nb);
    const sorted = [...rb].sort((a, b) => b - a);
    const raised = mean(sorted.slice(0, Math.max(3, Math.floor(sorted.length * 0.3))));
    if (raised - base > 0.12) {
      out.browBase = base;
      out.browDelta = Math.max(0.06, 0.5 * (raised - base));
    } else warnings.push('Eyebrow movement was barely detected – raise them higher, improve lighting, or leave eyebrows off.');
  } else if ((data.brow || []).length) warnings.push('No eyebrow data (turn on "Read eyebrows" and wait for the face model).');

  out.ok = out.shakeSwing != null || out.nodSwing != null || out.browDelta != null;
  return out;
}

export class Calibrator {
  constructor(hasFace = false) {
    this.steps = STEPS.filter((s) => !s.needsFace || hasFace);
    this.i = 0; this.data = {}; this.t0 = null; this.done = false; this.result = null;
  }
  get step() { return this.done ? null : this.steps[this.i]; }

  /** Feed a frame; returns {step, phase:'ready'|'measuring', progress, done, result}. */
  push(frame) {
    if (this.done) return { done: true, result: this.result };
    if (this.t0 == null) this.t0 = frame.t;
    const s = this.steps[this.i];
    const el = frame.t - this.t0;
    const phase = el < LEAD_MS ? 'ready' : 'measuring';
    if (phase === 'measuring') (this.data[s.id] = this.data[s.id] || []).push(frame);
    if (el >= LEAD_MS + s.ms) {
      this.i += 1; this.t0 = null;
      if (this.i >= this.steps.length) {
        this.done = true; this.result = computeCalibration(this.data);
        return { done: true, result: this.result };
      }
    }
    return { step: this.steps[this.i], index: this.i, total: this.steps.length, phase, progress: Math.min(1, Math.max(0, (el - LEAD_MS) / s.ms)), done: false };
  }
}

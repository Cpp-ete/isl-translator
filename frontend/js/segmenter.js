// Pure logic (no DOM): decides when a sign starts and ends in a continuous frame stream.
//
// A "sign" is the span during which a hand is raised into the signing space. Lowering the
// hands (or leaving the frame) for a short moment ends it. This is what lets the app
// translate continuous signing instead of needing a button press per sign.
//
// Frame shape: { t: ms, l: number[63]|null, r: number[63]|null, p: number[21]|null }
// Pose layout (7 points x,y,z): 0 nose, 1 L shoulder, 2 R shoulder, 3 L elbow, 4 R elbow,
// 5 L wrist, 6 R wrist.

import { analyzeNonManual } from './nonmanual.js';

export const DEFAULTS = {
  startFrames: 3,      // consecutive raised frames needed to start a sign
  endGapMs: 450,       // hands down this long => sign ended
  minMs: 300,          // shorter than this => ignored as an accidental movement
  maxMs: 7000,         // safety cap for one sign
  preRollFrames: 4,    // frames kept from before the hand was raised
  minHandFrames: 5,    // need at least this many frames with a visible hand
  raiseLine: 0.6,      // hands count as "raised" above shoulder line + this many shoulder-widths
  stillMs: 900,        // hands held still this long (while raised) => sign ended
  stillMove: 0.30,     // "still" = every hand moved less than this many hand-sizes
};

const handSize = (a) => Math.max(0.03, Math.hypot(a[27] - a[0], a[28] - a[1]));    // wrist -> middle-finger base
const SIG = [0, 4, 8, 12, 16, 20];                                                  // wrist + five fingertips
const sig = (a) => SIG.map((i) => [a[i * 3], a[i * 3 + 1]]);

export function annotateFrame(f, raiseLine = DEFAULTS.raiseLine) {
  const hasHand = !!(f.l || f.r);
  let raised = hasHand;
  if (hasHand && f.p && f.p.length === 21) {
    const ly = f.p[4], ry = f.p[7];
    const sw = Math.hypot(f.p[3] - f.p[6], f.p[4] - f.p[7]);
    if (sw > 0.05) {
      const limit = (ly + ry) / 2 + raiseLine * sw;     // y grows downwards
      const ys = [];
      if (f.l) ys.push(f.l[1]);
      if (f.r) ys.push(f.r[1]);
      raised = ys.some((y) => y < limit);
    }
  }
  return { ...f, hasHand, raised };
}

export const toWire = (f) => ({ l: f.l, r: f.r, p: f.p });

export class Segmenter {
  constructor(opts = {}) {
    this.opts = { ...DEFAULTS, ...opts };
    this.reset();
  }

  reset() {
    this.state = 'idle';       // 'idle' | 'active'
    this.ring = [];
    this.buf = [];
    this.streak = 0;
    this.blocked = false;      // after a forced/stillness/manual end: wait until the hands are lowered
    this.startT = 0;
    this.lastRaisedT = 0;
    this.still = null;         // { t, l:[x,y]|null, r:[x,y]|null, size } reference for stillness
  }

  /** resting eyebrow score, learned while no sign is being made */
  get browBase() { return this._brow ?? 0; }

  /** Feed one annotated frame. Returns null or {type:'start'|'end'|'discard', ...}. */
  push(frame) {
    const o = this.opts;
    if (this.state === 'idle') {
      if (this.blocked) {
        if (!frame.raised) { this.blocked = false; this.streak = 0; this.ring = []; this.still = null; }
        return null;
      }
      this.ring.push(frame);
      if (typeof frame.b === 'number' && !frame.hasHand) this._brow = this._brow == null ? frame.b : this._brow * 0.97 + frame.b * 0.03;
      const cap = o.preRollFrames + o.startFrames;
      if (this.ring.length > cap) this.ring.shift();
      this.streak = frame.raised ? this.streak + 1 : 0;
      if (this.streak >= o.startFrames) {
        this.state = 'active';
        this.buf = this.ring.slice();
        this.ring = [];
        this.startT = this.buf[0].t;
        this.lastRaisedT = frame.t;
        this.still = null;
        return { type: 'start' };
      }
      return null;
    }

    // active
    this.buf.push(frame);
    if (frame.raised) this.lastRaisedT = frame.t;
    if (frame.t - this.lastRaisedT >= o.endGapMs) return this._finish(false);
    if (this._motion(frame).stillMs >= o.stillMs) return this._finish(false, this.still.t + 300, true);
    if (frame.t - this.startT >= o.maxMs) return this._finish(true);
    return null;
  }

  /**
   * Compares the wrist and fingertips with where they were when they last moved.
   * Returns { stillMs: how long everything has stayed put }.
   */
  _motion(frame) {
    if (!frame.hasHand) { this.still = null; return { stillMs: 0 }; }
    const cur = { l: frame.l ? sig(frame.l) : null, r: frame.r ? sig(frame.r) : null };
    const size = Math.max(frame.l ? handSize(frame.l) : 0, frame.r ? handSize(frame.r) : 0);
    const ref = this.still;
    const limit = this.opts.stillMove * (ref ? ref.size : size);
    const moved = !!ref && (!!cur.l !== !!ref.l || !!cur.r !== !!ref.r ||
      ['l', 'r'].some((k) => cur[k] && cur[k].some((p, i) => Math.hypot(p[0] - ref[k][i][0], p[1] - ref[k][i][1]) > limit)));
    if (!ref || moved) { this.still = { t: frame.t, ...cur, size }; return { stillMs: 0 }; }
    return { stillMs: frame.t - ref.t };
  }

  /** End the sign in progress right now (button / Space key). */
  forceEnd(now) {
    if (this.state !== 'active') return null;
    const last = this.buf[this.buf.length - 1];
    this.lastRaisedT = last ? Math.max(this.lastRaisedT, last.t - 100) : (now ?? this.lastRaisedT);
    return this._finish(false, undefined, false, true);
  }

  _finish(forced, cut, byStill = false, byUser = false) {
    const o = this.opts;
    const cutT = cut ?? this.lastRaisedT + 150;
    const frames = this.buf.filter((f) => f.t <= cutT);
    const handFrames = frames.filter((f) => f.hasHand).length;
    const durationMs = (cut ? Math.min(cut, this.lastRaisedT) : this.lastRaisedT) - this.startT;
    this.state = 'idle';
    this.buf = [];
    this.ring = [];
    this.streak = 0;
    this.blocked = forced || byStill || byUser;     // next sign starts only after the hands have been lowered
    this.still = null;
    if (handFrames < o.minHandFrames || durationMs < o.minMs) {
      return { type: 'discard', reason: 'too short' };
    }
    const nm = analyzeNonManual(frames, this.browBase, this.opts.nm || {});
    return { type: 'end', frames: frames.map(toWire), durationMs, forced, nm };
  }

  /** For the UI: 'idle' | 'capturing' */
  get status() {
    return this.state === 'active' ? 'capturing' : 'idle';
  }

  /** true while the segmenter is waiting for the hands to be lowered before it listens again */
  get waitingForLower() {
    return this.state === 'idle' && this.blocked;
  }
}

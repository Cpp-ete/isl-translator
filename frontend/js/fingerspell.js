// Pure logic (no DOM): fingerspelling. A letter is a *held* static handshape, so instead of
// "hand raised -> hand lowered" we look for a hand that stays still for `holdMs` and emit one
// letter per hold. To spell the same letter twice, lower the hand (or change shape) in between.

export const HOLD = {
  holdMs: 380,         // how long a handshape must stay put
  stable: 0.14,        // max mean landmark wobble inside the hold, in hand sizes
  release: 0.30,       // moving this far from the emitted shape re-arms the detector
  maxGapMs: 200,       // a longer hole in the frame stream restarts the hold
  lostMs: 160,         // hand missing this long re-arms the detector
};

// Works for one-handed and two-handed letters (the ISL alphabet uses both hands for many letters):
// every visible hand has to be still, and the hand configuration (left, right, both) must not change.
const slotsOf = (f) => [f.l, f.r];
const sizeOf = (h) => Math.hypot(h[0] - h[27], h[1] - h[28]) || 1;   // wrist -> middle-finger base
const keyOf = (f) => (f.l ? 1 : 0) + (f.r ? 2 : 0);

function meanShape(frames, slot) {
  const hs = frames.map((f) => slotsOf(f)[slot]).filter(Boolean);
  const m = new Array(42).fill(0);
  for (const h of hs) for (let i = 0; i < 21; i++) { m[i * 2] += h[i * 3]; m[i * 2 + 1] += h[i * 3 + 1]; }
  return m.map((v) => v / Math.max(1, hs.length));
}
function devOne(h, shape) {
  let s = 0;
  for (let i = 0; i < 21; i++) s += Math.hypot(h[i * 3] - shape[i * 2], h[i * 3 + 1] - shape[i * 2 + 1]);
  return s / 21;
}
/** worst-hand deviation of frame f from per-slot reference shapes, in hand sizes */
function dev(f, shapes) {
  let worst = 0;
  slotsOf(f).forEach((h, k) => { if (h && shapes[k]) worst = Math.max(worst, devOne(h, shapes[k]) / sizeOf(h)); });
  return worst;
}
const shapesOf = (frames) => [0, 1].map((k) => (frames.some((f) => slotsOf(f)[k]) ? meanShape(frames, k) : null));

export class HoldSegmenter {
  constructor(opts = {}) { this.opts = { ...HOLD, ...opts }; this.reset(); }

  reset() { this.win = []; this.armed = true; this.ref = null; this.lastSeen = 0; }

  push(f) {
    const o = this.opts, visible = f.hasHand && f.raised;
    if (!visible) {
      if (f.t - this.lastSeen > o.lostMs) { this.armed = true; this.win = []; }
      return null;
    }
    const last = this.win[this.win.length - 1];
    if (last && (f.t - last.t > o.maxGapMs || keyOf(last) !== keyOf(f))) this.win = [];   // gap or hands changed
    this.lastSeen = f.t;
    this.win.push(f);
    if (!this.armed) {
      if (keyOf(f) !== this.ref.key || dev(f, this.ref.shapes) > o.release) { this.armed = true; this.win = [f]; }
      return null;
    }
    while (this.win.length > 2 && f.t - this.win[0].t > o.holdMs * 1.6) this.win.shift();
    if (f.t - this.win[0].t < o.holdMs) return null;
    const shapes = shapesOf(this.win);
    const wobble = Math.max(...this.win.map((x) => dev(x, shapes)));
    if (wobble > o.stable) {
      this.win = this.win.slice(Math.ceil(this.win.length / 3));   // not still yet: drop the oldest frames
      return null;
    }
    const frames = this.win.map((x) => ({ l: x.l, r: x.r, p: x.p }));
    this.armed = false;
    this.ref = { shapes, key: keyOf(f) };
    this.win = [];
    return { type: 'hold', frames };
  }
}

// Pure logic (no DOM): head and eyebrow markers that carry grammar in ISL.
//   head shake  -> negation        head nod -> affirmation        raised brows -> yes/no question
//
// Head movement is read from the pose nose landmark (pose layout: index 0 = nose, 1/2 = shoulders),
// so it works without any face model. Eyebrows need the optional face model: tracker frames then
// carry `b` (0..1 brow-raise blendshape score); without it brow detection is simply off.

export const NM = {
  shakeSwing: 0.07,    // minimum left-right swing, in shoulder widths
  nodSwing: 0.05,      // minimum up-down swing, in shoulder widths
  minReversals: 2,     // direction changes needed (L-R-L is 2)
  browDelta: 0.22,     // brow score above the resting baseline that counts as raised
  minFrames: 8,
};

function smooth(a) {
  return a.map((_, i) => {
    const w = a.slice(Math.max(0, i - 1), i + 2);
    return w.reduce((s, v) => s + v, 0) / w.length;
  });
}

/** Number of direction reversals of at least `swing` amplitude (hysteresis zig-zag count). */
export function reversals(series, swing) {
  if (series.length < 2) return 0;
  let dir = 0, lo = series[0], hi = series[0], n = 0;
  for (let i = 1; i < series.length; i++) {
    const v = series[i];
    if (dir === 0) {
      lo = Math.min(lo, v); hi = Math.max(hi, v);
      if (v - lo > swing) { dir = 1; hi = v; } else if (hi - v > swing) { dir = -1; lo = v; }
    } else if (dir === 1) {
      if (v > hi) hi = v; else if (hi - v > swing) { n++; dir = -1; lo = v; }
    } else if (v < lo) lo = v; else if (v - lo > swing) { n++; dir = 1; hi = v; }
  }
  return n;
}

const range = (a) => (a.length ? Math.max(...a) - Math.min(...a) : 0);

/**
 * frames: [{p:[21]|null, b?:number}] covering one sign (or one whole clause).
 * browBase: resting brow score. Returns {question, negation, affirm, shake, nod, brow}.
 */
export function analyzeNonManual(frames, browBase = 0, opts = {}) {
  const o = { ...NM, ...opts };
  const out = { question: false, negation: false, affirm: false, shake: 0, nod: 0, brow: 0 };
  const xs = [], ys = [];
  for (const f of frames) {
    const p = f.p;
    if (!p || p.length !== 21) continue;
    const sw = Math.hypot(p[3] - p[6], p[4] - p[7]);
    if (sw < 0.05) continue;
    xs.push(p[0] / sw); ys.push(p[1] / sw);
  }
  if (xs.length >= o.minFrames) {
    const sx = smooth(xs), sy = smooth(ys);
    out.shake = reversals(sx, o.shakeSwing);
    out.nod = reversals(sy, o.nodSwing);
    const shake = out.shake >= o.minReversals, nod = out.nod >= o.minReversals;
    if (shake && (!nod || range(sx) >= range(sy))) out.negation = true;
    else if (nod) out.affirm = true;
  }
  const bs = frames.map((f) => f.b).filter((b) => typeof b === 'number');
  if (bs.length >= o.minFrames) {
    out.brow = bs.reduce((s, v) => s + v, 0) / bs.length - browBase;
    out.question = out.brow > o.browDelta;
  }
  return out;
}

/** Wire flags for /api/translate: only the true ones. */
export const toFlags = (nm) => {
  const f = {};
  if (nm?.question) f.question = true;
  if (nm?.negation) f.negation = true;
  if (nm?.affirm) f.affirm = true;
  return f;
};

import test from 'node:test';
import assert from 'node:assert/strict';
import { analyzeNonManual, reversals, toFlags } from '../frontend/js/nonmanual.js';
import { HoldSegmenter } from '../frontend/js/fingerspell.js';
import { Segmenter, annotateFrame } from '../frontend/js/segmenter.js';

// shoulders at x .73/1.07 (width .34), nose at (0.9, 0.25)
const pose = (nx = 0.9, ny = 0.25) => [nx, ny, 0, 0.73, 0.5, 0, 1.07, 0.5, 0, 0.7, 0.7, 0, 1.1, 0.7, 0, 0.7, 0.9, 0, 1.1, 0.9, 0];
const seq = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));

test('reversals counts only swings above the threshold', () => {
  assert.equal(reversals([0, 1, 0, 1, 0], 0.5), 3);
  assert.equal(reversals([0, 0.1, 0, 0.1, 0], 0.5), 0);
  assert.equal(reversals([0, 0, 0], 0.5), 0);
});

test('head shake -> negation, nod -> affirm, still head -> neither', () => {
  const shake = seq(40, (i) => ({ p: pose(0.9 + 0.05 * Math.sin(i / 3)) }));
  const nod = seq(40, (i) => ({ p: pose(0.9, 0.25 + 0.04 * Math.sin(i / 3)) }));
  const still = seq(40, (i) => ({ p: pose(0.9 + 0.002 * (i % 2), 0.25) }));
  const a = analyzeNonManual(shake), b = analyzeNonManual(nod), c = analyzeNonManual(still);
  assert.ok(a.negation && !a.affirm, JSON.stringify(a));
  assert.ok(b.affirm && !b.negation, JSON.stringify(b));
  assert.ok(!c.negation && !c.affirm, JSON.stringify(c));
  assert.deepEqual(toFlags(a), { negation: true });
});

test('raised eyebrows relative to the resting baseline -> question', () => {
  const calm = seq(20, () => ({ p: pose(), b: 0.1 }));
  const up = seq(20, () => ({ p: pose(), b: 0.6 }));
  assert.equal(analyzeNonManual(calm, 0.1).question, false);
  assert.equal(analyzeNonManual(up, 0.1).question, true);
  assert.equal(analyzeNonManual(up.map((f) => ({ p: f.p })), 0.1).question, false, 'no face data -> off');
});

test('segmenter end event carries non-manual flags', () => {
  const hand = (() => { const a = new Array(63).fill(0.9); a[1] = 0.45; return a; })();
  const seg = new Segmenter();
  let end;
  for (let t = 0; t < 2600 && !end; t += 33) {
    const active = t > 300 && t < 1300;
    const f = annotateFrame({ t, l: null, r: active ? hand : null, p: pose(0.9 + 0.05 * Math.sin(t / 100)) });
    const ev = seg.push(f);
    if (ev && ev.type === 'end') end = ev;
  }
  assert.ok(end, 'sign segmented');
  assert.equal(end.nm.negation, true);
});

// ---- fingerspelling ------------------------------------------------------------
function handShape(variant, wobble = 0) {
  const a = [];
  for (let i = 0; i < 21; i++) {
    a.push(0.9 + 0.01 * i * (variant + 1) + wobble, 0.4 - 0.012 * i * (variant ? 1 : -1) + wobble, 0);
  }
  return a;
}
const hf = (t, h) => annotateFrame({ t, l: null, r: h, p: pose() });

function drive(hs, spans) {
  const out = [];
  let t = 0;
  for (const [ms, h] of spans) {
    for (const end = t + ms; t < end; t += 33) {
      const ev = hs.push(hf(t, typeof h === 'function' ? h(t) : h));
      if (ev) out.push(ev);
    }
  }
  return out;
}

test('holding a handshape emits exactly one letter', () => {
  const ev = drive(new HoldSegmenter(), [[200, null], [1200, handShape(0)], [300, null]]);
  assert.equal(ev.length, 1);
  assert.ok(ev[0].frames.length >= 8);
});

test('A, B, A with brief hand drops -> three letters; shape change without a drop -> two', () => {
  const A = handShape(0), B = handShape(1);
  const three = drive(new HoldSegmenter(), [[600, A], [300, null], [600, B], [300, null], [600, A], [300, null]]);
  assert.equal(three.length, 3);
  const two = drive(new HoldSegmenter(), [[600, A], [600, B], [300, null]]);
  assert.equal(two.length, 2);
});

test('a moving hand (a sign, not a letter) never emits', () => {
  const ev = drive(new HoldSegmenter(), [[1500, (t) => handShape(0, 0.3 * Math.sin(t / 80))]]);
  assert.equal(ev.length, 0);
});

test('a short pause is not a letter', () => {
  const ev = drive(new HoldSegmenter(), [[250, handShape(0)], [400, null]]);
  assert.equal(ev.length, 0);
});

// ---- two-handed letters ---------------------------------------------------------
const both = (t, a, b) => annotateFrame({ t, l: a, r: b, p: pose() });
function driveBoth(hs, spans) {
  const out = []; let t = 0;
  for (const [ms, a, b] of spans) for (const end = t + ms; t < end; t += 33) { const ev = hs.push(both(t, a, b)); if (ev) out.push(ev); }
  return out;
}

test('two-handed letter: one letter per hold; moving the second hand starts a new one', () => {
  const A = handShape(0), B = handShape(1);
  const one = driveBoth(new HoldSegmenter(), [[700, A, B], [300, null, null]]);
  assert.equal(one.length, 1);
  assert.ok(one[0].frames[0].l && one[0].frames[0].r, 'both hands kept in the emitted frames');
  const two = driveBoth(new HoldSegmenter(), [[600, A, B], [600, A, handShape(0)], [300, null, null]]);
  assert.equal(two.length, 2, 'second hand changed shape while the first stayed');
  assert.equal(driveBoth(new HoldSegmenter(), [[1500, A, null]]).length, 1, 'one-handed letters still work');
  const shaky = (() => { const hs = new HoldSegmenter(); const out = []; let t = 0;
    for (; t < 1500; t += 33) { const ev = hs.push(both(t, A, handShape(1, 0.3 * Math.sin(t / 80)))); if (ev) out.push(ev); } return out; })();
  assert.equal(shaky.length, 0, 'one hand moving prevents a hold');
});

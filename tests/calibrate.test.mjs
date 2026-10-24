import test from 'node:test';
import assert from 'node:assert/strict';
import { Calibrator, computeCalibration, swings } from '../frontend/js/calibrate.js';
import { analyzeNonManual } from '../frontend/js/nonmanual.js';

const pose = (nx = 0.9, ny = 0.25) => [nx, ny, 0, 0.73, 0.5, 0, 1.07, 0.5, 0, 0.7, 0.7, 0, 1.1, 0.7, 0, 0.7, 0.9, 0, 1.1, 0.9, 0];
// a signer whose movements have `amp` shoulder-widths of excursion (shoulder width .34)
function person(amp, brow = 0.5) {
  const mk = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
  const jitter = (i) => 0.0008 * ((i * 7) % 5 - 2);
  return {
    neutral: mk(60, (i) => ({ p: pose(0.9 + jitter(i), 0.25 + jitter(i + 1)), b: 0.08 })),
    shake: mk(80, (i) => ({ p: pose(0.9 + 0.34 * amp * Math.sin(i / 3), 0.25), b: 0.08 })),
    nod: mk(80, (i) => ({ p: pose(0.9, 0.25 + 0.34 * amp * Math.sin(i / 3)), b: 0.08 })),
    brow: mk(80, (i) => ({ p: pose(), b: 0.08 + brow * (0.5 + 0.5 * Math.sin(i / 4)) })),
  };
}

test('swings measures extreme-to-extreme amplitudes', () => {
  const s = Array.from({ length: 60 }, (_, i) => Math.sin(i / 3));
  const a = swings(s, 0.05);
  assert.ok(a.length >= 4);
  assert.ok(Math.abs(a[1] - 2) < 0.1);
});

test('calibration adapts to a signer with small head movements', () => {
  const small = person(0.025);   // peak amplitude 0.025 shoulder widths: default thresholds miss this
  const shakeFresh = Array.from({ length: 60 }, (_, i) => ({ p: pose(0.9 + 0.34 * 0.025 * Math.sin(i / 3)) }));
  assert.equal(analyzeNonManual(shakeFresh).negation, false, 'defaults miss a small shake');
  const cal = computeCalibration(small);
  assert.ok(cal.ok && cal.shakeSwing < 0.07, JSON.stringify(cal));
  assert.equal(analyzeNonManual(shakeFresh, 0, { shakeSwing: cal.shakeSwing, nodSwing: cal.nodSwing }).negation, true);
  const still = Array.from({ length: 60 }, (_, i) => ({ p: pose(0.9 + 0.0008 * ((i * 7) % 5 - 2)) }));
  const r = analyzeNonManual(still, 0, { shakeSwing: cal.shakeSwing, nodSwing: cal.nodSwing });
  assert.equal(r.negation || r.affirm, false, 'calibrated thresholds still ignore keeping still');
});

test('calibrated eyebrow threshold separates raised from resting', () => {
  const cal = computeCalibration(person(0.1, 0.5));
  assert.ok(cal.browDelta > 0.1 && Math.abs(cal.browBase - 0.08) < 0.01, JSON.stringify(cal));
  const rest = Array.from({ length: 30 }, () => ({ p: pose(), b: 0.09 }));
  const up = Array.from({ length: 30 }, () => ({ p: pose(), b: 0.5 }));
  assert.equal(analyzeNonManual(rest, cal.browBase, { browDelta: cal.browDelta }).question, false);
  assert.equal(analyzeNonManual(up, cal.browBase, { browDelta: cal.browDelta }).question, true);
});

test('warnings instead of nonsense when the gesture is not distinguishable', () => {
  const cal = computeCalibration(person(0.0015, 0.01));
  assert.equal(cal.shakeSwing, undefined);
  assert.equal(cal.browDelta, undefined);
  assert.ok(cal.warnings.length >= 2);
});

test('Calibrator walks through the steps by frame time and finishes', () => {
  const p = person(0.1);
  const c = new Calibrator(true);
  const seen = new Set();
  let res, t = 0;
  for (let k = 0; k < 1000 && !(res && res.done); k++) {
    const stepId = c.step?.id;
    const src = p[stepId] || p.neutral;
    res = c.push({ ...src[k % src.length], t: (t += 33) });
    if (res.step) seen.add(res.step.id);
  }
  assert.ok(res.done && res.result.ok);
  assert.deepEqual([...seen], ['neutral', 'shake', 'nod', 'brow']);
  assert.equal(new Calibrator(false).steps.length, 3, 'brow step skipped without a face model');
});

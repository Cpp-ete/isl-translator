import test from 'node:test';
import assert from 'node:assert/strict';
import { viewFor, drawFrame, HAND_LINKS } from '../frontend/js/player.js';

const pose = [0.9, 0.25, 0, 0.73, 0.5, 0, 1.07, 0.5, 0, 0.7, 0.7, 0, 1.1, 0.7, 0, 0.7, 0.9, 0, 1.1, 0.9, 0];
const hand = (x, y) => Array.from({ length: 21 }, (_, i) => [x + 0.01 * i, y - 0.005 * i, 0]).flat();

function fakeCtx() {
  const calls = [];
  return new Proxy({ calls }, { get: (t, k) => (k in t ? t[k] : (...a) => calls.push(String(k))), set: () => true });
}

test('view: body-anchored scale keeps shoulders centred and everything on screen', () => {
  const frames = Array.from({ length: 10 }, (_, i) => ({ p: pose, r: hand(1.0 + 0.02 * i, 0.4) }));
  const v = viewFor(frames, 640, 480);
  const sx = (x) => x * v.scale + v.ox;
  assert.ok(Math.abs((sx(0.73) + sx(1.07)) / 2 - 320) < 1, 'mid-shoulder at the centre');
  for (const f of frames) for (let i = 0; i < 21; i++) {
    const px = sx(f.r[i * 3]), py = f.r[i * 3 + 1] * v.scale + v.oy;
    assert.ok(px >= 0 && px <= 640 && py >= 0 && py <= 480, `point ${px},${py}`);
  }
});

test('view: hands far from the body zoom out instead of leaving the canvas', () => {
  const v = viewFor([{ p: pose, r: hand(2.5, 0.2) }], 640, 480);
  const px = 2.5 * v.scale + v.ox;
  assert.ok(px <= 640);
});

test('view without pose falls back to fitting the hand', () => {
  const v = viewFor([{ r: hand(0.5, 0.5) }], 640, 480);
  assert.ok(Number.isFinite(v.scale) && v.scale > 0);
  assert.deepEqual(viewFor([], 640, 480), { scale: 1, ox: 0, oy: 0 });
});

test('drawFrame draws a full skeleton: 21 joints + links per visible hand', () => {
  const ctx = fakeCtx();
  const f = { p: pose, l: hand(0.8, 0.6), r: hand(1.0, 0.6) };
  drawFrame(ctx, f, viewFor([f], 640, 480), 640, 480);
  assert.ok(ctx.calls.filter((c) => c === 'arc').length >= 2 * 21 + 3);
  assert.ok(ctx.calls.filter((c) => c === 'stroke').length >= 2 * HAND_LINKS.length);
  drawFrame(ctx, { p: null, l: null, r: null }, { scale: 1, ox: 0, oy: 0 }, 640, 480);   // empty frame: no crash
});

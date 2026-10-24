import test from 'node:test';
import assert from 'node:assert/strict';
import { assignHands } from '../frontend/js/handassign.js';

const hand = (x, y, name, score = 0.9) => ({ flat: [x, y, 0, ...new Array(60).fill(0)], name, score });
const W = { l: [0.6, 0.8], r: [1.2, 0.8] };

test('two hands with swapped labels are fixed by the pose wrists', () => {
  const out = assignHands([hand(0.6, 0.8, 'Right'), hand(1.2, 0.8, 'Left')], W);
  assert.equal(out.l[0], 0.6); assert.equal(out.r[0], 1.2);
});
test('single hand with the wrong label goes to the nearest wrist', () => {
  const out = assignHands([hand(1.18, 0.7, 'Left')], W);
  assert.equal(out.l, null); assert.equal(out.r[0], 1.18);
});
test('no pose: falls back to the label', () => {
  const out = assignHands([hand(0.5, 0.5, 'Left')], { l: null, r: null });
  assert.ok(out.l && !out.r);
});
test('single hand midway between wrists: falls back to the label', () => {
  const out = assignHands([hand(0.9, 0.8, 'Right')], W);
  assert.ok(out.r && !out.l);
});
test('two hands, ambiguous distances: label used', () => {
  const out = assignHands([hand(0.9, 0.8, 'Left'), hand(0.91, 0.8, 'Right')], W);
  assert.ok(out.l && out.r);
});
test('no hands', () => {
  assert.deepEqual(assignHands([], W), { l: null, r: null });
});

// Lab 10 TC-35..TC-38: the browser's confidence rule (decision table + boundary values), same as backend/model.py.
import test from 'node:test';
import assert from 'node:assert/strict';
import { stateOf } from '../frontend/js/confidence.js';

const TH = { reject_prob: 0.3, reject_novelty: 2.5, confident_prob: 0.6, confident_margin: 0.1, confident_novelty: 1.5 };
const P = (p1, p2, nov) => [{ id: 'a', prob: p1, novelty: nov }, { id: 'b', prob: p2 }];

test('TC-35 DT: low probability or unlike any taught sign -> not understood', () => {
  assert.equal(stateOf(P(0.2, 0.1, 0.5), TH), 'rejected');
  assert.equal(stateOf(P(0.9, 0.05, 3.0), TH), 'rejected');
  assert.equal(stateOf([], TH), 'rejected');
});

test('TC-36 DT: every confident condition met -> confident', () => {
  assert.equal(stateOf(P(0.9, 0.05, 1.0), TH), 'confident');
  assert.equal(stateOf([{ id: 'a', prob: 0.9 }], TH), 'confident');   // no novelty score available
});

test('TC-37 DT: one confident condition missing -> uncertain', () => {
  assert.equal(stateOf(P(0.65, 0.6, 1.0), TH), 'uncertain');   // margin too small
  assert.equal(stateOf(P(0.9, 0.05, 2.0), TH), 'uncertain');   // looks unusual
  assert.equal(stateOf(P(0.45, 0.1, 1.0), TH), 'uncertain');   // probability too low
});

test('TC-38 BVA: values exactly at the cut-offs (regression: 0.6 - 0.5 < 0.1 in floating point)', () => {
  assert.equal(stateOf(P(0.3, 0.1, 1.0), TH), 'uncertain');
  assert.equal(stateOf(P(0.6, 0.5, 1.5), TH), 'confident');
});

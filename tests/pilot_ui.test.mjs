// Confidence states, camera-setup checker and speech fallbacks (pure modules used by the UI).
import test from 'node:test';
import assert from 'node:assert/strict';
import { stateOf, DEFAULT_THRESHOLDS as TH } from '../frontend/js/confidence.js';
import { assess, brightness } from '../frontend/js/camcheck.js';
import { Speech } from '../frontend/js/speech.js';

test('confidence states match the server rule', () => {
  assert.equal(stateOf([], TH), 'rejected');
  assert.equal(stateOf([{ prob: 0.9, novelty: 0.8 }, { prob: 0.05 }], TH), 'confident');
  assert.equal(stateOf([{ prob: 0.9, novelty: 3.0 }, { prob: 0.05 }], TH), 'rejected');
  assert.equal(stateOf([{ prob: 0.2 }, { prob: 0.1 }], TH), 'rejected');
  assert.equal(stateOf([{ prob: 0.5 }, { prob: 0.45 }], TH), 'uncertain');
  assert.equal(stateOf([{ prob: 0.9, novelty: 2.0 }, { prob: 0.05 }], TH), 'uncertain');
  assert.equal(stateOf([{ prob: 0.65 }], { ...TH, confident_prob: 0.7 }), 'uncertain');   // calibrated cut-offs apply
});

const pose = (sw) => [0.5, 0.3, 0, 0.5 - sw / 2, 0.5, 0, 0.5 + sw / 2, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const byId = (r) => Object.fromEntries(r.map((x) => [x.id, x.ok]));

test('camera check: good setup', () => {
  const frames = Array.from({ length: 30 }, (_, i) => ({ p: pose(0.3), hasHand: i > 20 }));
  assert.deepEqual(byId(assess(frames, 120)), { light: true, body: true, distance: true, hands: true });
});

test('camera check: dark, far, no hands, no body', () => {
  const far = Array.from({ length: 30 }, () => ({ p: pose(0.08), hasHand: false }));
  assert.deepEqual(byId(assess(far, 30)), { light: false, body: true, distance: false, hands: false });
  assert.match(assess(far, 30).find((x) => x.id === 'distance').msg, /closer/);
  const nobody = Array.from({ length: 30 }, () => ({ p: null, hasHand: true }));
  assert.deepEqual(byId(assess(nobody, 250)), { light: false, body: false, distance: null, hands: true });
  assert.equal(byId(assess([{ p: pose(0.8), hasHand: true }], null)).distance, false);   // too close
});

test('brightness of an RGBA buffer', () => {
  assert.equal(Math.round(brightness(new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255]))), 128);
});

test('speech fails gracefully without speechSynthesis or voices', () => {
  const none = new Speech({});
  assert.equal(none.supported(), false);
  assert.equal(none.speak('hello'), false);
  const spoken = [];
  const synth = (voices) => ({ getVoices: () => voices, cancel() {}, speak: (u) => spoken.push(u) });
  class U { constructor(t) { this.text = t; } }
  const silent = new Speech({ speechSynthesis: synth([]), SpeechSynthesisUtterance: U });
  assert.equal(silent.available(), false);
  assert.equal(silent.speak('hello'), false);
  const voices = [{ name: 'B', lang: 'en-GB', voiceURI: 'b' }, { name: 'A', lang: 'en-IN', voiceURI: 'a' }, { name: 'H', lang: 'hi-IN', voiceURI: 'h' }];
  const s = new Speech({ speechSynthesis: synth(voices), SpeechSynthesisUtterance: U });
  assert.deepEqual(s.voicesFor('en-IN').map((v) => v.name), ['A', 'B']);
  assert.equal(s.speak('hello'), true);
  assert.equal(spoken[0].voice.name, 'A');
  s.voiceURI = 'h';
  s.speak('namaste');
  assert.equal(spoken[1].voice.lang, 'hi-IN');
});

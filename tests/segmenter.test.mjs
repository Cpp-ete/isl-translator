import test from 'node:test';
import assert from 'node:assert/strict';
import { Segmenter, annotateFrame } from '../frontend/js/segmenter.js';

const POSE = [0.9, 0.25, 0, 0.73, 0.5, 0, 1.07, 0.5, 0, 0.7, 0.7, 0, 1.1, 0.7, 0, 0.7, 0.9, 0, 1.1, 0.9, 0]; // shoulders y=.5, width .34
const hand = (wristY) => { const a = new Array(63).fill(0.9); a[0] = 0.9; a[1] = wristY; return a; };
// 30 fps stream builder
const frame = (t, wristY) => annotateFrame({ t, l: null, r: wristY == null ? null : hand(wristY), p: POSE });
const HIGH = 0.45;   // above shoulder line  -> raised
const LOW = 1.2;     // far below (>1.1 shoulder widths under the shoulders) -> not raised

// realistic hand: wrist -> middle-finger base is 0.11 (about 11% of the image height)
const realHand = (x, y) => { const a = new Array(63).fill(0.9); a[0] = x; a[1] = y; a[27] = x; a[28] = y - 0.11; return a; };
const still = (t, y = HIGH) => annotateFrame({ t, l: null, r: realHand(0.9, y), p: POSE });
const moving = (t, y = HIGH) => annotateFrame({ t, l: null, r: realHand(0.9 + 0.06 * Math.sin(t / 120), y + 0.04 * Math.cos(t / 90)), p: POSE });

function run(seg, spans) {
  // spans: [startMs, endMs, wristY|null]; returns events
  const events = [];
  let t = 0;
  for (const [s, e, y] of spans) {
    for (t = Math.max(t, s); t < e; t += 33) {
      const ev = seg.push(frame(t, y));
      if (ev) events.push({ ...ev, at: t });
    }
  }
  return events;
}

test('annotateFrame: raised vs resting vs no pose', () => {
  assert.equal(frame(0, HIGH).raised, true);
  assert.equal(frame(0, LOW).raised, false);
  assert.equal(frame(0, null).hasHand, false);
  const noPose = annotateFrame({ t: 0, l: null, r: hand(LOW), p: null });
  assert.equal(noPose.raised, true, 'without pose any visible hand counts');
});

test('two signs separated by lowered hands -> two end events', () => {
  const seg = new Segmenter();
  const ev = run(seg, [[0, 300, null], [300, 1100, HIGH], [1100, 1800, LOW], [1800, 2600, HIGH], [2600, 3400, null]]);
  const kinds = ev.map((e) => e.type);
  assert.deepEqual(kinds, ['start', 'end', 'start', 'end']);
  const ends = ev.filter((e) => e.type === 'end');
  assert.ok(ends[0].frames.length >= 22 && ends[0].frames.length <= 40, `len ${ends[0].frames.length}`);
  assert.ok(ends[0].durationMs >= 700 && ends[0].durationMs <= 900);
  assert.equal(Object.keys(ends[0].frames[0]).sort().join(), 'l,p,r', 'wire frames only carry landmarks');
});

test('short accidental raise is discarded', () => {
  const seg = new Segmenter();
  const ev = run(seg, [[0, 300, null], [300, 460, HIGH], [460, 1500, LOW]]);
  assert.deepEqual(ev.map((e) => e.type), ['start', 'discard']);
});

test('brief tracking dropout inside a sign does not split it', () => {
  const seg = new Segmenter();
  const ev = run(seg, [[0, 100, null], [100, 700, HIGH], [700, 900, null], [900, 1500, HIGH], [1500, 2300, null]]);
  assert.deepEqual(ev.map((e) => e.type), ['start', 'end']);
});

test('pre-roll frames are included', () => {
  const seg = new Segmenter();
  const ev = run(seg, [[0, 330, LOW], [330, 1100, HIGH], [1100, 1900, LOW]]);
  const end = ev.find((e) => e.type === 'end');
  const first = end.frames[0];
  assert.equal(first.r[1], LOW, 'first kept frame comes from before the raise');
});

test('very long moving sign is cut once and does not retrigger until hands drop', () => {
  const seg = new Segmenter({ maxMs: 2000 });
  const kinds = [], ends = [];
  const push = (f) => { const ev = seg.push(f); if (ev) { kinds.push(ev.type); if (ev.type === 'end') ends.push(ev); } };
  for (let t = 0; t < 100; t += 33) push(frame(t, null));
  for (let t = 100; t < 6000; t += 33) push(moving(t));          // keeps moving past maxMs
  for (let t = 6000; t < 6800; t += 33) push(frame(t, LOW));
  for (let t = 6800; t < 7600; t += 33) push(moving(t));
  for (let t = 7600; t < 8400; t += 33) push(frame(t, LOW));
  assert.deepEqual(kinds, ['start', 'end', 'start', 'end']);
  assert.equal(ends[0].forced, true);
});

// ---- hands that stay raised (resting in view) must still end a sign -----------------------

test('default raise line is not near the bottom of the frame', () => {
  // wrist 0.2 below the shoulder line (0.7): resting hands in a lap must not count as raised
  assert.equal(frame(0, 0.80).raised, false);
  assert.equal(frame(0, 0.55).raised, true);
});

test('a raised hand that stops moving ends the sign by itself', () => {
  const seg = new Segmenter();
  const events = [];
  for (let t = 0; t < 4000; t += 33) {
    const ev = seg.push(t < 330 ? frame(t, null) : t < 1500 ? moving(t) : still(t));
    if (ev) events.push({ ...ev, at: t });
  }
  assert.deepEqual(events.map((e) => e.type), ['start', 'end']);
  const end = events[1];
  assert.ok(end.at < 1500 + 1300, `ended at ${end.at}`);
  assert.ok(end.durationMs > 900 && end.durationMs < 1700, `duration ${end.durationMs}`);
});

test('a moving hand is not cut off by the stillness rule', () => {
  const seg = new Segmenter();
  const events = [];
  for (let t = 0; t < 3000; t += 33) {
    const ev = seg.push(t < 330 ? frame(t, null) : moving(t));
    if (ev) events.push(ev);
  }
  assert.deepEqual(events.map((e) => e.type), ['start']);
});

test('forceEnd finishes the sign in progress and is a no-op when idle', () => {
  const seg = new Segmenter();
  assert.equal(seg.forceEnd(), null);
  for (let t = 0; t < 1600; t += 33) seg.push(t < 330 ? frame(t, null) : moving(t));
  assert.equal(seg.status, 'capturing');
  const ev = seg.forceEnd();
  assert.equal(ev.type, 'end');
  assert.ok(ev.frames.length > 20);
  assert.equal(seg.status, 'idle');
  assert.equal(seg.forceEnd(), null);
});

test('after the sign ends by stillness the next sign still works', () => {
  const seg = new Segmenter();
  const types = [];
  const push = (f) => { const ev = seg.push(f); if (ev) types.push(ev.type); };
  for (let t = 0; t < 330; t += 33) push(frame(t, null));
  for (let t = 330; t < 1400; t += 33) push(moving(t));
  for (let t = 1400; t < 2800; t += 33) push(still(t));       // ends here
  for (let t = 2800; t < 3200; t += 33) push(frame(t, LOW));  // hands go down
  for (let t = 3200; t < 4300; t += 33) push(moving(t));
  for (let t = 4300; t < 5600; t += 33) push(frame(t, null));
  assert.deepEqual(types, ['start', 'end', 'start', 'end']);
});

test('a hand left still in the air after a sign does not trigger an endless series of signs', () => {
  const seg = new Segmenter();
  const types = [];
  const push = (f) => { const ev = seg.push(f); if (ev) types.push(ev.type); };
  for (let t = 0; t < 330; t += 33) push(frame(t, null));
  for (let t = 330; t < 1400; t += 33) push(moving(t));
  for (let t = 1400; t < 9000; t += 33) push(still(t));          // hand stays up, motionless, for 7+ s
  assert.deepEqual(types, ['start', 'end']);
  assert.equal(seg.waitingForLower, true);
  for (let t = 9000; t < 9500; t += 33) push(frame(t, LOW));     // lowering re-arms it
  assert.equal(seg.waitingForLower, false);
});

test('finger movement alone (wrist still) keeps a sign alive', () => {
  const seg = new Segmenter();
  const types = [];
  for (let t = 0; t < 330; t += 33) { const ev = seg.push(frame(t, null)); if (ev) types.push(ev.type); }
  for (let t = 330; t < 3500; t += 33) {
    const h = realHand(0.9, HIGH);
    h[24] = 0.9 + 0.08 * Math.sin(t / 150);                      // index fingertip x wiggles
    const ev = seg.push(annotateFrame({ t, l: null, r: h, p: POSE })); if (ev) types.push(ev.type);
  }
  assert.deepEqual(types, ['start']);
});

test('forceEnd blocks re-triggering until the hands are lowered', () => {
  const seg = new Segmenter();
  for (let t = 0; t < 330; t += 33) seg.push(frame(t, null));
  for (let t = 330; t < 1400; t += 33) seg.push(moving(t));
  assert.equal(seg.forceEnd().type, 'end');
  const again = [];
  for (let t = 1400; t < 2400; t += 33) { const ev = seg.push(moving(t)); if (ev) again.push(ev.type); }
  assert.deepEqual(again, [], 'still waiting for the hands to be lowered');
  for (let t = 2400; t < 2800; t += 33) seg.push(frame(t, LOW));
  for (let t = 2800; t < 3200; t += 33) { const ev = seg.push(moving(t)); if (ev) again.push(ev.type); }
  assert.deepEqual(again, ['start']);
});

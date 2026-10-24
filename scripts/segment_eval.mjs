// Replays real dataset clips (one sign each) through the live sign segmenter and measures how often it
// cuts each clip into exactly one sign, for the current defaults and a grid of alternatives.
//
//   python scripts/export_clips.py clips.json          # landmark frames of the imported video clips
//   node scripts/segment_eval.mjs clips.json [--fps 25] [--out reports/segmentation.json]
//
// Each clip starts and ends with the hands at rest, so the right answer is always "one segment".
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { Segmenter, annotateFrame, DEFAULTS } from '../frontend/js/segmenter.js';

const args = process.argv.slice(2);
const opt = (name, d) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : d; };
const clips = JSON.parse(readFileSync(args[0], 'utf8'));
const fps = Number(opt('--fps', 25));
const out = opt('--out', null);

function run(frames, params) {
  const seg = new Segmenter(params);
  const dt = 1000 / fps;
  let t = 1000; const events = [];
  const rest = { l: null, r: null, p: frames.find((f) => f.p)?.p || null };
  const seq = [...Array(10).fill(rest), ...frames, ...Array(Math.ceil(1500 / dt)).fill(rest)];   // idle before/after
  for (const f of seq) {
    t += dt;
    const ev = seg.push(annotateFrame({ l: f.l || null, r: f.r || null, p: f.p || null, t }, params.raiseLine ?? DEFAULTS.raiseLine));
    if (ev && ev.type !== 'start') events.push(ev.type);
  }
  return events;
}

function score(params) {
  const res = { one: 0, none: 0, split: 0, n: clips.length };
  for (const c of clips) {
    const ends = run(c.frames, params).filter((e) => e === 'end').length;
    if (ends === 1) res.one += 1; else if (ends === 0) res.none += 1; else res.split += 1;
  }
  res.rate = res.one / res.n;
  return res;
}

const handSpan = clips.map((c) => c.frames.filter((f) => f.l || f.r).length * 1000 / fps).sort((a, b) => a - b);
const q = (p) => Math.round(handSpan[Math.floor(p * (handSpan.length - 1))]);
console.log(`${clips.length} clips; hand-visible time ms: p5 ${q(0.05)}, median ${q(0.5)}, p95 ${q(0.95)}, max ${q(1)}`);

const base = score({ ...DEFAULTS });
console.log(`defaults ${JSON.stringify({ stillMs: DEFAULTS.stillMs, endGapMs: DEFAULTS.endGapMs, raiseLine: DEFAULTS.raiseLine })}: ` +
  `one sign ${(100 * base.rate).toFixed(1)}%  (none ${base.none}, split ${base.split})`);

const grid = [];
for (const stillMs of [700, 900, 1200, 1500, 2000]) {
  for (const endGapMs of [300, 450, 700]) {
    for (const raiseLine of [0.6, 0.9, 1.2]) {
      const r = score({ ...DEFAULTS, stillMs, endGapMs, raiseLine });
      grid.push({ stillMs, endGapMs, raiseLine, ...r });
    }
  }
}
grid.sort((a, b) => b.rate - a.rate || a.stillMs - b.stillMs);
console.log('best settings:');
for (const g of grid.slice(0, 8)) {
  console.log(`  stillMs ${g.stillMs}  endGapMs ${g.endGapMs}  raiseLine ${g.raiseLine}: one sign ${(100 * g.rate).toFixed(1)}% (none ${g.none}, split ${g.split})`);
}
if (out) {
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify({ clips: clips.length, fps, hand_ms: { p5: q(0.05), median: q(0.5), p95: q(0.95), max: q(1) }, defaults: base, grid }, null, 1));
}

// Live-app parity: run the browser's own segmenter (frontend/js/segmenter.js) over recorded clips and report
// which frames the live app would send to /api/predict.
//   node scripts/parity/segment_samples.mjs <in.json> <out.json> [fps=30] [raiseLine=0.6]
// in.json: [{key, frames:[{l,r,p}]}]; out.json: [{key, segments:[[firstIndex, lastIndex], ...], discarded}]
import fs from 'node:fs';
import { Segmenter, annotateFrame } from '../../frontend/js/segmenter.js';

const [, , inPath, outPath, fpsArg, raiseArg] = process.argv;
const fps = Number(fpsArg || 30);
const raiseLine = Number(raiseArg || 0.6);
const items = JSON.parse(fs.readFileSync(inPath, 'utf8'));
const out = [];
for (const { key, frames } of items) {
  const seg = new Segmenter({ raiseLine });
  const index = new Map();                       // wire frames keep the same l/r/p arrays -> map back to indices
  const segments = [];
  let discarded = 0;
  const lastPose = [...frames].reverse().find((f) => f.p)?.p || null;
  // the clip, then 0.75 s without hands (the signer lowers the hands), like the app's test hook
  const seq = frames.concat(Array.from({ length: Math.round(fps * 0.75) }, () => ({ l: null, r: null, p: lastPose })));
  seq.forEach((f, i) => {
    const fr = { l: f.l || null, r: f.r || null, p: f.p || null, t: 1000 + (i * 1000) / fps };
    if (i < frames.length) for (const k of ['l', 'r', 'p']) if (fr[k]) index.set(fr[k], i);
    const ev = seg.push(annotateFrame(fr, raiseLine));
    if (ev?.type === 'end') {
      const idx = ev.frames.map((w) => index.get(w.p) ?? index.get(w.l) ?? index.get(w.r)).filter((x) => x !== undefined);
      if (idx.length) segments.push([Math.min(...idx), Math.max(...idx)]);
    } else if (ev?.type === 'discard') discarded += 1;
  });
  out.push({ key, segments, discarded });
}
fs.writeFileSync(outPath, JSON.stringify(out));
console.log(`segmented ${out.length} clips`);

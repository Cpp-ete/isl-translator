// Decide which detected hand is the signer's left or right.
// MediaPipe's own Left/Right label is often wrong when the person is not facing the camera
// squarely or the image is mirrored; the pose model's wrists are anchored to the arms, so a
// hand is matched to the nearest pose wrist. The label is only the fallback.
// hands: [{ flat: number[63], name: 'Left'|'Right'|undefined, score }]; wrists: { l:[x,y]|null, r:[x,y]|null }
// (all in the same aspect-scaled image coordinates). Returns { l, r } with the flat arrays.
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const wristOf = (flat) => [flat[0], flat[1]];

function byLabel(hands) {
  const out = { l: null, r: null };
  for (const h of [...hands].sort((a, b) => (b.score ?? 0) - (a.score ?? 0))) {
    let key = h.name === 'Left' ? 'l' : 'r';
    if (out[key]) key = key === 'l' ? 'r' : 'l';
    if (out[key]) continue;
    out[key] = h.flat;
  }
  return out;
}

export function assignHands(hands, wrists) {
  if (!hands.length) return { l: null, r: null };
  const w = wrists || {};
  if (!w.l || !w.r) {
    // Only one wrist known: still trust it for a single hand that is clearly next to it.
    return byLabel(hands);
  }
  const span = Math.max(dist(w.l, w.r), 0.2);   // wrists can be very close; keep a floor
  if (hands.length === 1) {
    const p = wristOf(hands[0].flat);
    const dl = dist(p, w.l), dr = dist(p, w.r);
    if (Math.min(dl, dr) < 0.8 * Math.max(dl, dr) && Math.min(dl, dr) < span) {
      return dl < dr ? { l: hands[0].flat, r: null } : { l: null, r: hands[0].flat };
    }
    return byLabel(hands);
  }
  const [a, b] = [...hands].sort((x, y) => (y.score ?? 0) - (x.score ?? 0)).slice(0, 2);
  const pa = wristOf(a.flat), pb = wristOf(b.flat);
  const straight = dist(pa, w.l) + dist(pb, w.r);   // a=left, b=right
  const swapped = dist(pa, w.r) + dist(pb, w.l);
  if (Math.abs(straight - swapped) < 0.05 * span) return byLabel(hands);
  return straight < swapped ? { l: a.flat, r: b.flat } : { l: b.flat, r: a.flat };
}

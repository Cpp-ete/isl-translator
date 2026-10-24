// Camera-setup checker (pure logic, no DOM): is the signer visible, close enough, and is it light enough?
// Input: recent annotated frames ({hasHand, p}) and a mean brightness 0-255 of a small video thumbnail.
// Pose layout (7 points x,y,z; x already scaled by the aspect ratio): 0 nose, 1 L shoulder, 2 R shoulder, ...

export const LIMITS = {
  dark: 60,          // mean brightness below this: too dark
  bright: 235,       // above this: washed out / backlit
  far: 0.14,         // shoulder width below this many image heights: too far away
  near: 0.62,        // above: too close (hands leave the picture)
  minBody: 0.6,      // body (shoulders) must be found in this share of recent frames
};

export function brightness(rgba) {
  let s = 0; let n = 0;
  for (let i = 0; i < rgba.length; i += 4) { s += 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]; n += 1; }
  return n ? s / n : 0;
}

const shoulderWidth = (p) => Math.hypot(p[3] - p[6], p[4] - p[7]);

/** Returns [{id, ok, msg}] for: light, body, distance, hands. */
export function assess(frames, light, lim = LIMITS) {
  const out = [];
  if (light == null) out.push({ id: 'light', ok: null, msg: 'Brightness not measured yet' });
  else if (light < lim.dark) out.push({ id: 'light', ok: false, msg: 'Too dark: turn on a light or face a window' });
  else if (light > lim.bright) out.push({ id: 'light', ok: false, msg: 'Too bright or backlit: do not sit with a window behind you' });
  else out.push({ id: 'light', ok: true, msg: 'Lighting is fine' });

  const recent = frames.slice(-45);
  const withBody = recent.filter((f) => f.p && f.p.length === 21);
  if (!recent.length || withBody.length < lim.minBody * recent.length) {
    out.push({ id: 'body', ok: false, msg: 'Head and shoulders not found: sit facing the camera' });
    out.push({ id: 'distance', ok: null, msg: 'Distance unknown until your shoulders are visible' });
  } else {
    out.push({ id: 'body', ok: true, msg: 'Head and shoulders visible' });
    const sw = withBody.map((f) => shoulderWidth(f.p)).sort((a, b) => a - b)[Math.floor(withBody.length / 2)];
    if (sw < lim.far) out.push({ id: 'distance', ok: false, msg: 'Too far away: move closer to the camera' });
    else if (sw > lim.near) out.push({ id: 'distance', ok: false, msg: 'Too close: move back so both hands fit in the picture' });
    else out.push({ id: 'distance', ok: true, msg: 'Distance is good' });
  }
  const hands = recent.filter((f) => f.hasHand).length;
  out.push(hands ? { id: 'hands', ok: true, msg: 'Hands visible' } : { id: 'hands', ok: false, msg: 'Raise a hand in front of your chest so it can be seen' });
  return out;
}

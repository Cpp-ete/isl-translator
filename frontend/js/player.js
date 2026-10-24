// Replays recorded landmark samples as a skeleton animation (text -> sign).
// Pure drawing helpers + a small playback class; no network.
// Wire frame: {l:[63]|null, r:[63]|null, p:[21]|null}; x is already multiplied by the camera aspect
// ratio, so x and y share one scale. Frames are shown as the camera saw them (not mirrored).

export const HAND_LINKS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];

/** Scale/offset so that every frame of a sign fits and signs share a consistent size. */
export function viewFor(frames, W, H) {
  const sh = [];
  const pts = [];
  for (const f of frames) {
    if (f.p && f.p.length === 21) {
      const w = Math.hypot(f.p[3] - f.p[6], f.p[4] - f.p[7]);
      if (w > 0.05) sh.push({ w, cx: (f.p[3] + f.p[6]) / 2, cy: (f.p[4] + f.p[7]) / 2 });
    }
    for (const h of [f.l, f.r]) if (h) for (let i = 0; i < 21; i++) pts.push([h[i * 3], h[i * 3 + 1]]);
  }
  if (sh.length) {
    const m = (k) => sh.reduce((s, v) => s + v[k], 0) / sh.length;
    let scale = (0.28 * W) / m('w');
    // zoom out if the hands leave the canvas
    const cx = W / 2 - m('cx') * scale, cy = H * 0.55 - m('cy') * scale;
    let fit = 1;
    for (const [x, y] of pts) {
      const px = x * scale + cx, py = y * scale + cy;
      if (px < 20) fit = Math.min(fit, (W / 2 - 20) / Math.max(1, W / 2 - px));
      if (px > W - 20) fit = Math.min(fit, (W / 2 - 20) / Math.max(1, px - W / 2));
      if (py < 20) fit = Math.min(fit, (H * 0.55 - 20) / Math.max(1, H * 0.55 - py));
      if (py > H - 20) fit = Math.min(fit, (H * 0.45 - 20) / Math.max(1, py - H * 0.55));
    }
    scale *= Math.max(0.12, fit);
    return { scale, ox: W / 2 - m('cx') * scale, oy: H * 0.55 - m('cy') * scale };
  }
  if (!pts.length) return { scale: 1, ox: 0, oy: 0 };
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const bw = Math.max(...xs) - Math.min(...xs) || 1, bh = Math.max(...ys) - Math.min(...ys) || 1;
  const scale = Math.min(W / bw, H / bh) * 0.7;
  return { scale, ox: W / 2 - ((Math.max(...xs) + Math.min(...xs)) / 2) * scale, oy: H / 2 - ((Math.max(...ys) + Math.min(...ys)) / 2) * scale };
}

export function drawFrame(ctx, f, v, W, H) {
  ctx.clearRect(0, 0, W, H);
  const X = (x) => x * v.scale + v.ox, Y = (y) => y * v.scale + v.oy;
  const line = (ax, ay, bx, by) => { ctx.beginPath(); ctx.moveTo(X(ax), Y(ay)); ctx.lineTo(X(bx), Y(by)); ctx.stroke(); };
  ctx.lineCap = 'round';
  const p = f.p && f.p.length === 21 ? f.p : null;
  if (p) {
    ctx.strokeStyle = '#60a5fa'; ctx.lineWidth = 5;
    line(p[3], p[4], p[6], p[7]);                                   // shoulders
    line(p[3], p[4], p[9], p[10]); line(p[9], p[10], p[15], p[16]); // left arm
    line(p[6], p[7], p[12], p[13]); line(p[12], p[13], p[18], p[19]); // right arm
    const sw = Math.hypot(p[3] - p[6], p[4] - p[7]);
    ctx.fillStyle = '#334155'; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 0.42 * sw * v.scale, 0, 6.3); ctx.fill();
    ctx.fillStyle = '#e2e8f0';
    for (const [dx, dy] of [[-0.12, -0.05], [0.12, -0.05]]) { ctx.beginPath(); ctx.arc(X(p[0] + dx * sw), Y(p[1] + dy * sw), 3, 0, 6.3); ctx.fill(); }
  }
  for (const [h, col] of [[f.l, '#34d399'], [f.r, '#fbbf24']]) {
    if (!h) continue;
    ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.fillStyle = col;
    if (p) {   // forearm joins the hand
      const w = h === f.l ? [p[15], p[16]] : [p[18], p[19]];
      ctx.strokeStyle = '#60a5fa'; ctx.lineWidth = 5; line(w[0], w[1], h[0], h[1]); ctx.strokeStyle = col; ctx.lineWidth = 3;
    }
    for (const [a, b] of HAND_LINKS) line(h[a * 3], h[a * 3 + 1], h[b * 3], h[b * 3 + 1]);
    for (let i = 0; i < 21; i++) { ctx.beginPath(); ctx.arc(X(h[i * 3]), Y(h[i * 3 + 1]), 3.2, 0, 6.3); ctx.fill(); }
  }
}

export class SignPlayer {
  constructor(canvas, { fps = 24 } = {}) {
    this.canvas = canvas; this.ctx = canvas.getContext('2d'); this.fps = fps; this.speed = 1; this.stopped = false;
  }

  stop() { this.stopped = true; }

  /** Animate one sign; resolves when finished (or stopped). */
  play(frames, hold = 350) {
    const { canvas, ctx } = this;
    const W = canvas.width, H = canvas.height;
    const v = viewFor(frames, W, H);
    this.stopped = false;
    return new Promise((resolve) => {
      const start = performance.now();
      const step = () => {
        if (this.stopped) { resolve(false); return; }
        const i = Math.floor(((performance.now() - start) / 1000) * this.fps * this.speed);
        drawFrame(ctx, frames[Math.min(i, frames.length - 1)], v, W, H);
        if (i >= frames.length - 1) { setTimeout(() => resolve(true), hold / this.speed); return; }
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }

  idle() { this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height); }
}

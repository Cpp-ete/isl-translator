// Pilot features: vocabulary view, scenario phrase buttons, consented recording sessions, first-run
// introduction with a camera-setup check, access-code login and display options (large text, contrast).
import { api, setLoginHandler } from './api.js';
import { assess, brightness } from './camcheck.js';
import { SignPlayer } from './player.js';

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const store = { get: (k, d = null) => { try { return localStorage.getItem(k) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* blocked */ } } };

// ---- display options -------------------------------------------------------------------------------
export function initDisplay() {
  const html = document.documentElement;
  for (const [btn, cls, key] of [['btnLarge', 'large', 'isl.large'], ['btnContrast', 'contrast', 'isl.contrast']]) {
    const apply = (on) => { html.classList.toggle(cls, on); $(btn).setAttribute('aria-pressed', String(on)); store.set(key, on ? '1' : '0'); };
    apply(store.get(key) === '1');
    $(btn).addEventListener('click', () => apply(!html.classList.contains(cls)));
  }
}

// ---- access code ----------------------------------------------------------------------------------------
export function initLogin() {
  let waiting = null;
  setLoginHandler(() => {
    if (waiting) return waiting;
    waiting = new Promise((resolve) => {
      $('login').classList.remove('hidden');
      $('loginCode').focus();
      $('loginForm').onsubmit = async (e) => {
        e.preventDefault();
        $('loginErr').textContent = '';
        const r = await fetch('/api/login', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ code: $('loginCode').value }) });
        if (r.ok) { $('login').classList.add('hidden'); $('loginCode').value = ''; waiting = null; resolve(); return; }
        let msg = 'Wrong access code.';
        try { msg = (await r.json()).detail || msg; } catch { /* ignore */ }
        $('loginErr').textContent = msg;
      };
    });
    return waiting;
  });
}

// ---- vocabulary view ---------------------------------------------------------------------------------------
const GROUPS = [
  ['Greetings & phrases', (v) => v.kind === 'phrase' || (v.kind === 'word' && (v.pos === 'other' || !v.pos))],
  ['Pronouns', (v) => v.pos === 'pron'],
  ['Days & time', (v) => v.pos === 'time'],
  ['Question words', (v) => v.pos === 'wh'],
  ['People, places & things', (v) => v.pos === 'noun'],
  ['Actions', (v) => v.pos === 'verb'],
  ['Describing words', (v) => v.pos === 'adj'],
  ['Grammar words', (v) => ['neg', 'modal', 'conj', 'prep'].includes(v.pos)],
  ['Digits', (v) => v.kind === 'digit'],
  ['Letters (fingerspelling)', (v) => v.kind === 'letter'],
];

export function categoryOf(v) {
  return (GROUPS.find(([, f]) => f(v)) || ['Other'])[0];
}

export function renderVocabView(vocab, model) {
  const q = ($('vocabFilter').value || '').trim().toLowerCase();
  const known = new Set(model.labels || []);
  const per = model.report?.per_sign || {};
  const trained = vocab.filter((v) => known.has(v.id));
  const shown = trained.filter((v) => !q || v.label.toLowerCase().includes(q));
  const pending = vocab.filter((v) => !known.has(v.id) && v.samples >= 3);
  $('vocabSummary').textContent = model.ready
    ? `${trained.length} signs known` + (pending.length ? ` · ${pending.length} more have recordings but are not trained yet` : '')
    : 'No model trained yet - nothing can be recognised.';
  const byGroup = new Map();
  for (const v of shown) {
    const g = categoryOf(v);
    if (!byGroup.has(g)) byGroup.set(g, []);
    byGroup.get(g).push(v);
  }
  const order = GROUPS.map(([g]) => g).concat('Other');
  $('vocabGroups').innerHTML = order.filter((g) => byGroup.has(g)).map((g) => {
    const items = byGroup.get(g).sort((a, b) => a.label.localeCompare(b.label, undefined, { numeric: true }));
    return `<section class="vgroup"><h3>${esc(g)} <span class="muted small">(${items.length})</span></h3><ul class="vlist">${items.map((v) => {
      const f1 = per[v.id]?.f1;
      return `<li>${esc(v.label)}${f1 != null ? `<small title="F1 score from cross-validation">${Math.round(f1 * 100)}%</small>` : ''}</li>`;
    }).join('')}</ul></section>`;
  }).join('') + (pending.length && !q ? `<section class="vgroup"><h3>Recorded but not trained yet (retrain to add)</h3><ul class="vlist">${pending.map((v) => `<li>${esc(v.label)}</li>`).join('')}</ul></section>` : '');
}

// ---- scenarios ---------------------------------------------------------------------------------------------
export async function initScenarios(showText) {
  let list = [];
  const render = () => {
    const s = list.find((x) => x.id === $('scenarioSel').value) || list[0];
    if (!s) { $('scenarioPhrases').innerHTML = '<span class="muted small">No scenarios found in scenarios/.</span>'; return; }
    $('scenarioDesc').textContent = s.description;
    $('scenarioPhrases').innerHTML = s.phrases.map((p, i) => {
      const why = p.status === 'missing' ? `Cannot be signed: no recording for ${p.missing.join(', ')}` : p.status === 'spelled' ? `Fingerspells: ${p.spelled.join(', ')}` : `Signs: ${p.gloss}`;
      return `<button class="btn" data-i="${i}" ${p.status === 'missing' ? 'disabled' : ''} title="${esc(why)}" aria-label="${esc(p.text)}. ${esc(why)}">${esc(p.text)}${p.status === 'ok' ? '' : ` <small>${p.status === 'spelled' ? '(spelled)' : '(cannot sign)'}</small>`}</button>`;
    }).join('');
  };
  const load = async () => {
    try { list = await api.scenarios(); } catch { list = []; }
    $('scenarioSel').innerHTML = list.map((s) => `<option value="${esc(s.id)}">${esc(s.title)}</option>`).join('');
    render();
  };
  $('scenarioSel').addEventListener('change', render);
  $('scenarioPhrases').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-i]'); if (!b) return;
    const s = list.find((x) => x.id === $('scenarioSel').value) || list[0];
    showText(s.phrases[+b.dataset.i].text);
  });
  await load();
  return load;
}

// ---- camera-setup check ---------------------------------------------------------------------------------------
export class CameraCheck {
  constructor(video) {
    this.video = video;
    this.frames = [];
    this.light = null;
    this.canvas = document.createElement('canvas');
    this.canvas.width = 32; this.canvas.height = 18;
  }

  push(frame) {
    this.frames.push({ p: frame.p, hasHand: frame.hasHand });
    if (this.frames.length > 90) this.frames.shift();
  }

  measure() {
    try {
      if (this.video.readyState < 2) return;
      const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(this.video, 0, 0, 32, 18);
      this.light = brightness(ctx.getImageData(0, 0, 32, 18).data);
    } catch { this.light = null; }
  }

  result() { this.measure(); return assess(this.frames, this.light); }

  render(el) {
    const r = this.result();
    el.innerHTML = r.map((x) => `<li class="${x.ok === true ? 'done' : x.ok === false ? 'bad' : ''}">${esc(x.msg)}</li>`).join('');
    return r;
  }
}

// ---- first-run introduction (3 screens) ---------------------------------------------------------------------------
const STEPS = [
  ['Camera: what happens to the video', `<p>This app uses your camera to follow your <b>hands, arms and face</b>. The video is analysed inside this browser and
    <b>never leaves your device</b>; only the positions of those points (numbers) go to the app's server to recognise the sign.</p>
    <p>Your browser will ask for camera permission when you press <b>Start camera</b>. You can stop the camera at any time.</p>
    <p class="muted small">Assistive aid only: it recognises only the signs it has been taught and is not a qualified interpreter.</p>`],
  ['Set up: light, distance, framing', `<p>Sit about an arm's length or two from the camera with your <b>head, shoulders and both hands</b> in the picture.
    Face a window or lamp, not away from it. A plain background helps.</p>
    <p>Start the camera and raise a hand: the checks below update live.</p>`],
  ['How to sign so it is understood', `<ol><li><b>Raise your hands</b> into the signing space to start a sign.</li>
    <li>Make the sign at a normal pace.</li><li><b>Lower your hands</b> (or hold still for a moment, or press Space) to finish it.</li>
    <li>Pause longer to finish the sentence.</li></ol>
    <p>Each recognised sign is marked <b>confident</b> or <b>uncertain ?</b>. Uncertain signs are not spoken. If a sign is not understood,
    use <b>Please repeat</b>. Open the <b>Vocabulary</b> tab to see every sign the app knows.</p>`],
];

export function initOnboarding({ cameraCheck, startCamera, isCameraOn, force = false, auto = true }) {
  let i = 0; let timer = null;
  const show = () => {
    $('obTitle').textContent = `${i + 1} of 3 · ${STEPS[i][0]}`;
    $('obBody').innerHTML = STEPS[i][1];
    document.querySelectorAll('.ob-steps span').forEach((s, k) => s.classList.toggle('on', k <= i));
    $('obBack').disabled = i === 0;
    $('obNext').textContent = i === 2 ? 'Start' : 'Next';
    clearInterval(timer);
    $('obCheck').innerHTML = '';
    if (i === 1) {
      const tick = () => { if (isCameraOn()) cameraCheck.render($('obCheck')); else $('obCheck').innerHTML = '<li>Camera is off. <button id="obCam" class="btn tiny primary">Start camera</button></li>'; };
      tick(); timer = setInterval(tick, 700);
    }
    $('obNext').focus();
  };
  const close = () => { clearInterval(timer); $('onboard').classList.add('hidden'); store.set('isl.onboarded', '1'); $('main').focus(); };
  const open = () => { i = 0; $('onboard').classList.remove('hidden'); show(); };
  $('obNext').addEventListener('click', () => { if (i < 2) { i += 1; show(); } else close(); });
  $('obBack').addEventListener('click', () => { if (i > 0) { i -= 1; show(); } });
  $('obSkip').addEventListener('click', close);
  $('obCheck').addEventListener('click', (e) => { if (e.target.id === 'obCam') startCamera(); });
  $('onboard').addEventListener('keydown', (e) => {
    if (e.key === 'Escape') close();
    if (e.key === 'Tab') {                                   // keep keyboard focus inside the dialog
      const f = [...$('onboard').querySelectorAll('button:not([disabled])')];
      if (!f.length) return;
      if (e.shiftKey && document.activeElement === f[0]) { e.preventDefault(); f.at(-1).focus(); }
      else if (!e.shiftKey && document.activeElement === f.at(-1)) { e.preventDefault(); f[0].focus(); }
    }
  });
  $('btnTour').addEventListener('click', open);
  if (force || (auto && !store.get('isl.onboarded'))) open();
  return { open, close };
}

// ---- consented recording sessions ---------------------------------------------------------------------------------
export function initSessions(ctx) {
  // ctx: { getVocab, getModel, getSelected, toast, cameraOn, resetSegmenter }
  const sess = { cur: null, pending: null, player: null, refToken: 0 };
  const signLabel = (id) => ctx.getVocab().find((v) => v.id === id)?.label || id;

  // Re-filling a list keeps what the operator had chosen (refreshes can finish after they picked something).
  const refill = (sel, html) => {
    const keep = sel.value;
    sel.innerHTML = html;
    if (keep && [...sel.options].some((o) => o.value === keep)) sel.value = keep;
  };

  async function loadSigners() {
    try {
      const r = await api.signers();
      refill($('sesSigner'), (r.signers || []).map((s) => `<option value="${esc(s.id)}">${esc(s.id)} (${s.samples} recordings)</option>`).join('') || '<option value="">create a signer ID first</option>');
    } catch { /* offline */ }
    try {
      const list = await api.sessions();
      refill($('sesResume'), '<option value="">–</option>' + list.filter((s) => !s.done).map((s) => {
        const n = s.signs.length; const done = s.signs.filter((x) => (s.accepted[x] || 0) >= s.takes).length;
        return `<option value="${esc(s.id)}">${esc(s.signer)} · ${done}/${n} signs · ${esc((s.updated_at || '').slice(0, 16).replace('T', ' '))}</option>`;
      }).join(''));
    } catch { /* offline */ }
  }

  async function loadConsent() {
    try {
      const c = await api.consent();
      $('consentVer').textContent = c.version; $('consentText').textContent = c.text;
      $('sgAge').innerHTML = c.age_bands.map((a) => `<option ${a === 'prefer not to say' ? 'selected' : ''}>${esc(a)}</option>`).join('');
      $('sgHand').innerHTML = c.hands.map((a) => `<option ${a === 'prefer not to say' ? 'selected' : ''}>${esc(a)}</option>`).join('');
      sess.version = c.version;
    } catch { /* offline */ }
  }

  $('sgAge').addEventListener('change', () => $('sgGuardianRow').classList.toggle('hidden', $('sgAge').value !== 'under 18'));
  $('btnNewSigner').addEventListener('click', async () => {
    if (!$('sgConsent').checked) { ctx.toast('Tick the consent box first - nothing is recorded without consent.', 'warn'); $('sgConsent').focus(); return; }
    try {
      const s = await api.addSigner({ consent: true, consent_version: sess.version, age_band: $('sgAge').value, dominant_hand: $('sgHand').value,
        region: $('sgRegion').value, guardian_consent: $('sgGuardian').checked });
      $('newSignerOut').innerHTML = `Signer ID <b>${esc(s.id)}</b> created ${esc(s.consented_at)}. Give this ID to the signer so they can withdraw later.`;
      $('sgConsent').checked = false; $('sgGuardian').checked = false;
      await loadSigners(); $('sesSigner').value = s.id;
    } catch (e) { ctx.toast(e.message, 'bad'); }
  });

  function chosenSigns() {
    const mode = $('sesSigns').value; const vocab = ctx.getVocab();
    if (mode === 'ticked') return vocab.filter((v) => ctx.getSelected().has(v.id)).map((v) => v.id);
    if (mode === 'needed') return vocab.filter((v) => (ctx.getModel().labels || []).includes(v.id) && v.samples < 20).map((v) => v.id);
    return ctx.getModel().labels || [];
  }

  function show() {
    const s = sess.cur;
    $('sesBox').hidden = !s;
    if (!s) return;
    const n = s.signs.length; const sign = s.signs[Math.min(s.index, n - 1)];
    const done = s.signs.filter((x) => (s.accepted[x] || 0) >= s.takes).length;
    $('sesProgress').textContent = s.done ? `Session complete: ${n} signs × ${s.takes} takes for ${s.signer}. Press Train model in Teach & Train.`
      : `${s.signer} · sign ${Math.min(s.index + 1, n)} of ${n} · ${s.accepted[sign] || 0}/${s.takes} takes accepted · ${done} signs finished`;
    $('sesSign').textContent = s.done ? 'Done ✔' : signLabel(sign);
    setPending(null);
    if (!s.done) playRef();
  }

  async function playRef() {
    const s = sess.cur; if (!s || s.done) return;
    const sign = s.signs[s.index]; const token = ++sess.refToken;
    sess.player = sess.player || new SignPlayer($('sesCanvas'));
    sess.player.stop();
    try {
      const plan = await api.textToSign(signLabel(sign));
      const ref = (plan.signs || []).find((x) => x.id === sign && x.sample_id);
      if (!ref || token !== sess.refToken) return;
      const { frames } = await api.sample(sign, ref.sample_id);
      if (token === sess.refToken) await sess.player.play(frames, 400);
    } catch { /* no reference recording */ }
  }

  function setPending(frames) {
    sess.pending = frames;
    $('btnTakeAccept').disabled = !frames; $('btnTakeReject').disabled = !frames;
    $('sesTake').textContent = frames ? `Take captured (${frames.length} frames). Accept it if the sign was made correctly.` : 'Waiting for a take… (raise hands, sign, lower hands)';
    if (frames) $('btnTakeAccept').focus();
  }

  async function take(accepted) {
    const s = sess.cur; if (!s || !sess.pending) return;
    const sign = s.signs[s.index];
    try {
      const r = await api.sessionTake(s.id, sign, accepted, accepted ? sess.pending : null);
      const moved = r.session.index !== s.index;
      sess.cur = r.session;
      ctx.toast(accepted ? `Saved take for "${signLabel(sign)}"` : 'Take rejected', accepted ? 'ok' : 'warn');
      if (moved || r.session.done) show(); else { setPending(null); show(); }
      if (r.session.done) loadSigners();
    } catch (e) { ctx.toast(e.message, 'bad'); }
  }

  $('btnSesStart').addEventListener('click', async () => {
    const signer = $('sesSigner').value; const signs = chosenSigns();
    if (!signer) { ctx.toast('Create a signer ID with consent first.', 'warn'); return; }
    if (!signs.length) { ctx.toast('No signs chosen (train a model, or tick signs in Teach & Train).', 'warn'); return; }
    if (!ctx.cameraOn()) ctx.toast('Start the camera to record takes.', 'warn');
    try { sess.cur = await api.newSession(signer, signs, Math.max(1, Math.min(50, +$('sesTakes').value || 5))); ctx.resetSegmenter(); show(); loadSigners(); }
    catch (e) { ctx.toast(e.message, 'bad'); }
  });
  $('btnSesResume').addEventListener('click', async () => {
    const id = $('sesResume').value; if (!id) return;
    try { sess.cur = await api.session(id); ctx.resetSegmenter(); show(); } catch (e) { ctx.toast(e.message, 'bad'); }
  });
  $('btnTakeAccept').addEventListener('click', () => take(true));
  $('btnTakeReject').addEventListener('click', () => take(false));
  $('btnSesRef').addEventListener('click', playRef);
  const move = async (d) => { const s = sess.cur; if (!s) return; try { sess.cur = await api.sessionMove(s.id, Math.max(0, s.index + d)); show(); } catch (e) { ctx.toast(e.message, 'bad'); } };
  $('btnSesNext').addEventListener('click', () => move(1));
  $('btnSesPrev').addEventListener('click', () => move(-1));
  $('btnSesStop').addEventListener('click', () => { sess.cur = null; sess.refToken++; sess.player?.stop(); show(); loadSigners(); ctx.toast('Session paused - resume it any time from the list.', 'ok'); });
  $('btnWithdraw').addEventListener('click', async () => {
    const id = $('wdId').value.trim();
    if (!/^S-[0-9a-f]{6}$/.test(id)) { $('wdOut').textContent = 'Enter a signer ID like S-1a2b3c.'; return; }
    if (!confirm(`Delete ALL recordings, sessions and log entries of ${id}? This cannot be undone.`)) return;
    try {
      const r = await api.withdrawSigner(id);
      $('wdOut').textContent = `Deleted ${r.samples_deleted} recordings, ${r.sessions_deleted} sessions, ${r.failures_deleted} log entries.` +
        (r.retraining === true ? ' Retraining without them now.' : '');
      if (sess.cur?.signer === id) { sess.cur = null; show(); }
      loadSigners(); ctx.onChanged?.();
    } catch (e) { $('wdOut').textContent = e.message; }
  });

  loadConsent(); loadSigners();
  return {
    active: () => !!(sess.cur && !sess.cur.done),
    onTake: (frames) => { if (sess.cur && !sess.cur.done) setPending(frames); },
    refresh: loadSigners,
  };
}

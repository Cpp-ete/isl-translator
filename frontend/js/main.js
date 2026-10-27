import { api } from './api.js';
import { Segmenter, annotateFrame } from './segmenter.js';
import { toFlags } from './nonmanual.js';
import { HoldSegmenter } from './fingerspell.js';
import { Calibrator } from './calibrate.js';
import { SignPlayer } from './player.js';
import { stateOf, STATE_TEXT } from './confidence.js';
import { Speech } from './speech.js';
import { CameraCheck, initDisplay, initLogin, initOnboarding, initScenarios, initSessions, renderVocabView } from './pilot.js';

const $ = (id) => document.getElementById(id);
const NOCAM = new URLSearchParams(location.search).has('nocam');   // test mode: no camera
const TARGET_SAMPLES = 20;

const state = {
  tab: 'translate',
  selected: new Set(),
  recQueue: [],
  queueTotal: 0,
  vocab: [],
  model: { ready: false, labels: [], report: null },
  tokens: [],
  lastSentence: '',
  settings: {
    threshold: 0.6, reject: 0.3, margin: 0.10, novel: 2.5, novelConf: 1.5,   // confidence cut-offs (calibrated values replace these)
    gapMs: 2500, stillMs: 900, raiseLine: 0.6, speak: false, speakUncertain: false, failLog: false,
    skeleton: true, spell: false, useAI: false, face: false, debug: false,
  },
  rec: null,                 // {label, target, saved, armed}
  lastSaved: null,
  queue: Promise.resolve(),
  finishTimer: null,
  tracker: null,
  previewSeq: 0,
};
const segmenter = new Segmenter();
const holdSeg = new HoldSegmenter();
const FLAG_ICON = { question: '❓ question', negation: '✖ negation', affirm: '✔ affirm' };
const isLetterId = (id) => state.vocab.find((v) => v.id === id)?.kind === 'letter';
const holdMode = () => (state.rec ? isLetterId(state.rec.label) : state.tab === 'translate' && state.settings.spell);

// ---------- small helpers ----------------------------------------------------
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const vocabById = () => Object.fromEntries(state.vocab.map((v) => [v.id, v]));
const nameOf = (id) => vocabById()[id]?.label || id;
const enqueue = (fn) => { state.queue = state.queue.then(fn).catch((e) => console.error(e)); return state.queue; };

function toast(msg, kind = '') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  $('toasts').appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

let audioCtx = null;
function beep(freq = 880, ms = 90) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const o = audioCtx.createOscillator(); const g = audioCtx.createGain();
    o.frequency.value = freq; g.gain.value = 0.06;
    o.connect(g); g.connect(audioCtx.destination); o.start(); o.stop(audioCtx.currentTime + ms / 1000);
  } catch { /* audio not available */ }
}

const speech = new Speech(window);
function speak(text) {
  if (!text) return;
  if (!speech.speak(text)) {
    toast(speech.supported() ? 'No speech voice is installed on this device - the text is shown instead.' : 'Speech output is not supported in this browser - the text is shown instead.', 'warn');
  }
}

const thresholds = () => {
  const s = state.settings;
  return { reject_prob: s.reject, reject_novelty: s.novel, confident_prob: s.threshold, confident_margin: s.margin, confident_novelty: s.novelConf };
};
const sureTokens = () => state.tokens.filter((t) => t.state !== 'uncertain');
const unsureTokens = () => state.tokens.filter((t) => t.state === 'uncertain');

function logFailure(frames, preds, kind, note = null) {
  if (!state.settings.failLog || !frames) return;
  api.logFailure(frames, preds, kind, note).catch(() => {});
}

function applyThresholds(th) {
  if (!th) return;
  const s = state.settings;
  Object.assign(s, { threshold: th.confident_prob, reject: th.reject_prob, margin: th.confident_margin, novel: th.reject_novelty, novelConf: th.confident_novelty });
  const set = (id, val, valId, txt) => { $(id).value = val; $(valId).textContent = txt; };
  set('setThreshold', Math.round(th.confident_prob * 100), 'valThreshold', `${Math.round(th.confident_prob * 100)}%`);
  set('setReject', Math.round(th.reject_prob * 100), 'valReject', `${Math.round(th.reject_prob * 100)}%`);
  set('setMargin', Math.round(th.confident_margin * 100), 'valMargin', `${Math.round(th.confident_margin * 100)}%`);
  set('setNovel', Math.min(41, Math.round(th.reject_novelty * 10)), 'valNovel', th.reject_novelty.toFixed(1));
  $('thNote').textContent = th.calibrated
    ? `Confidence cut-offs calibrated on held-out data (${th.calibrated_on || 'evaluate.py'}). Changing them here lasts until the page is reloaded.`
    : 'Confidence cut-offs: defaults, not yet calibrated (run scripts/evaluate.py --apply).';
}

function setPill(id, text, cls = '') {
  if (id === 'pillCam') setTimeout(renderChecklist, 0);
  const el = $(id); el.textContent = text; el.className = `pill ${cls}`.trim();
}

// ---------- vocabulary & model ------------------------------------------------
async function loadVocab() {
  state.vocab = await api.vocab();
  state.selected = new Set([...state.selected].filter((id) => state.vocab.some((v) => v.id === id)));
  renderSigns();
  renderPacks();
  updateModelPill();
  renderVocabView(state.vocab, state.model);
}

async function loadModel() {
  state.model = await api.model();
  applyThresholds(state.model.thresholds);
  updateModelPill();
  renderReport(state.model.report);
  renderVocabView(state.vocab, state.model);
  renderDemo().catch(() => {});
}

// Demo preset: strongest words + sentences built only from them; each can be replayed in Text -> Sign.
function replayInTextToSign(text) {
  $('t-sign').click();
  $('signText').value = text;
  showSigns();
}

async function renderDemo() {
  const d = await api.demo();
  $('demoCard').classList.toggle('hidden', !d.words.length);
  $('demoMeasure').textContent = `F1 on ${d.measure}`;
  $('demoWords').innerHTML = d.words.map((w) => `<span role="listitem"><button type="button" class="chip" data-say="${esc(w.label)}"
    aria-label="Show the sign for ${esc(w.label)}">&#9654; ${esc(w.label)}<i>F1 ${w.f1.toFixed(2)}</i></button></span>`).join('');
  $('demoSentences').innerHTML = d.sentences.map((x) => `<li><span class="gloss">${esc(x.gloss)}</span> &rarr; <b>${esc(x.text)}</b>
    <button type="button" class="btn tiny" data-say="${esc(x.text)}" aria-label="Show the signs for: ${esc(x.text)}">&#9654; Show</button></li>`).join('');
}

function renderChecklist() {
  const withSamples = state.vocab.filter((v) => v.samples >= 3).length;
  const cam = NOCAM || !!state.tracker?.running;
  const items = [
    [cam, 'Start the camera', cam ? '' : 'press <b>Start camera</b> (left). Head and shoulders in view.'],
    [withSamples >= 2, `Teach signs: ${withSamples} sign${withSamples === 1 ? '' : 's'} with 3+ recordings`, withSamples >= 2 ? '' : 'open <b>Teach &amp; Train</b>, tick some signs and press <b>Record selected</b> (15&ndash;25 recordings each is best).'],
    [state.model.ready, 'Train the model', state.model.ready ? '' : 'press <b>Train model</b> in Teach &amp; Train (about a minute).'],
    [state.history > 0, 'Sign a sentence', 'raise your hands, sign, lower them between signs.'],
  ];
  $('checklist').innerHTML = items.map(([ok, t, hint]) => `<li class="${ok ? 'done' : ''}">${t}${!ok && hint ? `<br><small>${hint}</small>` : ''}</li>`).join('');
  $('modelHint').classList.toggle('hidden', state.model.ready && state.history > 0);
}

function updateModelPill() {
  renderChecklist();
  const m = state.model;
  if (!m.ready) { setPill('pillModel', 'Model: not trained', 'warn'); return; }
  const trained = new Set(m.labels);
  const stale = state.vocab.some((v) => v.samples >= 3 && !trained.has(v.id));
  const acc = m.report?.cv_accuracy;
  const txt = `Model: ${m.labels.length} signs` + (acc != null ? ` · ${Math.round(acc * 100)}% CV` : '');
  setPill('pillModel', stale ? `${txt} · retrain` : txt, stale ? 'warn' : 'ok');
}

// ---------- translate flow ------------------------------------------------------
function renderTokens() {
  $('chips').innerHTML = state.tokens.map((t, i) => {
    const unsure = t.state === 'uncertain';
    return `<button type="button" class="chip${unsure ? ' uncertain' : ''}" data-i="${i}" title="Select to correct"
      aria-label="${esc(t.label)}, ${unsure ? 'uncertain, not spoken' : 'confident'}, ${Math.round(t.prob * 100)} percent. Select to correct.">${esc(t.label)}<i>${Math.round(t.prob * 100)}%</i>${Object.keys(t.flags || {}).map((k) => `<em class="flag">${FLAG_ICON[k] || k}</em>`).join('')}</button>`;
  }).join('');
  const unsure = unsureTokens();
  $('uncertainNote').classList.toggle('hidden', !unsure.length);
  $('uncertainNote').textContent = unsure.length ? `Unsure, not included or spoken: ${unsure.map((t) => `${t.label}?`).join(', ')} - select a chip to confirm or correct it.` : '';
}

async function refreshPreview() {
  const el = $('sentenceLive');
  const seq = ++state.previewSeq;
  const sure = sureTokens();
  if (!sure.length) {
    el.textContent = state.tokens.length ? '…' : (state.lastSentence || 'Start signing…');
    el.classList.toggle('empty', !state.lastSentence || !!state.tokens.length);
    return;
  }
  el.classList.remove('empty');
  el.textContent = sure.map((t) => t.text).join(' ');   // instant fallback
  try {
    const r = await api.translate(sure, state.settings.useAI);
    if (seq === state.previewSeq) { el.textContent = r.text; $('sentenceMethod').textContent = r.method === 'ai' ? 'grammar: AI-refined' : 'grammar: rules'; }
  } catch { /* keep fallback */ }
}

function renderNm(nm) {
  const el = $('nmReadout');
  if (!nm) { el.textContent = ''; return; }
  const marks = [nm.negation && 'head shake → negation', nm.affirm && 'nod → affirm', nm.question && 'brows up → question'].filter(Boolean);
  el.textContent = `Head: ${nm.shake} shake / ${nm.nod} nod reversals · brows: ${nm.brow >= 0 ? '+' : ''}${nm.brow.toFixed(2)}` + (marks.length ? ` · ${marks.join(', ')}` : '');
}

function openFix(i) {
  const t = state.tokens[i];
  if (!t) return;
  state.fixIdx = i;
  $('fixSel').innerHTML = state.vocab.slice().sort((a, b) => a.label.localeCompare(b.label))
    .map((v) => `<option value="${esc(v.id)}" ${v.id === t.id ? 'selected' : ''}>${esc(v.label)}</option>`).join('');
  $('fixTitle').textContent = `Recognised "${t.label}". What did you actually sign?`;
  $('fixBox').classList.remove('hidden');
}

async function applyFix(learn) {
  const i = state.fixIdx, t = state.tokens[i];
  $('fixBox').classList.add('hidden');
  if (!t) return;
  const v = state.vocab.find((x) => x.id === $('fixSel').value);
  if (!v) return;
  if (learn && v.id !== t.id && t.frames) {
    try {
      const r = await api.addSample(v.id, t.frames, currentSigner(), 'correction');
      v.samples = r.count;
      renderSigns(); updateModelPill();
      toast(`Saved as a new "${v.label}" recording – retrain to learn from it.`, 'ok');
    } catch (e) { toast(`Could not save the correction: ${e.message}`, 'bad'); }
  }
  if (v.id !== t.id) logFailure(t.frames, t.preds, 'corrected', `corrected "${t.label}" to "${v.label}"`);
  Object.assign(t, { id: v.id, label: v.label, text: v.text, kind: v.kind, prob: 1, state: 'confident' });
  renderTokens(); refreshPreview(); scheduleFinish();
}

// Debug view: what the model was given and why it decided (hands per frame, novelty, margin).
function debugLine(frames, preds, st) {
  if (!state.settings.debug || !frames) return '';
  const n = frames.length, l = frames.filter((f) => f.l).length, r = frames.filter((f) => f.r).length;
  const pose = frames.filter((f) => f.p).length;
  const top = preds[0] || {}, margin = (top.prob ?? 0) - (preds[1]?.prob ?? 0);
  return `<div class="small muted debugline">Debug: ${n} frames sent - left hand in ${l}, right hand in ${r}, body in ${pose}`
    + ` - novelty ${top.novelty ?? 'n/a'} - margin ${Math.round(margin * 100)}% - state ${st}`
    + ` - mode ${state.settings.spell ? 'fingerspell' : 'words'}</div>`;
}

function renderPreds(preds, st, frames = null) {
  const cls0 = { confident: 'ok', uncertain: 'warn', rejected: 'bad' }[st] || '';
  $('lastResult').innerHTML = `<div class="small">Result: <span class="state ${st}">${STATE_TEXT[st] || st}</span></div><div class="preds">${preds.map((p, i) => {
    const cls = i === 0 ? cls0 : '';
    return `<div class="pred"><span>${esc(p.label)}</span>
      <div class="bar"><div class="barfill ${cls}" style="width:${Math.round(p.prob * 100)}%"></div></div>
      <span>${Math.round(p.prob * 100)}%</span></div>`;
  }).join('')}</div>${debugLine(frames, preds, st)}`;
}

function scheduleFinish() {
  clearTimeout(state.finishTimer);
  if (!state.tokens.length) return;
  state.finishTimer = setTimeout(finishSentence, state.settings.gapMs);
}

function addHistoryItem(e) {
  state.history = (state.history || 0) + 1; renderChecklist();
  const li = document.createElement('li');
  li.innerHTML = `${esc(e.text)}<small>${new Date(e.ts).toLocaleTimeString()}${e.method === 'ai' ? ' · AI' : ''}</small>`;
  const hist = $('history');
  if (hist.querySelector('.muted')) hist.innerHTML = '';
  hist.prepend(li);
}

async function loadHistory() {
  try {
    const items = await api.history();
    state.history = 0;
    if (!items.length) { renderChecklist(); return; }
    $('history').innerHTML = '';
    items.slice().reverse().forEach(addHistoryItem);
  } catch { /* offline */ }
}

async function finishSentence() {
  clearTimeout(state.finishTimer);
  if (!state.tokens.length) return;
  const sure = sureTokens(); const unsure = unsureTokens();
  const spoken = state.settings.speakUncertain ? state.tokens : sure;
  let text = '', gloss = [], method = 'rules', spokenText = '';
  const tr = async (toks) => { const r = await api.translate(toks, state.settings.useAI); return r; };
  if (sure.length) {
    try { const r = await tr(sure); text = r.text; method = r.method; gloss = r.parts.flatMap((x) => x.gloss || []); } catch { text = sure.map((t) => t.text).join(' '); }
  }
  spokenText = text;
  if (spoken !== sure && unsure.length) {
    try { spokenText = (await tr(spoken)).text; } catch { spokenText = spoken.map((t) => t.text).join(' '); }
  }
  const shown = (text + (unsure.length ? ` [unsure: ${unsure.map((t) => `${t.label}?`).join(', ')}]` : '')).trim();
  state.tokens = [];
  state.lastSentence = shown;
  state.lastSpoken = spokenText;
  if (shown) api.addHistory(shown, gloss, method).then((e) => addHistoryItem(e)).catch(() => addHistoryItem({ text: shown, ts: Date.now() }));
  renderTokens();
  refreshPreview();
  if (state.settings.speak && spokenText) speak(spokenText);
}

function recognize(frames, nm = null, { letterOnly = false } = {}) {
  return enqueue(async () => {
    try {
      // Words mode never answers with a letter or digit (a moving word sign must not become "A" or "5");
      // fingerspelling mode only answers with letters and digits.
      const { predictions } = await api.predict(frames, 3, letterOnly ? 'spell' : 'words');
      if (!predictions.length) { if (letterOnly) toast('No letter signs trained yet – add the alphabet pack and record it.', 'warn'); return; }
      const top = predictions[0];
      const second = predictions[1];
      const st = stateOf(letterOnly ? predictions.map((p, i) => (i ? p : { ...p, novelty: null })) : predictions, thresholds());
      renderPreds(predictions, st, frames);
      renderNm(nm);
      if (st === 'rejected') {
        toast(`Not understood (closest: "${top.label}", ${Math.round(top.prob * 100)}%). Please repeat it, or fingerspell it if it is not in the Vocabulary list.`, 'warn');
        logFailure(frames, predictions, 'rejected');
      } else {
        const flags = toFlags(nm);
        if (flags.negation && flags.question) delete flags.question;   // a shake on a question sign is rare; keep negation
        state.tokens.push({ id: top.id, label: top.label, text: top.text, prob: top.prob, kind: top.kind, flags, frames, state: st, preds: predictions });
        if (st === 'uncertain') {
          toast(`Unsure: "${top.label}"${second ? ` or "${second.label}"` : ''}? Shown with "?" and not spoken. Select the chip to confirm or correct it.`, 'warn');
          logFailure(frames, predictions, 'uncertain');
        } else if (Object.keys(flags).length) toast(`Detected ${Object.keys(flags).map((k) => FLAG_ICON[k]).join(', ')}`, 'ok');
        renderTokens();
        refreshPreview();
        beep(st === 'confident' ? 660 : 420, 60);
      }
    } catch (e) {
      if (e.status === 409) { renderChecklist(); toast('Train the model first (Teach & Train tab).', 'warn'); }
      else toast(`Recognition failed: ${e.message}`, 'bad');
    }
    scheduleFinish();
  });
}

const currentSigner = () => ($('signerName')?.value || '').trim();

// ---------- text -> sign ---------------------------------------------------------------
let signPlan = null, player = null, playToken = 0;

async function showSigns() {
  const text = $('signText').value.trim();
  if (!text) return;
  try {
    signPlan = await api.textToSign(text);
  } catch (e) { toast(e.message, 'bad'); return; }
  $('signGloss').innerHTML = (signPlan.gloss ? esc(signPlan.gloss) : '–') +
    signPlan.unknown.map((w) => ` <span class="unk">[${esc(w)}?]</span>`).join('') +
    (signPlan.question ? ' <span class="muted">(raise eyebrows: question)</span>' : '') +
    (signPlan.negation ? ' <span class="muted">(shake head: negation)</span>' : '');
  const notes = [];
  if (signPlan.unknown.length) notes.push(`No sign or letters recorded for: ${signPlan.unknown.join(', ')}. Teach them in the Teach tab or load the alphabet pack.`);
  const missing = signPlan.signs.filter((s) => !s.sample_id).map((s) => s.label);
  if (missing.length) notes.push(`No recording yet (skipped): ${[...new Set(missing)].join(', ')}.`);
  $('signNotes').textContent = notes.join(' ');
  await playPlan();
}

async function playPlan() {
  if (!signPlan) return;
  player = player || new SignPlayer($('signCanvas'));
  player.stop();
  const token = ++playToken;
  player.speed = +$('signSpeed').value;
  for (const s of signPlan.signs) {
    if (token !== playToken) return;
    if (!s.sample_id) continue;
    $('signCaption').textContent = s.spelled ? `Fingerspelling: ${s.label}` : s.label;
    let frames;
    try { frames = (await api.sample(s.id, s.sample_id)).frames; } catch { continue; }
    if (token !== playToken) return;
    state.lastPlayed = (state.lastPlayed || 0) + 1;
    if (!(await player.play(frames, s.spelled ? 200 : 450))) return;
  }
  if (token === playToken) $('signCaption').textContent = signPlan.playable ? 'Done.' : 'Nothing to play yet – record these signs in the Teach tab.';
}

async function runDiagnostics() {
  const li = (cls, t) => `<li class="${cls}">${t}</li>`;
  const rows = [];
  rows.push(li(window.isSecureContext ? 'done' : 'bad', window.isSecureContext ? 'Secure context (camera allowed)' : 'Not a secure context – the camera needs https:// or localhost'));
  rows.push(li(navigator.mediaDevices?.getUserMedia ? 'done' : 'bad', 'Camera API available'));
  rows.push(li(typeof WebAssembly === 'object' ? 'done' : 'bad', 'WebAssembly (hand tracking) supported'));
  rows.push(li('speechSynthesis' in window ? 'done' : 'warn', 'Speech output ' + ('speechSynthesis' in window ? 'available' : 'unavailable in this browser')));
  rows.push(li(window.SpeechRecognition || window.webkitSpeechRecognition ? 'done' : 'warn', 'Dictation ' + (window.SpeechRecognition || window.webkitSpeechRecognition ? 'available' : 'unavailable (Chrome/Edge have it)')));
  try {
    const d = await api.diagnostics();
    rows.push(li('done', `Server v${esc(d.version)} (Python ${esc(d.python)})`));
    rows.push(li(d.data_dir_writable ? 'done' : 'bad', `Data folder ${d.data_dir_writable ? 'writable' : 'NOT writable'}: <small>${esc(d.data_dir)}</small>`));
    const have = Object.entries(d.models_local).filter(([, v]) => v).map(([k]) => k);
    rows.push(li(have.length >= 2 ? 'done' : 'warn', have.length >= 2 ? 'Tracking models stored locally (works offline)' : 'Tracking models not stored locally – the browser will download them from Google on first camera start (run scripts/download_models.py for offline use)'));
    rows.push(li(d.signs_with_samples >= 2 ? 'done' : 'warn', `${d.signs_with_samples} of ${d.vocab} signs have 3+ recordings (${d.samples} recordings in total)`));
    rows.push(li(d.model_ready ? (d.model_stale ? 'warn' : 'done') : 'warn', d.model_ready ? `Model trained on ${d.model_signs} signs${d.model_stale ? ' – recordings changed since, retrain' : ''}` : 'No model trained yet'));
    rows.push(li(d.llm ? 'done' : 'warn', d.llm ? 'AI grammar polish available' : 'AI grammar polish off (set ANTHROPIC_API_KEY to enable; optional)'));
  } catch (e) { rows.push(li('bad', `Server not reachable: ${esc(e.message)}`)); }
  $('diag').innerHTML = rows.join('');
}

function startMic() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { toast('Speech input is not supported in this browser – type instead.', 'warn'); return; }
  const r = new SR(); r.lang = 'en-IN'; r.interimResults = false;
  r.onresult = (e) => { $('signText').value = e.results[0][0].transcript; showSigns(); };
  r.onerror = (e) => toast(`Speech input failed: ${e.error}`, 'warn');
  r.start();
}

// ---------- teach flow ------------------------------------------------------------
function renderSigns() {
  const q = ($('signFilter')?.value || '').trim().toLowerCase();
  const rows = state.vocab.filter((v) => !q || v.label.toLowerCase().includes(q) || v.kind.includes(q)).map((v) => {
    const pct = Math.min(100, Math.round((v.samples / TARGET_SAMPLES) * 100));
    const cls = v.samples >= 15 ? 'ok' : v.samples >= 5 ? 'warn' : 'bad';
    return `<div class="sign" data-id="${esc(v.id)}">
      <div class="name"><input type="checkbox" class="qsel" ${state.selected.has(v.id) ? 'checked' : ''} title="Include in 'Record selected'" aria-label="Include ${esc(v.label)} in Record selected">${esc(v.label)}<small>${esc(v.kind)}${v.pos ? ' · ' + esc(v.pos) : ''}${v.question ? ' · question' : ''}</small></div>
      <div><div class="bar"><div class="barfill ${cls}" style="width:${pct}%"></div></div>
        <div class="muted small">${v.samples} / ${TARGET_SAMPLES}</div></div>
      <div class="acts">
        <button class="btn tiny primary" data-act="rec">Record</button>
        <button class="btn tiny" data-act="clear" ${v.samples ? '' : 'disabled'}>Clear</button>
        <button class="btn tiny ghost" data-act="del" title="Delete sign">✕</button>
      </div></div>`;
  });
  $('signList').innerHTML = rows.join('');
}

function updateQueueInfo() {
  $('queueInfo').textContent = state.recQueue.length
    ? `Queue: ${state.recQueueTotal - state.recQueue.length}/${state.recQueueTotal} done, ${state.recQueue.length} to go`
    : `${state.selected.size} ticked`;
}

function startQueue() {
  const ids = state.vocab.filter((v) => state.selected.has(v.id)).map((v) => v.id);
  if (!ids.length) { toast('Tick the signs you want to record first.', 'warn'); return; }
  if (!NOCAM && !state.tracker?.running) { toast('Start the camera first.', 'warn'); return; }
  state.recQueue = ids; state.recQueueTotal = ids.length;
  runNextInQueue();
}

function runNextInQueue() {
  const id = state.recQueue.shift();
  updateQueueInfo();
  if (!id) return;
  toast(`Recording "${nameOf(id)}" (${state.recQueueTotal - state.recQueue.length} of ${state.recQueueTotal})`, 'ok');
  startRecording(id);
}

function advanceQueue() {
  if (!state.recQueue.length) { if (state.recQueueTotal) { toast('Queue finished ✔ – now press Train model.', 'ok'); state.recQueueTotal = 0; } updateQueueInfo(); return; }
  updateQueueInfo();
  setTimeout(() => { if (state.recQueue.length && !state.rec) runNextInQueue(); }, NOCAM ? 50 : 1800);
}

function setRecUi() {
  const rec = state.rec;
  $('btnStopRec').classList.toggle('hidden', !rec);
  $('btnUndoSample').classList.toggle('hidden', !state.lastSaved || !!rec);
}

function startRecording(id) {
  if (!NOCAM && !state.tracker?.running) { toast('Start the camera first.', 'warn'); return; }
  stopRecording(true);
  segmenter.reset();
  const target = Math.max(1, Math.min(50, parseInt($('recCount').value, 10) || 10));
  state.rec = { label: id, target, saved: 0, armed: false, timers: [] };
  setRecUi();
  const msg = $('camMsg');
  const steps = NOCAM ? [] : [3, 2, 1];
  steps.forEach((n, i) => {
    state.rec.timers.push(setTimeout(() => { msg.textContent = n; msg.className = 'cam-msg'; }, i * 1000));
  });
  state.rec.timers.push(setTimeout(() => {
    if (!state.rec) return;
    state.rec.armed = true;
    msg.className = 'cam-msg hidden';
    segmenter.reset();
    updateChip(true);
  }, steps.length * 1000));
  updateChip(true);
}

function stopRecording(silent = false) {
  if (!state.rec) return;
  state.rec.timers.forEach(clearTimeout);
  const { saved, label } = state.rec;
  state.rec = null;
  $('camMsg').className = 'cam-msg hidden';
  setRecUi();
  updateChip(true);
  if (!silent && saved) toast(`Saved ${saved} sample${saved > 1 ? 's' : ''} for "${nameOf(label)}"`, 'ok');
}

function saveSample(frames) {
  const rec = state.rec;
  return enqueue(async () => {
    if (!rec || state.rec !== rec) return;
    try {
      const r = await api.addSample(rec.label, frames, currentSigner());
      rec.saved += 1;
      state.lastSaved = { label: rec.label, id: r.id };
      const v = state.vocab.find((x) => x.id === rec.label);
      if (v) v.samples = r.count;
      renderSigns(); updateModelPill(); beep();
      if (rec.saved >= rec.target) { stopRecording(); advanceQueue(); }
      else updateChip(true);
    } catch (e) {
      toast(`Sample rejected: ${e.message}`, 'bad');
    }
  });
}

async function undoSample() {
  if (!state.lastSaved) return;
  const { label, id } = state.lastSaved;
  state.lastSaved = null;
  try {
    const r = await api.deleteSample(label, id);
    const v = state.vocab.find((x) => x.id === label);
    if (v) v.samples = r.count;
    renderSigns(); setRecUi(); toast('Last sample removed');
  } catch (e) { toast(e.message, 'bad'); }
}

// ---------- training ----------------------------------------------------------------
function renderReport(rep) {
  const el = $('report');
  if (!rep) { el.innerHTML = ''; return; }
  const by = vocabById();
  const nm = (id) => esc(by[id]?.label || id);
  let html = '<div class="report">';
  if (rep.cv_accuracy != null) {
    html += `<div class="big">${Math.round(rep.cv_accuracy * 100)}%</div>
      <div class="muted small">${rep.cv_folds}-fold cross-validated accuracy on your own recordings
      (classifier: ${esc(rep.model)}, ${rep.n_real_samples} recordings, ${rep.n_training_vectors} training vectors incl. augmentation, ${rep.seconds}s)</div>`;
  } else {
    html += `<div class="muted">Trained on ${rep.n_real_samples} recordings, but too few per sign for cross-validation. Record more for an accuracy estimate.</div>`;
  }
  if (rep.signer_cv) {
    const sc = rep.signer_cv;
    html += `<div class="f1row"><b>Unseen-signer accuracy ${Math.round(sc.accuracy * 100)}%</b><span class="muted small"> · trained on everyone else and tested on each of ${sc.signers.length} signers (${Object.entries(sc.per_signer).map(([k, v]) => `${esc(k)} ${Math.round(v.accuracy * 100)}%`).join(', ')}) — the number to trust for new users</span></div>`;
  } else if ((rep.signers || []).length < 2) {
    html += '<div class="muted small">Tip: record with 2 or more different people (set "Signer name") to measure accuracy on signers the model has not seen.</div>';
  }
  if (rep.macro_f1 != null) {
    html += `<div class="f1row"><b>Macro F1 ${rep.macro_f1.toFixed(3)}</b><span class="muted small"> &middot; weighted F1 ${rep.weighted_f1.toFixed(3)} (from the cross-validated predictions)</span></div>`;
    const rows = Object.entries(rep.per_sign || {}).sort((a, b) => a[1].f1 - b[1].f1);
    html += '<h4>Precision / recall / F1 per sign (weakest first)</h4><table class="f1tab"><tr><th>Sign</th><th>Precision</th><th>Recall</th><th>F1</th><th>n</th></tr>' +
      rows.map(([id, m]) => `<tr class="${m.f1 >= 0.9 ? 'ok' : m.f1 >= 0.7 ? 'warn' : 'bad'}"><td>${nm(id)}</td><td>${m.precision.toFixed(2)}</td><td>${m.recall.toFixed(2)}</td><td><b>${m.f1.toFixed(2)}</b></td><td>${m.support}</td></tr>`).join('') + '</table>';
  }
  const per = Object.entries(rep.per_sign_accuracy || {}).sort((a, b) => (a[1] ?? 1) - (b[1] ?? 1));
  if (per.length) {
    html += '<h4>Per-sign accuracy (weakest first)</h4>';
    html += per.map(([id, a]) => {
      const pct = Math.round((a ?? 0) * 100);
      const cls = pct >= 90 ? 'ok' : pct >= 70 ? 'warn' : 'bad';
      return `<div class="acc"><span>${nm(id)}</span><div class="bar"><div class="barfill ${cls}" style="width:${pct}%"></div></div><span>${pct}%</span></div>`;
    }).join('');
  }
  if (rep.confusions?.length) {
    html += '<h4>Most confused pairs</h4><div class="muted small">' +
      rep.confusions.map((c) => `${nm(c.true)} → ${nm(c.predicted)} (${c.count}×)`).join('<br>') + '</div>';
  }
  const ex = Object.entries(rep.excluded_signs || {});
  if (ex.length) {
    html += `<h4>Not trained (need at least 3 recordings)</h4><div class="muted small">${ex.map(([id, n]) => `${nm(id)} (${n})`).join(', ')}</div>`;
  }
  el.innerHTML = html + '</div>';
}

async function trainModel() {
  const btn = $('btnTrain');
  btn.disabled = true;
  $('trainBarWrap').classList.remove('hidden');
  try {
    await api.train(parseInt($('setAugment').value, 10), $('setMirror').checked);
  } catch (e) {
    toast(e.message, 'bad'); btn.disabled = false; return;
  }
  for (;;) {
    await new Promise((r) => setTimeout(r, 600));
    const st = await api.trainStatus();
    $('trainBar').style.width = `${Math.round(st.progress * 100)}%`;
    $('trainStage').textContent = st.running ? st.stage : '';
    if (!st.running) {
      btn.disabled = false;
      $('trainBarWrap').classList.add('hidden');
      if (st.error) { toast(st.error, 'bad'); $('trainStage').textContent = st.error; }
      else { await loadModel(); toast('Model trained ✔', 'ok'); }
      return;
    }
  }
}

// ---------- frame pipeline -------------------------------------------------------------
let lastChip = '';
function updateChip(force = false) {
  let text; let cls = '';
  if (!NOCAM && !state.tracker?.running) { text = 'Camera off'; }
  else if (state.rec && !state.rec.armed) { text = 'Get ready…'; cls = 'rec'; }
  else if (holdMode()) { text = state.rec ? `Hold the letter still… (${state.rec.saved}/${state.rec.target})` : 'Fingerspelling: hold each letter still'; cls = state.rec ? 'rec' : 'capturing'; }
  else if (segmenter.status === 'capturing') { text = state.rec ? `Recording ${state.rec.saved + 1}/${state.rec.target} – lower your hands or hold still to finish` : 'Capturing sign – lower your hands or hold still to finish'; cls = state.rec ? 'rec' : 'capturing'; }
  else if (segmenter.waitingForLower) { text = state.rec ? `Saved ${state.rec.saved}/${state.rec.target} – lower your hands, then sign again` : 'Lower your hands, then sign again'; cls = state.rec ? 'rec' : ''; }
  else if (state.rec) { text = `Recording ${state.rec.saved}/${state.rec.target} – raise hands and sign`; cls = 'rec'; }
  else { text = 'Ready – raise your hands to sign'; }
  const key = text + cls;
  if (key === lastChip && !force) return;
  lastChip = key;
  const el = $('segChip'); el.textContent = text; el.className = `seg-chip ${cls}`;
}

let lastHands = '';
// ---------- personal calibration (head shake / nod / eyebrows) -------------------------
function applyCalib(r) {
  const nm = { ...(segmenter.opts.nm || {}) };
  if (r.shakeSwing != null) nm.shakeSwing = r.shakeSwing;
  if (r.nodSwing != null) nm.nodSwing = r.nodSwing;
  if (r.browDelta != null) { nm.browDelta = r.browDelta; segmenter._brow = r.browBase; }
  segmenter.opts.nm = nm;
}

function saveCalib(r) { try { localStorage.setItem('isl.calib', JSON.stringify(r)); } catch { /* storage blocked */ } }
function loadCalib() {
  try { const r = JSON.parse(localStorage.getItem('isl.calib') || 'null'); if (r?.ok) { applyCalib(r); $('calibNote').textContent = 'Using your saved calibration.'; } } catch { /* ignore */ }
}

function startCalibration() {
  const hasFace = state.settings.face && (NOCAM || !!state.tracker?.face);
  if (!NOCAM && !state.tracker?.running) { toast('Start the camera first.', 'warn'); return; }
  stopRecording(true);
  state.calib = new Calibrator(hasFace);
  $('calibBox').classList.remove('hidden');
  $('calibPrompt').textContent = 'Get ready…';
  $('calibBar').style.width = '0%';
}

function stepCalib(frame) {
  const r = state.calib.push(frame);
  if (!r.done) {
    $('calibPrompt').textContent = `${r.index + 1}/${r.total} · ${r.phase === 'ready' ? 'Get ready: ' : ''}${r.step.prompt}`;
    $('calibBar').style.width = `${Math.round(r.progress * 100)}%`;
    return;
  }
  const res = r.result;
  state.calib = null;
  state.calibResult = res;
  if (res.ok) { applyCalib(res); saveCalib(res); }
  const fmt = (v, d = 3) => (v == null ? '–' : v.toFixed(d));
  $('calibPrompt').innerHTML = (res.ok ? '<b>Calibrated.</b> ' : '<b>Nothing calibrated.</b> ') +
    `Shake ≥ ${fmt(res.shakeSwing)} · nod ≥ ${fmt(res.nodSwing)} · brow +${fmt(res.browDelta, 2)}` +
    (res.warnings.length ? `<br><span class="muted small">${res.warnings.map(esc).join('<br>')}</span>` : '');
  $('calibBar').style.width = '100%';
  $('calibNote').textContent = res.ok ? 'Using your calibration (saved in this browser).' : '';
}

function handleFrame(frame) {
  camCheck?.push(frame);
  if (state.calib) { stepCalib(frame); return; }
  const h = frame.hasHand ? (frame.raised ? 'raised' : 'resting') : 'none';
  if (h !== lastHands) {
    lastHands = h;
    setPill('pillHands', `Hands: ${h === 'none' ? 'none' : h}`, h === 'raised' ? 'ok' : '');
  }
  if (holdMode()) {
    const hv = holdSeg.push(frame);
    if (hv) {
      clearTimeout(state.finishTimer);
      beep(520, 40);
      if (state.rec) { if (state.rec.armed) saveSample(hv.frames); }
      else recognize(hv.frames, null, { letterOnly: true });
    } else if (!frame.hasHand && !state.rec) scheduleFinish();
    updateChip();
    return;
  }
  const ev = segmenter.push(frame);
  if (ev) {
    if (ev.type === 'start') clearTimeout(state.finishTimer);
    else if (state.tab === 'session' && sessions?.active()) {
      if (ev.type === 'end') sessions.onTake(ev.frames);
      else toast('Too short - try again', 'warn');
    } else if (state.rec) {
      if (state.rec.armed) {
        if (ev.type === 'end') saveSample(ev.frames);
        else toast('Too short – try again', 'warn');
      }
    } else if (state.tab === 'translate') {
      if (ev.type === 'end') recognize(ev.frames, ev.nm);
      else scheduleFinish();
    }
  }
  updateChip();
}

function endSignNow() {
  if (!state.tracker?.running || holdMode()) return;
  const ev = segmenter.forceEnd();
  if (!ev) return;
  if (ev.type === 'end') {
    if (state.tab === 'session' && sessions?.active()) sessions.onTake(ev.frames);
    else if (state.rec) { if (state.rec.armed) saveSample(ev.frames); }
    else if (state.tab === 'translate') recognize(ev.frames, ev.nm);
  } else toast('Too short – try again', 'warn');
  updateChip();
}

// ---------- camera -------------------------------------------------------------------------
async function startCamera() {
  const btn = $('btnCamera');
  $('camError').classList.add('hidden');
  btn.disabled = true;
  try {
    if (!state.tracker) {
    $('camStatus').textContent = 'Loading models…';
    const { Tracker } = await import('/js/tracker.js');
    state.tracker = new Tracker($('video'), $('overlay'), {
      onFrame: handleFrame,
      onStatus: (msg, kind, fps) => {
        if (fps != null) setPill('pillFps', `${fps} fps`, 'dim');
        else { $('camStatus').textContent = msg; if (kind === 'warn') toast(msg, 'warn'); }
      },
      getRaiseLine: () => state.settings.raiseLine,
      getUseFace: () => state.settings.face,
      showSkeleton: () => state.settings.skeleton,
      getDebug: () => state.settings.debug,
    });
    await state.tracker.init();
    }
    $('camStatus').textContent = 'Starting camera…';
    segmenter.reset(); holdSeg.reset();
    await state.tracker.startCamera();
    $('camStatus').textContent = '';
    setPill('pillCam', 'Camera: on', 'ok');
    btn.textContent = 'Stop camera';
  } catch (e) {
    if (state.tracker && !state.tracker.hand) state.tracker = null;    // models never loaded: rebuild next time
    let msg = e.message || String(e);
    if (e.name === 'NotReadableError' || e.name === 'AbortError') msg = 'The camera is busy (another app or tab is using it, or it has not been released yet). Close the other app or tab, wait a second and press Start camera again.';
    else if (e.name === 'NotAllowedError') msg = 'Camera permission was denied. Allow camera access in the browser address bar and try again.';
    else if (e.name === 'NotFoundError') msg = 'No camera was found on this device.';
    $('camError').textContent = msg;
    $('camError').classList.remove('hidden');
    $('camStatus').textContent = '';
    setPill('pillCam', 'Camera: error', 'bad');
  } finally {
    btn.disabled = false;
    updateChip(true);
  }
}

function stopCamera() {
  stopRecording(true);
  state.tracker?.stop();          // models stay loaded, so Start camera is instant next time
  segmenter.reset(); holdSeg.reset();
  $('overlay').getContext('2d').clearRect(0, 0, 9999, 9999);
  $('btnCamera').textContent = 'Start camera';
  setPill('pillCam', 'Camera: off');
  setPill('pillHands', 'Hands: –');
  setPill('pillFps', '', 'dim');
  updateChip(true);
}

// ---------- wiring -----------------------------------------------------------------------------
function bindUi() {
  const tabs = [...document.querySelectorAll('.tab')];
  const selectTab = (b) => {
    state.tab = b.dataset.tab;
    tabs.forEach((x) => {
      const on = x === b;
      x.classList.toggle('active', on); x.setAttribute('aria-selected', String(on)); x.tabIndex = on ? 0 : -1;
      $(`tab-${x.dataset.tab}`).classList.toggle('hidden', !on);
    });
    if (state.tab === 'vocab') renderVocabView(state.vocab, state.model);
    if (state.tab === 'session') sessions?.refresh();
    if (state.tab !== 'sign') { playToken++; player?.stop(); }
    if (state.tab !== 'teach') { state.recQueue = []; state.queueTotal = 0; }
    if (state.tab === 'translate') stopRecording(true);
    segmenter.reset();
  };
  tabs.forEach((b, i) => {
    b.addEventListener('click', () => selectTab(b));
    b.addEventListener('keydown', (e) => {                // arrow keys move between tabs (ARIA tabs pattern)
      const d = { ArrowRight: 1, ArrowLeft: -1, Home: -i, End: tabs.length - 1 - i }[e.key];
      if (d === undefined) return;
      e.preventDefault();
      const nb = tabs[(i + d + tabs.length) % tabs.length]; nb.focus(); selectTab(nb);
    });
  });

  $('btnEndSign').addEventListener('click', endSignNow);
  document.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' || e.repeat || !state.tracker?.running) return;
    const t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.tagName === 'BUTTON' || t.isContentEditable)) return;
    e.preventDefault();
    endSignNow();
  });
  $('btnCamera').addEventListener('click', () => (state.tracker?.running ? stopCamera() : startCamera()));
  $('btnSpeak').addEventListener('click', () => speak(sureTokens().length ? $('sentenceLive').textContent : state.lastSpoken));
  $('btnSpeakLast').addEventListener('click', () => speak(state.lastSpoken || ''));
  $('btnRepeat').addEventListener('click', () => {
    const msg = 'Sorry, I did not understand. Please repeat that.';
    $('replyBox').textContent = msg; $('replyBox').classList.remove('hidden');
    clearTimeout(state.replyTimer); state.replyTimer = setTimeout(() => $('replyBox').classList.add('hidden'), 8000);
    if (speech.available()) speech.speak(msg);
  });
  $('btnCamCheck').addEventListener('click', () => {
    const el = $('camCheck');
    if (!el.classList.contains('hidden')) { el.classList.add('hidden'); clearInterval(state.camCheckTimer); return; }
    if (!NOCAM && !state.tracker?.running) { toast('Start the camera first.', 'warn'); return; }
    el.classList.remove('hidden');
    const tick = () => camCheck.render(el);
    tick(); state.camCheckTimer = setInterval(tick, 700);
  });
  $('setSpeakUncertain').addEventListener('change', (e) => { state.settings.speakUncertain = e.target.checked; });
  try { state.settings.failLog = localStorage.getItem('isl.failLog') === '1'; } catch { /* ignore */ }
  $('setFailLog').checked = state.settings.failLog;
  $('setFailLog').addEventListener('change', (e) => {
    state.settings.failLog = e.target.checked;
    try { localStorage.setItem('isl.failLog', e.target.checked ? '1' : '0'); } catch { /* ignore */ }
    toast(e.target.checked ? 'Failed recognitions will be logged on this computer (landmarks only, no video).' : 'Failure log turned off.', 'ok');
  });
  $('btnFailView').addEventListener('click', async () => {
    try {
      const items = await api.failures();
      $('failList').innerHTML = items.length ? items.map((e) => `<li>${esc(e.ts.replace('T', ' ').slice(0, 19))} · ${esc(e.state)} · ${esc((e.predictions || []).map((p) => `${p.label || p.id} ${Math.round(p.prob * 100)}%`).join(', ') || 'no guess')}${e.note ? ` · ${esc(e.note)}` : ''}</li>`).join('') : '<li class="muted">The log is empty.</li>';
    } catch (err) { toast(err.message, 'bad'); }
  });
  $('btnFailClear').addEventListener('click', async () => {
    if (!confirm('Delete the whole failure log?')) return;
    try { const r = await api.clearFailures(); $('failList').innerHTML = ''; toast(`Deleted ${r.deleted} entries.`, 'ok'); } catch (err) { toast(err.message, 'bad'); }
  });
  const refreshVoices = () => {
    const voices = speech.voicesFor($('speechLang').value);
    $('speechVoice').innerHTML = '<option value="">default</option>' + voices.map((v) => `<option value="${esc(v.voiceURI)}">${esc(v.name)} (${esc(v.lang)})</option>`).join('');
    $('speechVoice').value = speech.voiceURI;
    const ok = speech.available();
    $('speechNote').textContent = !speech.supported() ? 'Speech output is not supported in this browser; translations are shown as text only.'
      : !ok ? 'No speech voices are installed on this device; translations are shown as text only.' : `${voices.length} voice(s) for this language.`;
    ['btnSpeak', 'btnSpeakLast', 'setSpeak'].forEach((id) => { $(id).disabled = !ok; });
  };
  try { speech.lang = localStorage.getItem('isl.speechLang') || 'en-IN'; speech.voiceURI = localStorage.getItem('isl.voice') || ''; } catch { /* ignore */ }
  $('speechLang').value = speech.lang;
  $('speechLang').addEventListener('change', (e) => { speech.lang = e.target.value; speech.voiceURI = ''; try { localStorage.setItem('isl.speechLang', speech.lang); } catch { /* ignore */ } refreshVoices(); });
  $('speechVoice').addEventListener('change', (e) => { speech.voiceURI = e.target.value; try { localStorage.setItem('isl.voice', speech.voiceURI); } catch { /* ignore */ } });
  $('speechRate').addEventListener('change', (e) => { speech.rate = +e.target.value; });
  speech.onVoices(refreshVoices);
  $('btnFinish').addEventListener('click', finishSentence);
  $('btnUndo').addEventListener('click', () => { state.tokens.pop(); renderTokens(); refreshPreview(); scheduleFinish(); });
  $('btnClear').addEventListener('click', () => { clearTimeout(state.finishTimer); state.tokens = []; state.lastSentence = ''; renderTokens(); refreshPreview(); });
  $('btnStopRec').addEventListener('click', () => { state.recQueue = []; state.queueTotal = 0; stopRecording(); updateQueueInfo(); });
  $('btnQueue').addEventListener('click', startQueue);
  $('btnSelNone').addEventListener('click', () => { state.selected.clear(); renderSigns(); updateQueueInfo(); });
  $('btnSelNew').addEventListener('click', () => { state.selected = new Set(state.vocab.filter((v) => !v.samples).map((v) => v.id)); renderSigns(); updateQueueInfo(); });
  $('signList').addEventListener('change', (e) => {
    const c = e.target.closest('.qsel'); if (!c) return;
    const id = c.closest('.sign').dataset.id;
    if (c.checked) state.selected.add(id); else state.selected.delete(id);
    updateQueueInfo();
  });
  $('btnDiag').addEventListener('click', runDiagnostics);
  $('btnUndoSample').addEventListener('click', undoSample);
  $('btnTrain').addEventListener('click', trainModel);

  const slider = (id, valId, fmt, apply) => $(id).addEventListener('input', (e) => {
    const v = Number(e.target.value); apply(v); $(valId).textContent = fmt(v);
  });
  slider('setThreshold', 'valThreshold', (v) => `${v}%`, (v) => { state.settings.threshold = v / 100; });
  slider('setReject', 'valReject', (v) => `${v}%`, (v) => { state.settings.reject = v / 100; });
  slider('setStill', 'valStill', (v) => `${(v / 10).toFixed(1)} s`, (v) => { state.settings.stillMs = v * 100; segmenter.opts.stillMs = v * 100; });
  slider('setGap', 'valGap', (v) => `${(v / 10).toFixed(1)} s`, (v) => { state.settings.gapMs = v * 100; });
  slider('setRaise', 'valRaise', (v) => (v / 10).toFixed(1), (v) => { state.settings.raiseLine = v / 10; segmenter.opts.raiseLine = v / 10; });
  $('setSpeak').addEventListener('change', (e) => { state.settings.speak = e.target.checked; });
  $('chips').addEventListener('click', (e) => { const c = e.target.closest('.chip'); if (c) { clearTimeout(state.finishTimer); openFix(+c.dataset.i); } });
  $('fixLearn').addEventListener('click', () => applyFix(true));
  $('fixOnly').addEventListener('click', () => applyFix(false));
  $('fixRemove').addEventListener('click', () => { $('fixBox').classList.add('hidden'); state.tokens.splice(state.fixIdx, 1); renderTokens(); refreshPreview(); scheduleFinish(); });
  $('fixCancel').addEventListener('click', () => { $('fixBox').classList.add('hidden'); scheduleFinish(); });
  $('btnClearHistory').addEventListener('click', async () => {
    if (!confirm('Delete the saved conversation history?')) return;
    await api.clearHistory(); $('history').innerHTML = '<li class="muted">Finished sentences appear here.</li>';
  });
  $('btnExportHistory').addEventListener('click', async () => {
    const items = (await api.history(2000)).reverse();
    const blob = new Blob([items.map((e) => `[${new Date(e.ts).toLocaleString()}] ${e.text}`).join('\n') + '\n'], { type: 'text/plain' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'isl-conversation.txt'; a.click();
  });
  slider('setNovel', 'valNovel', (v) => (v > 40 ? 'off' : (v / 10).toFixed(1)), (v) => { state.settings.novel = v > 40 ? Infinity : v / 10; });
  slider('setMargin', 'valMargin', (v) => `${v}%`, (v) => { state.settings.margin = v / 100; });
  slider('setHead', 'valHead', (v) => `${v}%`, (v) => { segmenter.opts.nm = { ...segmenter.opts.nm, shakeSwing: 0.07 * 100 / v, nodSwing: 0.05 * 100 / v }; });
  slider('setBrow', 'valBrow', (v) => (v / 100).toFixed(2), (v) => { segmenter.opts.nm = { ...segmenter.opts.nm, browDelta: v / 100 }; });
  slider('setHold', 'valHold', (v) => `${v} ms`, (v) => { holdSeg.opts.holdMs = +v; });
  $('btnShowSigns').addEventListener('click', showSigns);
  $('btnReplay').addEventListener('click', playPlan);
  $('btnMic').addEventListener('click', startMic);
  $('signText').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); showSigns(); } });
  try { $('signerName').value = localStorage.getItem('isl.signer') || ''; } catch { /* ignore */ }
  $('signerName').addEventListener('change', () => { try { localStorage.setItem('isl.signer', currentSigner()); } catch { /* ignore */ } });
  $('btnCalib').addEventListener('click', startCalibration);
  $('btnCalibReset').addEventListener('click', () => {
    try { localStorage.removeItem('isl.calib'); } catch { /* ignore */ }
    segmenter.opts.nm = undefined; segmenter._brow = undefined; $('calibNote').textContent = 'Back to default thresholds.';
    $('calibBox').classList.add('hidden');
  });
  loadCalib();
  const setSpell = (on) => {
    state.settings.spell = on;
    $('setSpell').checked = on; $(on ? 'modeSpell' : 'modeWords').checked = true;
    segmenter.reset(); holdSeg.reset(); updateChip(true);
  };
  $('setSpell').addEventListener('change', (e) => setSpell(e.target.checked));
  document.querySelectorAll('input[name="signMode"]').forEach((r) => r.addEventListener('change', (e) => setSpell(e.target.value === 'spell')));
  $('setAI').addEventListener('change', (e) => { state.settings.useAI = e.target.checked; refreshPreview(); });
  $('setFace').addEventListener('change', async (e) => {
    state.settings.face = e.target.checked;
    if (e.target.checked) {
      if (!state.tracker) { toast('Face tracking will load when the camera starts.', 'warn'); return; }
      if (!(await state.tracker.enableFace())) { e.target.checked = false; state.settings.face = false; }
    }
  });
  $('setSkeleton').addEventListener('change', (e) => { state.settings.skeleton = e.target.checked; });
  $('setDebug').addEventListener('change', (e) => { state.settings.debug = e.target.checked; });

  $('signList').addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-act]');
    if (!btn) return;
    const id = btn.closest('.sign').dataset.id;
    const act = btn.dataset.act;
    try {
      if (act === 'rec') startRecording(id);
      else if (act === 'clear' && confirm(`Delete all recordings of "${nameOf(id)}"?`)) { await api.clearSamples(id); await loadVocab(); }
      else if (act === 'del' && confirm(`Delete the sign "${nameOf(id)}" and its recordings?`)) { await api.deleteSign(id); await loadVocab(); }
    } catch (err) { toast(err.message, 'bad'); }
  });

  $('addForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      await api.addSign($('newLabel').value, $('newKind').value, $('newText').value, { question: $('newQuestion').checked, pos: $('newPos').value || null });
      $('newLabel').value = ''; $('newText').value = ''; $('newQuestion').checked = false;
      await loadVocab();
      toast('Sign added – now record it.', 'ok');
    } catch (err) { toast(err.message, 'bad'); }
  });

  $('importFile').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      const r = await api.importDataset(await f.arrayBuffer());
      toast(`Imported ${r.samples_added} samples, ${r.signs_added} new signs`, 'ok');
      await loadVocab();
    } catch (err) { toast(err.message, 'bad'); }
    e.target.value = '';
  });

  // ---- import videos/photos from a folder on this computer ----
  let folderPoll = null;
  const folderStatus = (t, bad) => { const el = $('folderStatus'); el.textContent = t; el.style.color = bad ? 'var(--bad, #c0392b)' : ''; };
  const folderButtons = (off) => { $('btnFolderCheck').disabled = off; $('btnFolderImport').disabled = off; };
  async function pollFolder() {
    clearTimeout(folderPoll);
    try {
      const st = await api.importFolderStatus();
      if (st.running) {
        folderStatus(`Importing ${st.done}/${st.total || '?'}  ${st.current || ''}  (keep this page open)`);
        folderPoll = setTimeout(pollFolder, 1000);
        return;
      }
      folderButtons(false);
      if (st.error) { folderStatus(st.error, true); toast(st.error, 'bad'); return; }
      if (st.result) {
        const r = st.result;
        const msg = (r.dry_run ? 'Check done: ' : 'Imported: ') + (r.dry_run ? `${r.signs} signs found` : `${r.samples} samples for ${r.signs} signs (${r.new_signs} new, ${r.skipped_videos} clips skipped${r.already_imported ? `, ${r.already_imported} already imported earlier` : ''})`) + (r.dry_run ? '' : '. Now press Train.');
        folderStatus(msg); toast(msg, 'ok');
        if (!r.dry_run) await loadVocab();
      }
    } catch (err) { folderButtons(false); folderStatus(err.message, true); }
  }
  async function startFolder(dry) {
    const path = $('folderPath').value.trim();
    if (!path) { folderStatus('Paste the folder path first, for example C:\\include', true); return; }
    folderButtons(true); folderStatus('Starting...');
    try {
      await api.importFolder(path, parseInt($('folderMax').value, 10) || 12, dry, ($('folderDataset').value || '').trim().toLowerCase() || null);
      pollFolder();
    } catch (err) { folderButtons(false); folderStatus(err.message, true); toast(err.message, 'bad'); }
  }
  $('btnFolderCheck').addEventListener('click', () => startFolder(true));
  $('btnFolderImport').addEventListener('click', () => startFolder(false));
  api.importFolderStatus().then((st) => { if (st.running) { folderButtons(true); pollFolder(); } }).catch(() => {});
}

async function renderPacks() {
  try {
    const packs = await api.packs();
    $('packs').innerHTML = packs.map((p) => `<button class="btn tiny" data-pack="${esc(p.name)}" ${p.added >= p.total ? 'disabled' : ''}>
      + ${esc(p.name.replace('_', ' '))} (${p.added}/${p.total})</button>`).join('');
  } catch { /* offline: ignore */ }
}

let camCheck = null;
let sessions = null;

async function init() {
  initDisplay();
  initLogin();
  camCheck = new CameraCheck($('video'));
  bindUi();
  sessions = initSessions({
    getVocab: () => state.vocab, getModel: () => state.model, getSelected: () => state.selected, toast,
    cameraOn: () => NOCAM || !!state.tracker?.running, resetSegmenter: () => segmenter.reset(),
    onChanged: () => { loadVocab().catch(() => {}); },
  });
  $('vocabFilter').addEventListener('input', () => renderVocabView(state.vocab, state.model));
  initScenarios((text) => { $('signText').value = text; showSigns(); });
  for (const id of ['demoWords', 'demoSentences']) $(id).addEventListener('click', (e) => { const b = e.target.closest('[data-say]'); if (b) replayInTextToSign(b.dataset.say); });
  const params = new URLSearchParams(location.search);
  // first-run introduction; automated tests (?nocam) only see it when they ask for it (?intro)
  initOnboarding({ cameraCheck: camCheck, startCamera, isCameraOn: () => !!state.tracker?.running, force: params.has('intro'), auto: !NOCAM });
  if ('serviceWorker' in navigator && !params.has('nosw')) {
    navigator.serviceWorker.register('/sw.js').catch(() => { /* offline use simply unavailable */ });
  }
  $('packs').addEventListener('click', async (e) => {
    const b = e.target.closest('button[data-pack]'); if (!b) return;
    try { const r = await api.addPack(b.dataset.pack); toast(`Added ${r.added} signs – now record them.`, 'ok'); await loadVocab(); await renderPacks(); }
    catch (err) { toast(err.message, 'bad'); }
  });
  $('signFilter').addEventListener('input', renderSigns);
  api.health().then((h) => { if (!h.llm) { $('setAI').disabled = true; $('aiNote').textContent = ' (needs ANTHROPIC_API_KEY on the server)'; } }).catch(() => {});
  renderPacks();
  loadHistory();
  if (NOCAM) { setPill('pillCam', 'Camera: test mode', 'warn'); $('btnCamera').classList.add('hidden'); }
  updateChip(true);
  updateQueueInfo();
  try {
    await loadVocab();
    await loadModel();
  } catch (e) {
    toast(`Cannot reach the server: ${e.message}`, 'bad');
  }
}

// Test hook (used by the automated tests): push landmark frames through the same pipeline
// as the live camera, with simulated timestamps.
let simT = 1000;
window.islApp = {
  state, segmenter,
  async feed(frames, { fps = 30, tail = 22 } = {}) {
    const dt = 1000 / fps;
    const lastPose = [...frames].reverse().find((f) => f.p)?.p || null;
    const seq = frames.concat(Array.from({ length: tail }, () => ({ l: null, r: null, p: lastPose })));
    for (const f of seq) {
      simT += dt;
      handleFrame(annotateFrame({ l: f.l || null, r: f.r || null, p: f.p || null, b: f.b, t: simT }, state.settings.raiseLine));
    }
    await state.queue;
  },
  holdSeg, startQueue, runDiagnostics, showSigns, startCalibration, startRecording, stopRecording, finishSentence, loadVocab, loadModel,
  speech, get sessions() { return sessions; }, get camCheck() { return camCheck; },
};

init();

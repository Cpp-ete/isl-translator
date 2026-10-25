// Thin fetch wrapper around the backend API.
let onLogin = null;                    // called when the server asks for an access code (HTTP 401 + login)
export const setLoginHandler = (fn) => { onLogin = fn; };

async function req(method, url, body, raw = false) {
  const opt = { method, headers: {} };
  if (body !== undefined) {
    if (raw) {
      opt.body = body;
    } else {
      opt.headers['Content-Type'] = 'application/json';
      opt.body = JSON.stringify(body);
    }
  }
  const res = await fetch(url, opt);
  if (!res.ok) {
    let msg = res.statusText;
    let j = null;
    try { j = await res.json(); msg = j.detail || msg; } catch { /* ignore */ }
    if (res.status === 401 && j?.login && onLogin) {
      await onLogin();                 // resolves once a correct code was entered (cookie set)
      return req(method, url, body, raw);
    }
    const err = new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    err.status = res.status;
    throw err;
  }
  return res.json();
}

const round = (a) => (a ? a.map((x) => Math.round(x * 1e4) / 1e4) : null);
const wire = (frames) => frames.map((f) => ({ l: round(f.l), r: round(f.r), p: round(f.p) }));

export const api = {
  vocab: () => req('GET', '/api/vocab'),
  addSign: (label, kind, text, extra = {}) => req('POST', '/api/vocab', { label, kind, text: text || null, ...extra }),
  diagnostics: () => req('GET', '/api/diagnostics'),
  history: (limit = 200) => req('GET', `/api/history?limit=${limit}`),
  addHistory: (text, gloss = [], method = 'rules') => req('POST', '/api/history', { text, gloss, method }),
  clearHistory: () => req('DELETE', '/api/history'),
  textToSign: (text) => req('POST', '/api/text-to-sign', { text }),
  demo: () => req('GET', '/api/demo'),
  sample: (label, id) => req('GET', `/api/samples/${label}/${id}`),
  signers: () => req('GET', '/api/signers'),
  packs: () => req('GET', '/api/packs'),
  addPack: (name) => req('POST', `/api/packs/${name}`),
  health: () => req('GET', '/api/health'),
  patchSign: (id, patch) => req('PATCH', `/api/vocab/${id}`, patch),
  deleteSign: (id) => req('DELETE', `/api/vocab/${id}`),
  addSample: (label, frames, signer = null, source = 'recording:own') => req('POST', '/api/samples', { label, frames: wire(frames), signer: signer || null, source }),
  deleteSample: (label, id) => req('DELETE', `/api/samples/${label}/${id}`),
  clearSamples: (label) => req('DELETE', `/api/samples/${label}`),
  train: (augment, mirror) => req('POST', '/api/train', { augment, mirror }),
  trainStatus: () => req('GET', '/api/train/status'),
  model: () => req('GET', '/api/model'),
  predict: (frames, topK = 3, mode = 'all') => req('POST', '/api/predict', { frames: wire(frames), top_k: topK, mode }),
  translate: (tokens, useLlm = false) => req('POST', '/api/translate', { tokens: tokens.map((t) => ({ id: t.id, flags: t.flags || {} })), use_llm: useLlm }),
  importDataset: (file) => req('POST', '/api/import', file, true),
  importFolder: (path, maxPerSign, dryRun, dataset = null) => req('POST', '/api/import-folder', { path, max_per_sign: maxPerSign, dry_run: dryRun, dataset: dataset || null }),
  importFolderStatus: () => req('GET', '/api/import-folder/status'),
  login: (code) => req('POST', '/api/login', { code }),
  scenarios: () => req('GET', '/api/scenarios'),
  logFailure: (frames, predictions, state, note = null) => req('POST', '/api/failures', {
    frames: wire(frames), state, note,
    predictions: (predictions || []).slice(0, 3).map((p) => ({ id: p.id, label: p.label, prob: p.prob, novelty: p.novelty ?? null })),
  }),
  failures: () => req('GET', '/api/failures?limit=50'),
  clearFailures: () => req('DELETE', '/api/failures'),
  consent: () => req('GET', '/api/consent'),
  addSigner: (body) => req('POST', '/api/signers', body),
  withdrawSigner: (id) => req('DELETE', `/api/signers/${encodeURIComponent(id)}`),
  sessions: () => req('GET', '/api/sessions'),
  session: (id) => req('GET', `/api/sessions/${encodeURIComponent(id)}`),
  newSession: (signer, signs, takes) => req('POST', '/api/sessions', { signer, signs, takes }),
  sessionTake: (id, sign, accepted, frames = null) => req('POST', `/api/sessions/${id}/takes`, { sign, accepted, frames: frames ? wire(frames) : null }),
  sessionMove: (id, index) => req('POST', `/api/sessions/${id}/move`, { index }),
};

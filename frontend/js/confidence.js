// Confidence state of a recognised sign: 'confident', 'uncertain' or 'rejected' (not understood).
// Same rule as backend/model.py confidence_state; the thresholds come from the server (/api/model),
// calibrated on held-out data by scripts/evaluate.py, and can be adjusted in Settings.

export const DEFAULT_THRESHOLDS = {
  reject_prob: 0.30, reject_novelty: 2.5, confident_prob: 0.60, confident_margin: 0.10, confident_novelty: 1.5,
};

export function stateOf(preds, th = DEFAULT_THRESHOLDS) {
  if (!preds || !preds.length) return 'rejected';
  const top = preds[0];
  const p = top.prob;
  const nov = top.novelty ?? null;
  // + EPS: 0.6 - 0.5 is 0.0999... in floating point; a margin exactly at the cut-off counts as reaching it
  const margin = p - (preds.length > 1 ? preds[1].prob : 0) + 1e-9;
  if (p < th.reject_prob || (nov !== null && nov > th.reject_novelty)) return 'rejected';
  if (p >= th.confident_prob && margin >= th.confident_margin && (nov === null || nov <= th.confident_novelty)) return 'confident';
  return 'uncertain';
}

export const STATE_TEXT = { confident: 'confident', uncertain: 'uncertain', rejected: 'not understood' };

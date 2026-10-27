#!/usr/bin/env bash
# Live-recognition audit: every model, before/after the training-view fix, on the same grouped folds
# (scripts/evaluate.py --live: tested on what the live app sends, mode-aware). One run at a time (low memory).
#   bash scripts/parity/compare_all.sh            # writes reports/audit/eval_<model>_<config>.json
set -u
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=python
mkdir -p reports/audit
run() {  # model config view spell featureset
  local m=$1 c=$2
  echo "=== $m $c (view=$3 spell_without_pose=$4 features=$5) $(date +%T)"
  PYTHONWARNINGS=ignore ISL_TRAIN_VIEW=$3 ISL_SPELL_WITHOUT_POSE=$4 ISL_FEATURE_SET=$5 \
    "$PY" scripts/evaluate.py --live --model "$m" --out-json "reports/audit/eval_${m}_${c}.json" \
    --report "reports/audit/EVAL_${m}_${c}.md" 2>&1 | grep -E "^top-1|Traceback|Error" || true
}
for m in svm logreg mlp cnn; do
  run "$m" before full 0 v1
  run "$m" after both 1 v1
done
run cnn after_v2 both 1 v2
echo "=== done $(date +%T)"

#!/usr/bin/env bash
# Full verification for the project report (release 2.2). One job at a time; every output in docs/project_report/.
#   bash docs/project_report/verify_all.sh
set -u
cd "$(dirname "$0")/../.."
D=docs/project_report; L=$D/logs; S=$D/screenshots
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=python
mkdir -p "$L" "$S"
export PYTHONWARNINGS=ignore
step() { echo "=== $1 $(date +%T)"; }

step pytest
"$PY" -m pytest tests -p no:warnings -p no:cacheprovider --cov=backend --cov-branch --cov-report=term \
  --cov-report=html:$D/coverage_html --cov-report=json:$D/coverage.json --junitxml=$D/junit_pytest.xml \
  --html=$D/pytest_report.html --self-contained-html > $L/pytest.txt 2>&1; echo "exit $?" >> $L/pytest.txt
grep -E "passed|failed" $L/pytest.txt | tail -1

step node
node --test --test-reporter=spec --test-reporter-destination=stdout --test-reporter=junit \
  --test-reporter-destination=$D/junit_node.xml tests/*.mjs > $L/node.txt 2>&1; echo "exit $?" >> $L/node.txt
grep -E "^. (pass|fail) " $L/node.txt

for t in e2e_browser e2e_grammar e2e_camera e2e_pilot; do
  step $t
  "$PY" tests/$t.py > $L/$t.txt 2>&1; echo "exit $?" >> $L/$t.txt
  grep -E "checks passed|^FAIL" $L/$t.txt
done

step loadtest
PORT=8765
"$PY" run.py --port $PORT --no-download > $L/loadtest_server.txt 2>&1 &
SRV=$!
for i in $(seq 1 60); do curl -s http://127.0.0.1:$PORT/api/health >/dev/null && break; sleep 1; done
: > $L/loadtest.txt
for c in 1 3 5; do
  echo "== $c clients" >> $L/loadtest.txt
  "$PY" scripts/loadtest.py --url http://127.0.0.1:$PORT --clients $c --requests 40 >> $L/loadtest.txt 2>&1
  echo "exit $?" >> $L/loadtest.txt
done
kill $SRV; wait $SRV 2>/dev/null
grep -E "latency|errors" $L/loadtest.txt

step static
"$PY" -m ruff check backend > $L/ruff_backend.txt 2>&1; tail -1 $L/ruff_backend.txt
"$PY" -m bandit -r backend scripts run.py > $L/bandit.txt 2>&1; grep -A4 "Total issues (by severity)" $L/bandit.txt | tail -3
"$PY" -m pip_audit -r requirements.txt > $D/pip_audit_requirements.txt 2>&1; head -1 $D/pip_audit_requirements.txt
"$PY" -m pip_audit --local > $D/pip_audit_environment.txt 2>&1; head -1 $D/pip_audit_environment.txt

step screenshots
ISL_SCREENSHOT_DIR=$S "$PY" tests/lab10_screenshots.py w_monday w_we quiet > $L/screenshots.txt 2>&1; tail -1 $L/screenshots.txt
grep -vE "^exit" $L/pytest.txt | tail -24 > $L/a_pytest_tail.txt
"$PY" tests/lab10_textshot.py $L/a_pytest_tail.txt $S/a_pytest.png "pytest tests --cov=backend --cov-branch (release 2.2)" --tail 24
step done
